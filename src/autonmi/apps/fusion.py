"""The fusion mini-app's agent (mattebaughman/fusion_miniapp) as an AUTONMI scripted agent.

Fusion's decision logic (`fusion_miniapp.decide`) is already a sequence of steps over a state that
can be saved: `new_state`, the lookups, `proposed`, `absorb`, `finish`. This adapter drives those
same functions as a scripted agent, with fusion's own simulation (`evaluate`, or its fixture twin)
as a task on the population's engine, fusion's lookups inline, and fusion's stub model as a
Flowgentic transport. Nothing of fusion's code changes.

Fusion is imported from an installed `fusion_miniapp` (its decision logic needs NumPy and SciPy;
the fixture needs no torch).
"""

from __future__ import annotations

import json
from pathlib import Path

from flowgentic.fleet import Reply, Usage
from flowgentic.tools import task_tool
from pydantic import BaseModel

from autonmi.agent import AgentSpec, Check, PopulationContext
from autonmi.scripted import Done, Lookup, Model, Remember, Report, ScriptedAgent, Simulate


class EvaluateArgs(BaseModel):
    candidate: dict[str, float]
    seed: int


class FusionStubTransport:
    """Fusion's stub LLM behind Flowgentic's fleet: the fleet passes the agent as `caller`."""

    def __init__(self, seed: int = 0, latency_s: float = 0.001) -> None:
        from fusion_miniapp.llm import StubLLM

        self.stub = StubLLM(seed=seed, latency_s=latency_s)
        self.model = "fusion-stub"

    async def complete(
        self, messages, tools=None, *, caller: str = "", extra_body: dict | None = None, **kwargs
    ) -> Reply:
        budget = (extra_body or {}).get("thinking_token_budget", 0)
        text = await self.stub(caller, list(messages), budget)
        prompt = sum(len(str(m.get("content") or "")) for m in messages) // 4
        return Reply(
            content=text, usage=Usage(prompt_tokens=prompt, completion_tokens=len(text) // 4), model=self.model
        )


class Fusion:
    """The agent definition of the fusion mini-app."""

    name = "fusion"

    def __init__(self, knobs: dict, agents: int | None = None, sim: str = "fixture") -> None:
        from fusion_miniapp import knobs as knob_files

        if agents is not None:
            knobs = knob_files.validate({**knobs, "agents": {**knobs["agents"], "count": agents}})
        self.knobs = knobs
        self.sim = sim

    def agents(self):
        for i in range(self.knobs["agents"]["count"]):
            yield AgentSpec(f"a{i}", {"seed": i})

    def services(self, run_dir: Path, servers: int = 1) -> tuple[list, list[str]]:
        return [], []  # fusion's lookups run inline

    def stub(self, replica: int) -> FusionStubTransport:
        return FusionStubTransport()

    def build(self, pop: PopulationContext) -> ScriptedAgent:
        from fusion_miniapp import decide, sim, tools
        from fusion_miniapp.llm import REPLY_TOKENS

        knobs = self.knobs
        results: dict[str, dict] = {}
        memory: dict[str, str] = {}
        pop.state["results"], pop.state["memory"] = results, memory
        sim_fn = sim.evaluate if self.sim == "real" else sim.evaluate_fixture
        evaluate = task_tool(
            sim_fn,
            suspend=True,
            name="evaluate",
            args_schema=EvaluateArgs,
            prepare=lambda agent_id, call_id, args: {
                **args,
                "knobs": decide.sim_knobs(knobs, args["seed"]),
                "agent_id": agent_id,
            },
        )

        def ask(st: dict, messages: list[dict]) -> Model:
            b = st["budget"]
            return Model(
                messages,
                {
                    "caller": st["agent_id"],
                    "extra_body": {"thinking_token_budget": b},
                    "max_tokens": b + REPLY_TOKENS,
                    "reserve": b,
                    "meta": {"budget": b},
                },
            )

        def start(agent_id: str, spec_input) -> dict:
            return {"phase": "new", "agent_id": agent_id, "seed": spec_input["seed"]}

        def step(s: dict, event):
            phase = s["phase"]
            if phase == "new":  # steps 1 and 2: the state, then the lookups one at a time
                st = decide.new_state(s["agent_id"], s["seed"], knobs)
                return {
                    "phase": "look",
                    "st": st,
                    "todo": decide.lookups(knobs),
                    "ctx": {},
                    "names": decide.lookups(knobs),
                }, None
            if phase == "look":
                todo, ctx = list(s["todo"]), dict(s["ctx"])
                if event is not None:
                    ctx[todo.pop(0)] = event
                if todo:
                    return {**s, "todo": todo, "ctx": ctx}, Lookup(todo[0])
                st = s["st"]
                st = {**st, "context": {**st["context"], **ctx}, "n_tool_calls": st["n_tool_calls"] + len(s["names"])}
                return _propose_or_summarise(st)
            if phase == "propose":  # step 3's reply, then step 4's simulation
                st = decide.proposed(s["st"], event)
                return {"phase": "sim", "st": st}, Simulate(
                    {"candidate": st["pending"]["candidate"], "seed": st["seed"]}
                )
            if phase == "sim":  # step 5, as fusion's LangGraph layer reads a tool result: through JSON
                st = decide.absorb(s["st"], json.loads(json.dumps(event, default=str)))
                return {"phase": "remembered", "st": st}, Remember(st)
            if phase == "remembered":  # step 6
                return _propose_or_summarise(s["st"])
            if phase == "summary":  # steps 7 and 8
                result = decide.finish(s["st"], event)
                return {"phase": "report", "result": result}, Report(result)
            if phase == "report":
                return {"phase": "done"}, Done(s["result"])
            raise ValueError(f"unknown phase {phase!r}")

        def _propose_or_summarise(st: dict):
            if st["round"] < st["sims"]:
                return {"phase": "propose", "st": st}, ask(st, decide.proposal_messages(st))
            return {"phase": "summary", "st": st}, ask(st, decide.summary_messages(st))

        def stepper(s: dict, event):
            state, action = step(s, event)
            while action is None:  # a step that only changed the state
                state, action = step(state, None)
            return state, action

        async def lookup(agent_id: str, what: str) -> dict:
            return await tools.lookup(what, agent_id, knobs["tools"]["latency_ms"])

        def remember(agent_id: str, st: dict) -> None:
            memory[agent_id] = json.dumps({k: st[k] for k in ("round", "best", "history")}, default=str)
            pop.store.put(f"campaign/{agent_id}", memory[agent_id])

        def report(agent_id: str, result: dict) -> None:
            results[agent_id] = result

        sims = knobs["agents"]["sims_per_agent"]
        return ScriptedAgent(
            start=start,
            step=stepper,
            simulate=evaluate,
            lookup=lookup,
            remember=remember,
            report=report,
            model_calls_limit=sims + 5,
        )

    def rows(self, pop: PopulationContext) -> list[dict]:
        out = []
        for agent_id in pop.agent_ids:
            r = pop.state["results"].get(agent_id)
            out.append({"agent_id": agent_id, "result": r, "finished": r is not None, "population": pop.index})
        return out

    def verify(self, rows: list[dict], store) -> list[Check]:
        k = self.knobs["agents"]
        done = [r for r in rows if r["finished"]]
        expected = {"llm_calls": k["sims_per_agent"] + 1, "sims": k["sims_per_agent"]}
        shape = all(
            r["result"]["n_llm_calls"] == expected["llm_calls"] and r["result"]["n_sims"] == expected["sims"]
            for r in done
        )
        return [
            Check("every_agent_reports", len(done) == k["count"], {"reported": len(done), "agents": k["count"]}),
            Check("calls_and_simulations_as_planned", shape, expected),
        ]

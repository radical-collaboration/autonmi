"""A toy scripted application that conforms: the kit's worked example, and its check in CI.

Each agent asks the model how many simulations to run (the stub answers 3 or 4, by agent), runs them
at once (`SimulateAll`, a fan-out with a barrier), and reports their sum. Agents with an even index
suspend while their simulations run; the others wait in place.

    python -m autonmi.conformance autonmi.conformance.toy:definition --stable result

What makes it conform, clause by clause:
- the definition, its factory, the simulation and the stub live at this module's top level (A1);
- `agents()` makes the same ids every time (A2);
- the state is a plain dict, and only `step`'s return changes it (A4);
- the stub answers from the agent's id alone (A6);
- `rows` gives one row per agent of the population, finished or not, with `agent_id`, `finished`
  and `simulations` (the agent's tasks that completed, counted as each one ends, so that an agent
  that fails has its count too), and no field AUTONMI adds (A7, R1-R3);
- `verify` checks every agent's sum (A8).
"""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from autonmi.agent import AgentSpec, Check, PopulationContext


class DoubleArgs(BaseModel):
    x: float


def double(x: float) -> dict:
    """The toy's simulation, long enough that an agent finds it running and suspends."""
    time.sleep(0.02)
    return {"x": x, "y": 2 * x, "pid": os.getpid()}


def wanted(i: int) -> int:
    """How many simulations agent `a<i>` runs: what the stub answers it."""
    return 3 + i % 2


class ToyStub:
    """A Flowgentic transport: answers how many simulations to run, by the agent it is called for."""

    model = "toy-stub"

    async def complete(self, messages, tools=None, **kwargs):
        from flowgentic.fleet import Reply, Usage
        from flowgentic.host import current_agent

        agent = current_agent()
        if agent is None:
            raise RuntimeError("the stub was called outside an agent")
        return Reply(content=str(wanted(int(agent[1:]))), usage=Usage(prompt_tokens=8, completion_tokens=1))


class Toy:
    """The toy's agent definition."""

    name = "toy"

    def __init__(self, agents: int) -> None:
        self.knobs = {"agents": agents}

    def agents(self):
        for i in range(self.knobs["agents"]):
            yield AgentSpec(f"a{i}", {"i": i})

    def stub(self, replica: int) -> ToyStub:
        return ToyStub()

    def services(self, run_dir: Path, servers: int = 1):
        return [], []

    def build(self, pop: PopulationContext):
        from flowgentic.tools import task_tool

        from autonmi.scripted import Done, Report, ScriptedAgent, Simulate, SimulateAll

        results = pop.state.setdefault("results", {})
        completed = pop.state.setdefault("completed", Counter())  # the agents' tasks that completed

        def on_task(record) -> None:
            if record.ok:
                completed[record.info.agent_id] += 1

        tool = task_tool(
            double, name="double", args_schema=DoubleArgs, suspend=lambda agent_id, args: int(agent_id[1:]) % 2 == 0
        )
        question = [{"role": "user", "content": "How many simulations?"}]

        async def step(s: dict, event, ask):
            if s["phase"] == "start":
                k = int(await ask(question))
                calls = tuple(Simulate({"x": s["i"] + j}, call_id=f"c{j}") for j in range(k))
                return {**s, "phase": "sum", "k": k}, SimulateAll(calls)
            if s["phase"] == "sum":
                result = {"k": s["k"], "total": sum(v["y"] for v in event), "order": [v["x"] for v in event]}
                return {**s, "phase": "done", "result": result}, Report(result)
            return s, Done(s["result"])

        return ScriptedAgent(
            start=lambda agent_id, spec: {"phase": "start", "i": spec["i"]},
            step=step,
            simulate=tool,
            report=lambda agent_id, result: results.__setitem__(agent_id, result),
            model_calls_limit=1,
            on_task=on_task,
        )

    def rows(self, pop: PopulationContext) -> list[dict]:
        results = pop.state.get("results", {})
        completed = pop.state.get("completed", {})
        return [
            {
                "agent_id": a,
                "finished": a in results,
                "simulations": completed.get(a, 0),
                "result": results.get(a),
            }
            for a in pop.agent_ids
        ]

    def verify(self, rows: list[dict], store) -> list[Check]:
        wrong = [r["agent_id"] for r in rows if r["result"] != expected(int(r["agent_id"][1:]))]
        return [Check("every_sum_is_right", not wrong, {"wrong": wrong[:10]})]


def expected(i: int) -> dict:
    """Agent `a<i>`'s result."""
    k = wanted(i)
    return {"k": k, "total": sum(2 * (i + j) for j in range(k)), "order": [i + j for j in range(k)]}


def definition(agents: int, run_dir: Path) -> Toy:
    """The kit's factory: the toy for `agents` agents."""
    return Toy(agents)

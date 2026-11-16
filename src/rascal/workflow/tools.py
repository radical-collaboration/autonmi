"""The four tools, as LangChain tools.

- `simulate(temperature, doping)`: a RHAPSODY function task in the agent process's backend (see
  `rascal.host.compute`). Returns the RaDEX key of its result tensor. Keyed by thread and tool-call
  id, so a repeat (LangGraph re-runs the tool step when a suspended agent resumes) returns the
  first call's result without running again. At most `bench.max_sims` per agent.
- `lookup_reference(material)`: an MCP tool on the reference-data server, called through the tool
  service.
- `analyze(result_key)`: reads the tensor from RaDEX, scores it, and points at the next conditions.
  With the reasoning knob, how close it points depends on the thinking budget of the decision call
  that chose the simulation's conditions, or the thinking tokens it used if fewer
  (`physics.gain_budget`): `simulate` reads both from the agent's state and keeps the result with
  the simulation's key.
- `report(temperature, doping, score)`: writes the agent's answer to RaDEX under `report/{cid}`.
- `note(text)`: with `bench.plan_calls`, records a plan or a reflection: the agent's record counts
  the notes at each decision point (`note_runs`). Model calls not tied to HPC work.

With `bench.tool_result_tokens` K, `lookup_reference`'s data carries a reference document of about K
tokens (from the server, `physics.lookup`), and `analyze` adds the simulation's spectrum, sampled to
about K tokens of numbers (`physics.spectrum_sample`), after its other fields.

Each returns a JSON object as text; errors are JSON too (`{"error": ...}`), so the model reads them.
`ctx` is the agent host (`rascal.host.agent_host.AgentHost`): its `bench`, `compute`, `toolservice`,
`store`, `records` and `states`.
"""

from __future__ import annotations

import json
import time
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState

from rascal.telemetry import HOST, SIM_WAIT, TOOL
from rascal.workflow import physics
from rascal.workflow.graph import trailing_notes

TOOL_NAMES = ("simulate", "lookup_reference", "analyze", "report", "note")


def _thread(config: RunnableConfig) -> str:
    return (config.get("configurable") or {}).get("thread_id", "none")


def make_tools(ctx) -> list:
    bench = ctx.bench

    @tool
    async def simulate(
        temperature: float,
        doping: float,
        config: RunnableConfig,
        tool_call_id: Annotated[str, InjectedToolCallId],
        state: Annotated[dict, InjectedState],
    ) -> str:
        """Run a simulation of the material at this synthesis temperature (K) and dopant fraction. Returns a result_key."""
        cid = _thread(config)
        rec = ctx.records[cid]
        # what the gain counts for the model call that asked for this simulation: min(budget, used) or the budget
        budget = physics.gain_budget(state.get("think_budget") or 0, state.get("think_used"), bench)
        t = time.perf_counter()
        job = ctx.compute.simulate(cid, tool_call_id, temperature, doping)
        if not job.done():
            ctx.states.enter(cid, SIM_WAIT)
            try:
                result = await job
            finally:
                ctx.states.enter(cid, HOST)
            rec.sim_wait_s += time.perf_counter() - t
        else:
            result = job.result()
        rec.tool_s["simulate"] += time.perf_counter() - t
        if "result_key" in result and not any(s[2] == result["result_key"] for s in rec.sims):
            rec.sims.append((float(temperature), float(doping), result["result_key"]))
            if budget:
                rec.sim_budgets[result["result_key"]] = budget
        return json.dumps(result)

    @tool
    async def lookup_reference(
        material: str, config: RunnableConfig, tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> str:
        """Look up reference data for a material: a related compound's synthesis conditions and figure of merit."""
        cid = _thread(config)
        rec = ctx.records[cid]
        t = time.perf_counter()
        ctx.states.enter(cid, TOOL)
        try:
            data = await ctx.toolservice.call(f"{cid}.{tool_call_id}", "lookup_reference", {"material": material})
        except Exception as exc:  # noqa: BLE001 - the model reads the failure
            data = {"error": f"lookup_reference failed: {type(exc).__name__}: {exc}"}
        finally:
            ctx.states.enter(cid, HOST)
        rec.tool_s["lookup_reference"] += time.perf_counter() - t
        rec.lookups += 1
        return json.dumps(data)

    @tool
    async def analyze(result_key: str, config: RunnableConfig) -> str:
        """Analyze a simulation's result: its score, whether it has converged, and the next conditions to try."""
        cid = _thread(config)
        rec = ctx.records[cid]
        t = time.perf_counter()
        written = {s[2] for s in rec.sims}  # the keys this agent's simulations returned
        try:
            if result_key not in written:
                raise KeyError(f"{result_key} is not a result_key that simulate returned for {cid}")
            tensor = ctx.store.get_tensor(result_key)
        except KeyError as exc:
            if result_key in written:
                rec.store_misses += 1  # written by a simulation, gone from the store: a system failure
                rec.tool_s["analyze"] += time.perf_counter() - t
                return json.dumps({"error": f"no result under {result_key!r}: {exc}"})
            # The model asked for a key it was never given, usually a long key copied with a character
            # wrong. Name the keys its simulations returned, so it can copy one: at temperature 0 the
            # same error would bring the same call back until the graph's recursion limit (M2, 5K run).
            rec.wrong_keys.append(str(result_key)[:160])
            rec.tool_s["analyze"] += time.perf_counter() - t
            keys = [k for _, _, k in rec.sims]
            return json.dumps(
                {
                    "error": f"{result_key!r} is not a result_key that simulate returned.",
                    "result_keys_returned_by_simulate": keys,
                    "hint": "Call analyze with one of these keys, copied exactly." if keys else "Call simulate first.",
                }
            )
        c = ctx.candidates[cid]
        temperature, doping = round(float(tensor[0]), 3), round(float(tensor[1]), 5)
        s = float(tensor[2:].max())  # the score, read from the simulation's result
        n = 1 + [k for _, _, k in rec.sims].index(result_key)  # which of the agent's simulations
        budget = rec.sim_budgets.get(result_key, 0)  # of the decision call that chose its conditions
        _, done, nxt = physics.analysis(c, temperature, doping, n, bench, budget)
        out = {
            "result_key": result_key,
            "temperature": temperature,
            "doping": doping,
            "score": round(s, 4),
            "converged": done,
        }
        if nxt is not None:
            out["next"] = {"temperature": nxt[0], "doping": nxt[1]}
        if bench.tool_result_tokens:
            out["spectrum"] = physics.spectrum_sample(
                tensor[2:], bench.tool_result_tokens, f"{bench.seed}/{result_key}"
            )
        rec.analyses += 1
        rec.tool_s["analyze"] += time.perf_counter() - t
        return json.dumps(out)

    @tool
    async def report(temperature: float, doping: float, score: float, config: RunnableConfig) -> str:
        """Report the final answer: the best synthesis temperature, dopant fraction and score found."""
        cid = _thread(config)
        rec = ctx.records[cid]
        t = time.perf_counter()
        c = ctx.candidates[cid]
        value = {
            "material": cid,
            "temperature": float(temperature),
            "doping": float(doping),
            "score_reported": float(score),
            "score": physics.score(c, float(temperature), float(doping)),
            "simulations": len(rec.sims),
            "t": time.time(),
        }
        ctx.store.put(f"report/{cid}", value)
        rec.report = value
        rec.tool_s["report"] += time.perf_counter() - t
        return json.dumps({"saved": f"report/{cid}"})

    @tool
    async def note(
        text: str,
        config: RunnableConfig,
        tool_call_id: Annotated[str, InjectedToolCallId],
        state: Annotated[dict, InjectedState],
    ) -> str:
        """Record a note in your notebook: your plan, or your reflection on a result."""
        cid = _thread(config)
        rec = ctx.records[cid]
        t = time.perf_counter()
        messages = state.get("messages") or []
        # this note's place at its decision point: the notes before it, and those before it in the same reply
        asked = [c["id"] for c in (messages[-1].tool_calls if messages else []) if c["name"] == "note"]
        k = trailing_notes(messages)[0] + 1 + (asked.index(tool_call_id) if tool_call_id in asked else 0)
        rec.notes += 1
        rec.note_chars += len(str(text))
        rec.tool_s["note"] += time.perf_counter() - t
        out = {"saved": f"note {k} of {bench.plan_calls}"}
        if rec.report is not None:  # the work is done: a model can add closing notes before its answer
            out["hint"] = "Your report is saved. Reply with the single word DONE."
        elif k > bench.plan_calls:  # at temperature 0 a model can keep noting until the recursion limit
            out["hint"] = "The notes for this step are written. Go on with the next step: call simulate or report."
        return json.dumps(out)

    tools = [simulate, lookup_reference, analyze, report]
    return tools + [note] if bench.plan_calls else tools

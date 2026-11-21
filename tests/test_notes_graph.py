"""The notes through the agent graph itself, with a scripted model: the decision calls, the thinking
budget and its gain, and the note tool's answers when a model strays from the prompt.

The model is a script of replies, so each test sets the exact deviation it checks; the tools that
matter (`note`, `report`) are the workflow's own, the others answer what the workflow needs.
"""

import asyncio
import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from rascal.config import Benchmark
from rascal.fleet import Fleet
from rascal.host.agent_host import AgentRecord
from rascal.store import MemoryStore
from rascal.workflow import physics
from rascal.workflow.graph import build_graph, note_runs
from rascal.workflow.tools import inline_tools

CID = "mat-000003"


class ScriptedFleet:
    """A fleet whose model answers from a script: each reply a list of (tool, args), or a text. It
    records the budget of every call, and counts decisions as the fleet does."""

    decided = Fleet.decided

    def __init__(self, script: list):
        self.script = list(script)
        self.budgets: list[int | None] = []
        self.decisions = 0
        self.decisions_no_tool_call = 0

    def bind_tools(self, tools) -> None:
        pass

    async def ainvoke(self, thread_id: str, messages: list, think_budget: int | None = None) -> AIMessage:
        self.budgets.append(think_budget)
        step = self.script.pop(0)
        usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
        if think_budget:
            usage["output_token_details"] = {"reasoning": think_budget}
        if isinstance(step, str):
            return AIMessage(step, usage_metadata=usage)
        calls = [
            {"name": n, "args": a, "id": f"call-{len(self.budgets)}-{i}", "type": "tool_call"}
            for i, (n, a) in enumerate(step)
        ]
        return AIMessage("", tool_calls=calls, usage_metadata=usage)


def workflow_tools(bench: Benchmark, converge_after: int = 1):
    """`note` and `report` as the workflow has them, and stand-ins for the lookup, the simulation and
    the analysis (converged after `converge_after` analyses)."""
    rec = AgentRecord(CID)
    ctx = SimpleNamespace(
        bench=bench, store=MemoryStore(), records={CID: rec},
        candidates={CID: physics.candidate(physics.index_of(CID), bench)},
    )  # fmt: skip
    analyses = []

    @tool
    async def lookup_reference(material: str) -> str:
        """Reference data for the material."""
        return json.dumps({"material": material, "synthesis_temperature_k": 800.0, "dopant_fraction": 0.1})

    @tool
    async def simulate(temperature: float, doping: float) -> str:
        """Runs a simulation."""
        return json.dumps({"result_key": f"res/{CID}/{temperature}"})

    @tool
    async def analyze(result_key: str) -> str:
        """Scores a simulation's result."""
        analyses.append(result_key)
        out = {"result_key": result_key, "score": 0.5, "converged": len(analyses) >= converge_after}
        if not out["converged"]:
            out["next"] = {"temperature": 900.0, "doping": 0.12}
        return json.dumps(out)

    own = [t for t in inline_tools(ctx) if t.name in ("note", "report")]
    return [lookup_reference, simulate, analyze, *own], rec


def run(bench: Benchmark, script: list, converge_after: int = 1, on_budget=None):
    """Runs one agent through the graph; returns its final messages, the fleet and its record."""
    fleet = ScriptedFleet(script)
    tools, rec = workflow_tools(bench, converge_after)
    graph = build_graph(fleet, tools, InMemorySaver(), bench, on_budget=on_budget)
    start = {"messages": [SystemMessage("system"), HumanMessage(f"Candidate material: {CID}.")]}
    out = asyncio.run(graph.ainvoke(start, {"configurable": {"thread_id": CID}, "recursion_limit": 100}))
    return out["messages"], fleet, rec


LOOKUP = [("lookup_reference", {"material": CID})]
NOTE = [("note", {"text": "a plan or a reflection"})]
SIMULATE = [("simulate", {"temperature": 800.0, "doping": 0.1})]
ANALYZE = [("analyze", {"result_key": f"res/{CID}/800.0"})]
REPORT = [("report", {"temperature": 800.0, "doping": 0.1, "score": 0.5})]


def test_a_note_too_many_moves_the_budget_and_its_gain_to_the_call_that_acts():
    bench = Benchmark(agents=10, plan_calls=2, think_budget=64, think_gain=1.0)
    gains = []
    # the decision call (after two notes) writes a third note; the call after it simulates
    script = [LOOKUP, NOTE, NOTE, NOTE, SIMULATE, ANALYZE, NOTE, NOTE, REPORT, "DONE"]
    msgs, fleet, rec = run(bench, script, on_budget=lambda cid, call, gain: gains.append((cid, call, gain)))
    assert fleet.budgets == [0, 0, 0, 64, 64, 0, 0, 0, 64, 0]
    assert gains == [(CID, "call-5-0", 64)]  # the simulation chosen after the extra note carries the gain
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (3, 0)
    assert note_runs(msgs, bench) == ([3, 2], 0) and rec.report is not None


def test_a_reply_before_the_last_note_that_calls_no_tool_counts_as_a_decision_without_one():
    bench = Benchmark(agents=10, plan_calls=2)
    msgs, fleet, _ = run(bench, [LOOKUP, NOTE, "I have what I need."])
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (1, 1)
    # a reply that acts before its notes are written is not a decision call: no budget, not counted
    bench = Benchmark(agents=10, plan_calls=2, think_budget=64)
    msgs, fleet, _ = run(bench, [LOOKUP, NOTE, SIMULATE, ANALYZE, NOTE, NOTE, REPORT, "DONE"])
    assert fleet.budgets == [0, 0, 0, 0, 0, 0, 64, 0]
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (1, 0)
    # a text reply right after the analysis, before any reflection, ends the agent: counted too
    msgs, fleet, _ = run(bench, [LOOKUP, NOTE, NOTE, SIMULATE, ANALYZE, "DONE"])
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (2, 1)

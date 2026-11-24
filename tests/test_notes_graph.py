"""The notes through the agent graph itself, with a scripted model: the decision calls, the thinking
budget and its gain, and the note tool's answers when a model strays from the prompt.

The model is a script of replies, so each test sets the exact deviation it checks; the tools that
matter (`note`, `report`) are the workflow's own, the others answer what the workflow needs.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from flowgentic.host import Agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command, interrupt

from autonmi.demo.config import Benchmark
from autonmi.demo.fleet import Fleet
from autonmi.demo.host.agent_host import AgentHost, AgentRecord, _Runner
from autonmi.demo.store import MemoryStore
from autonmi.demo.workflow import physics
from autonmi.demo.workflow.graph import build_graph, note_runs
from autonmi.demo.workflow.prompts import NUDGE
from autonmi.demo.workflow.tools import inline_tools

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


def workflow_tools(bench: Benchmark, converge_after: int = 1, suspend: bool = False):
    """`note` and `report` as the workflow has them, and stand-ins for the lookup, the simulation and
    the analysis (converged after `converge_after` analyses). With `suspend` the simulation suspends
    the agent, as Flowgentic's task tool does, and returns the value it is resumed with."""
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
        if suspend:
            return json.dumps(interrupt({"simulate": [temperature, doping]}))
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


def test_each_note_past_the_nth_takes_the_budget_again_and_only_a_simulation_carries_the_gain():
    """The rule's cost: each note too many makes one more budgeted call, not a loop; the gain goes
    only to the simulation the agent chooses, so an agent that reports straight after extra notes
    records none."""
    bench = Benchmark(agents=10, plan_calls=2, think_budget=64, think_gain=1.0)
    gains = []
    script = [LOOKUP, NOTE, NOTE, NOTE, NOTE, SIMULATE, ANALYZE, NOTE, NOTE, NOTE, REPORT, "DONE"]
    msgs, fleet, rec = run(bench, script, on_budget=lambda cid, call, gain: gains.append((cid, call, gain)))
    assert fleet.budgets == [0, 0, 0, 64, 64, 64, 0, 0, 0, 64, 64, 0]
    assert gains == [(CID, "call-6-0", 64)]
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (5, 0)
    assert note_runs(msgs, bench) == ([4, 3], 0) and rec.report is not None
    gains.clear()
    msgs, fleet, _ = run(bench, [LOOKUP, NOTE, NOTE, NOTE, REPORT, "DONE"], on_budget=lambda *g: gains.append(g))
    assert fleet.budgets == [0, 0, 0, 64, 64, 0] and gains == []
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (2, 0)


def test_a_reply_before_the_last_note_that_calls_no_tool_counts_as_a_decision_without_one():
    bench = Benchmark(agents=10, plan_calls=2)
    _msgs, fleet, _ = run(bench, [LOOKUP, NOTE, "I have what I need."])
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (1, 1)
    # a reply that acts before its notes are written is not a decision call: no budget, not counted
    bench = Benchmark(agents=10, plan_calls=2, think_budget=64)
    _msgs, fleet, _ = run(bench, [LOOKUP, NOTE, SIMULATE, ANALYZE, NOTE, NOTE, REPORT, "DONE"])
    assert fleet.budgets == [0, 0, 0, 0, 0, 0, 64, 0]
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (1, 0)
    # a text reply right after the analysis, before any reflection, ends the agent: counted too
    _msgs, fleet, _ = run(bench, [LOOKUP, NOTE, NOTE, SIMULATE, ANALYZE, "DONE"])
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (2, 1)


def contents(msgs: list, name: str) -> list[dict]:
    return [json.loads(m.content) for m in msgs if isinstance(m, ToolMessage) and m.name == name]


def test_the_note_tool_answers_a_model_that_strays_through_the_tool_node():
    bench = Benchmark(agents=10, plan_calls=2)
    # two notes in one reply, a third note, the work, and a note after the report
    script = [LOOKUP, NOTE + NOTE, NOTE, SIMULATE, ANALYZE, NOTE, NOTE, REPORT, NOTE, "DONE"]
    msgs, fleet, rec = run(bench, script)
    notes = contents(msgs, "note")
    assert [n["saved"] for n in notes] == ["note 1 of 2", "note 2 of 2", "note 3 of 2", "note 1 of 2", "note 2 of 2",
                                           "note 1 of 2"]  # fmt: skip
    assert "hint" not in notes[0] and "hint" not in notes[1]
    assert "call simulate or report" in notes[2]["hint"]  # past the N-th note
    assert notes[5]["hint"] == "Your report is saved. Reply with the single word DONE."
    assert rec.notes == 6 and note_runs(msgs, bench) == ([3, 2], 1)  # the note after the report: misplaced
    assert (fleet.decisions, fleet.decisions_no_tool_call) == (3, 0)  # after notes 2, 3 and the reflection


def test_a_note_beside_a_simulation_that_suspends_runs_once():
    """Each tool call is its own task, so on resume only the simulation runs again."""
    bench = Benchmark(agents=10, plan_calls=1)
    fleet = ScriptedFleet([LOOKUP, NOTE + SIMULATE, ANALYZE, NOTE, REPORT, "DONE"])
    tools, rec = workflow_tools(bench, suspend=True)
    graph = build_graph(fleet, tools, InMemorySaver(), bench)
    config = {"configurable": {"thread_id": CID}, "recursion_limit": 100}
    start = {"messages": [SystemMessage("system"), HumanMessage(f"Candidate material: {CID}.")]}
    first = asyncio.run(graph.ainvoke(start, config))
    assert first.get("__interrupt__") and rec.notes == 1
    out = asyncio.run(graph.ainvoke(Command(resume={"result_key": f"res/{CID}/800.0"}), config))
    assert rec.notes == 2 and rec.report is not None
    assert [m.name for m in out["messages"] if isinstance(m, ToolMessage)].count("note") == 2


class Host:
    """What the agent host's runner and `AgentHost._ended` use: the records, the benchmark, the
    conversations kept."""

    _ended = AgentHost._ended

    def __init__(self, bench: Benchmark, rec: AgentRecord, keep: int) -> None:
        self.bench = bench
        self.records = {CID: rec}
        self.cfg = SimpleNamespace(keep_conversations=keep)
        self.conversations: dict[str, list] = {}


def host_run(bench: Benchmark, script: list, keep: int = 10):
    fleet = ScriptedFleet(script)
    tools, rec = workflow_tools(bench)
    host = Host(bench, rec, keep)
    runner = _Runner(host, build_graph(fleet, tools, InMemorySaver(), bench))
    start = {"messages": [SystemMessage("system"), HumanMessage(f"Candidate material: {CID}.")]}
    return host, rec, runner, Agent(CID, start)


def test_a_nudged_agent_is_kept_with_the_nudge_and_its_notes_counted():
    bench = Benchmark(agents=10, plan_calls=2)
    script = [LOOKUP, NOTE, NOTE, SIMULATE, ANALYZE, NOTE, NOTE, "I am done.", REPORT, "DONE"]
    host, rec, runner, agent = host_run(bench, script)
    asyncio.run(runner.start(agent))
    assert rec.nudges == 1 and rec.finished
    kept = host.conversations[CID]
    assert any(m["type"] == "human" and m["data"]["content"] == NUDGE for m in kept)
    assert (rec.note_runs, rec.notes_misplaced) == ([2, 2], 0)
    # an agent past `keep_conversations` has its notes counted, and is not kept
    host, rec, runner, agent = host_run(bench, script, keep=3)
    asyncio.run(runner.start(agent))
    assert host.conversations == {} and rec.note_runs == [2, 2]


def test_an_agent_stopped_at_the_recursion_limit_is_neither_kept_nor_counted():
    bench = Benchmark(agents=10, plan_calls=2)
    host, rec, runner, agent = host_run(bench, [LOOKUP] + [NOTE] * 60)
    with pytest.raises(GraphRecursionError):
        asyncio.run(runner.start(agent))
    assert host.conversations == {} and rec.note_runs == [] and not rec.finished

"""The GPU-heavy setting's two knobs: notes (model calls not tied to HPC work) and longer tool results.

Without them (both 0, the defaults) the prompt, the tools and their results are the ones before;
with them, the prompt, the tools, the decision calls, the stub and the campaign's summary.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from test_end_to_end import campaign, check

from autonmi.demo.config import Benchmark
from autonmi.demo.host.agent_host import AgentRecord
from autonmi.demo.launch.cli import parse
from autonmi.demo.store import MemoryStore
from autonmi.demo.telemetry import AgentStates
from autonmi.demo.workflow import physics, prompts
from autonmi.demo.workflow.graph import decision_call, note_runs, notes_at_decision_point, trailing_notes
from autonmi.demo.workflow.stub import WorkflowStub
from autonmi.demo.workflow.tools import inline_tools


# --- the defaults ------------------------------------------------------------------------------


def test_the_defaults_leave_the_workflow_as_it_was():
    b = Benchmark()
    assert (b.plan_calls, b.tool_result_tokens) == (0, 0)
    assert "note" not in prompts.system_prompt(b)
    assert [t.name for t in inline_tools(SimpleNamespace(bench=b))] == ["analyze", "report"]
    assert [t.name for t in inline_tools(SimpleNamespace(bench=Benchmark(plan_calls=1)))] == [
        "analyze",
        "report",
        "note",
    ]
    c = physics.candidate(3, b)
    assert set(physics.lookup(c, b)) == {
        "material", "reference_compound", "target_property", "synthesis_temperature_k", "dopant_fraction",
        "figure_of_merit",
    }  # fmt: skip
    assert [b.model_calls_per_agent(s) for s in (1, 2, 3, 4)] == [5, 7, 9, 11]
    d = parse([]).bench
    assert (d.plan_calls, d.tool_result_tokens) == (0, 0)


def test_the_flags_and_their_checks():
    b = parse(["--plan-calls", "3", "--tool-result-tokens", "2000"]).bench
    assert (b.plan_calls, b.tool_result_tokens) == (3, 2000)
    for bad in ({"plan_calls": -1}, {"tool_result_tokens": -5}):
        with pytest.raises(ValueError):
            Benchmark(**bad)


def test_model_calls_per_agent_count_the_notes_of_every_decision_point():
    b = Benchmark(plan_calls=2)
    # lookup, 2 notes, (simulate, analyze, 2 notes) per simulation, report, the final answer
    assert [b.model_calls_per_agent(s) for s in (1, 2, 3)] == [5 + 4, 7 + 6, 9 + 8]
    assert Benchmark(plan_calls=1, lookup_calls=0).model_calls_per_agent(2) == 6 + 3


# --- the prompt and the decision calls ---------------------------------------------------------


def test_the_prompt_asks_for_the_notes():
    p = prompts.system_prompt(Benchmark(plan_calls=2))
    assert "- note(text): records a note" in p
    assert "2. Call note twice, one call at a time, to record your plan" in p
    assert (
        "5. After every analysis, the last one too, call note twice, one call at a time, to record your reflection" in p
    )
    assert "7. When an analysis says converged is true, or after 4 simulations, write its notes, then call report" in p
    one = prompts.system_prompt(Benchmark(plan_calls=1, lookup_calls=0))
    assert "1. Call note once to record your plan" in one and "2. Call simulate with the starting conditions" in one


def _tool(name: str) -> ToolMessage:
    return ToolMessage("{}", name=name, tool_call_id="c")


def _ask(name: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": {}, "id": "c"}])


def test_with_notes_the_decision_call_follows_the_last_note_of_a_decision_point():
    b = Benchmark(plan_calls=2)
    start = [SystemMessage("s"), HumanMessage("task")]
    looked = [*start, _ask("lookup_reference"), _tool("lookup_reference")]
    assert not decision_call(looked, b)  # the first note
    one = [*looked, _ask("note"), _tool("note")]
    assert not decision_call(one, b)  # the second note
    two = [*one, _ask("note"), _tool("note")]
    assert decision_call(two, b)  # chooses the first simulation
    assert trailing_notes(two) == (2, looked[-1])
    three = [*two, _ask("note"), _tool("note")]
    assert decision_call(three, b)  # a note too many: the call after it decides again
    assert [notes_at_decision_point(m, b) for m in (looked, one, two, three)] == [0, 1, 2, 3]
    simulated = [*two, _ask("simulate"), _tool("simulate")]
    assert not decision_call(simulated, b) and notes_at_decision_point(simulated, b) is None
    analyzed = [*simulated, _ask("analyze"), _tool("analyze")]
    assert not decision_call(analyzed, b)
    assert decision_call([*analyzed, _ask("note"), _tool("note"), _ask("note"), _tool("note")], b)
    # with no lookups, the notes come first
    none = Benchmark(plan_calls=1, lookup_calls=0)
    assert not decision_call(start, none) and notes_at_decision_point(start, none) == 0
    assert decision_call([*start, _ask("note"), _tool("note")], none)
    nudged = [*start, AIMessage("DONE"), HumanMessage(prompts.NUDGE)]
    assert notes_at_decision_point(nudged, none) is None and notes_at_decision_point(nudged, b) is None
    assert trailing_notes([*start, _ask("note"), _tool("note")]) == (1, None)


# --- the tools ---------------------------------------------------------------------------------


def _ctx(bench: Benchmark, cid: str = "mat-000003"):
    rec = AgentRecord(cid)
    ctx = SimpleNamespace(
        bench=bench,
        store=MemoryStore(),
        records={cid: rec},
        candidates={cid: physics.candidate(physics.index_of(cid), bench)},
        states=AgentStates([cid]),
    )
    return ctx, rec, {t.name: t for t in inline_tools(ctx)}


def _call(tool, args: dict, cid: str = "mat-000003") -> dict:
    return json.loads(asyncio.run(tool.ainvoke(args, {"configurable": {"thread_id": cid}})))


def _note(tool, msgs: list, ids: list[str]) -> list[dict]:
    """Calls the note tool for the notes `ids` that one reply asks for, as LangGraph's tool node does."""
    calls = [{"name": "note", "args": {"text": f"text {i}"}, "id": i, "type": "tool_call"} for i in ids]
    state = {"messages": [*msgs, AIMessage("", tool_calls=calls)]}
    outs = []
    for c in calls:
        out = asyncio.run(
            tool.ainvoke({**c, "args": {**c["args"], "state": state}}, {"configurable": {"thread_id": "mat-000003"}})
        )
        outs.append(json.loads(out.content))
    msgs += [state["messages"][-1]] + [
        ToolMessage(json.dumps(o), name="note", tool_call_id=i) for o, i in zip(outs, ids)
    ]
    return outs


def test_the_note_tool_counts_its_place_and_says_when_the_notes_are_written():
    _, rec, tools = _ctx(Benchmark(agents=10, plan_calls=2))
    msgs = [SystemMessage("s"), HumanMessage("task"), _ask("lookup_reference"), _tool("lookup_reference")]
    assert _note(tools["note"], msgs, ["n1"]) == [{"saved": "note 1 of 2"}]
    assert _note(tools["note"], msgs, ["n2"]) == [{"saved": "note 2 of 2"}]
    third = _note(tools["note"], msgs, ["n3"])[0]
    assert third["saved"] == "note 3 of 2" and "call simulate or report" in third["hint"]
    assert rec.notes == 3 and rec.note_chars == 3 * len("text n1")
    # two notes in one reply take places 1 and 2
    msgs2 = [SystemMessage("s"), HumanMessage("task"), _ask("lookup_reference"), _tool("lookup_reference")]
    assert _note(tools["note"], msgs2, ["a", "b"]) == [{"saved": "note 1 of 2"}, {"saved": "note 2 of 2"}]
    # a note after the report is answered with the way out
    rec.report = {"material": "mat-000003"}
    after = _note(tools["note"], msgs2, ["c"])[0]
    assert after["hint"] == "Your report is saved. Reply with the single word DONE."


def test_notes_are_counted_per_decision_point_from_the_conversation():
    b = Benchmark(plan_calls=2)
    start = [SystemMessage("s"), HumanMessage("task")]

    def conv(*names):
        out = list(start)
        for n in names:
            out += [_ask(n), _tool(n)]
        return out

    full = conv("lookup_reference", "note", "note", "simulate", "analyze", "note", "note", "report")
    assert note_runs(full, b) == ([2, 2], 0)
    # the reflection after the last analysis skipped: that decision point has none
    assert note_runs(conv("lookup_reference", "note", "note", "simulate", "analyze", "report"), b) == ([2, 0], 0)
    # a failed lookup asked again, a wrong key, and a second analysis of the same result open no decision point
    err = ToolMessage('{"error": "no such key"}', name="analyze", tool_call_id="c")
    ok = ToolMessage('{"result_key": "res/k1", "converged": false}', name="analyze", tool_call_id="c")
    failed = ToolMessage('{"error": "timeout"}', name="lookup_reference", tool_call_id="c")
    again = [*start, _ask("lookup_reference"), failed, *conv("lookup_reference", "note", "note")[2:],
             _ask("analyze"), err, *conv("simulate")[2:], _ask("analyze"), ok,
             *conv("note", "note")[2:], _ask("analyze"), ok, *conv("simulate")[2:]]  # fmt: skip
    assert note_runs(again, b) == ([2, 2], 0)
    assert note_runs(conv("lookup_reference", "lookup_reference", "note", "note"), b) == ([2], 0)
    # a note after a simulation is not at a decision point
    assert note_runs(conv("lookup_reference", "note", "note", "simulate", "note"), b) == ([2], 1)
    # with no lookups, the start is the first decision point
    assert note_runs(conv("note", "simulate", "analyze", "note"), Benchmark(plan_calls=1, lookup_calls=0)) == (
        [1, 1],
        0,
    )


def test_the_reference_document_is_about_k_tokens_of_one_token_words():
    b = Benchmark(agents=10, tool_result_tokens=2000)
    c = physics.candidate(3, b)
    ref = physics.lookup(c, b)
    doc = ref["reference_document"]
    words = doc.split()
    assert len(words) + doc.count(".") in (2000, 2001)  # each word a token, each full stop one more
    assert all(w.rstrip(".") in physics.WORDS or w in physics.CAPS for w in words)
    assert doc == physics.lookup(c, b)["reference_document"]  # seeded
    assert doc != physics.lookup(physics.candidate(4, b), b)["reference_document"]
    # the fields an agent needs come first, unchanged
    plain = physics.lookup(c, Benchmark(agents=10))
    assert list(ref)[:-1] == list(plain) and all(ref[k] == v for k, v in plain.items())


def test_the_analysis_carries_its_spectrum_sampled_to_about_k_tokens():
    bench = Benchmark(agents=10, tool_result_tokens=800)
    ctx, rec, tools = _ctx(bench)
    cid = "mat-000003"
    key = f"res/{cid}/call-1"
    ctx.store.put_tensor(key, physics.spectrum(ctx.candidates[cid], 800.0, 0.1, bench.sim_out_elems))
    rec.sims.append((800.0, 0.1, key))
    out = _call(tools["analyze"], {"result_key": key})
    assert list(out)[-1] == "spectrum" and len(out["spectrum"]) == 800 // physics.TOKENS_PER_VALUE
    assert all(v == round(v, 4) and v >= 0.001 for v in out["spectrum"])
    assert out["score"] == round(physics.score(ctx.candidates[cid], 800.0, 0.1), 4)
    plain_ctx, plain_rec, plain_tools = _ctx(Benchmark(agents=10))
    plain_ctx.store.put_tensor(key, physics.spectrum(ctx.candidates[cid], 800.0, 0.1, bench.sim_out_elems))
    plain_rec.sims.append((800.0, 0.1, key))
    assert "spectrum" not in _call(plain_tools["analyze"], {"result_key": key})


# --- the stub and a campaign -------------------------------------------------------------------


def test_the_stub_notes_at_each_decision_point():
    b = Benchmark(agents=10, plan_calls=2)
    stub = WorkflowStub(bench=b)
    cid = physics.cid_of(3)
    msgs = [SystemMessage(prompts.system_prompt(b)), HumanMessage(prompts.task_message(physics.candidate(3, b), b))]
    names = []
    for n in range(40):
        call = stub.next_call(msgs)
        if call is None:
            break
        name, args = call
        names.append(name)
        msgs.append(AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{n}"}]))
        if name == "lookup_reference":
            result = physics.lookup(physics.candidate(3, b), b)
        elif name == "simulate":
            result = {"result_key": f"res/{cid}/c{n}"}
        elif name == "analyze":
            t, d = (args := msgs[-3].tool_calls[0]["args"])["temperature"], args["doping"]
            k = sum(1 for x in names if x == "simulate")
            s, done, nxt = physics.analysis(physics.candidate(3, b), t, d, k, b)
            result = {"temperature": t, "doping": d, "score": round(s, 4), "converged": done}
            if nxt:
                result["next"] = {"temperature": nxt[0], "doping": nxt[1]}
        else:
            result = {"saved": "ok"}
        msgs.append(ToolMessage(json.dumps(result), name=name, tool_call_id=f"c{n}"))
    sims = names.count("simulate")
    assert names[:4] == ["lookup_reference", "note", "note", "simulate"]
    assert names[-3:] == ["note", "note", "report"]
    assert names.count("note") == 2 * (sims + 1)
    assert len(names) + 1 == b.model_calls_per_agent(sims)  # and the final answer


def test_a_campaign_with_notes_and_long_results_verifies_with_the_expected_counts(tmp_path):
    s = campaign(tmp_path, "local", 40, plan_calls=2, tool_result_tokens=400)
    bench = Benchmark.from_dict(s["params"]["benchmark"])
    check(s, 40, bench)
    r = s["results"]
    assert s["checks"]["decision_calls_give_tool_calls"] and "notes_exact_per_decision" not in s["checks"]
    sims = r["simulations"]
    assert r["notes"]["notes"] == 2 * (sims + 40) and r["notes"]["agents_exact"] == 40
    assert r["decision_calls"] == sims + 40 and r["decision_calls_without_tool_call"] == 0
    plain = campaign(tmp_path / "plain", "local", 40)
    assert "decision_calls_give_tool_calls" not in plain["checks"] and plain["results"]["notes"] is None
    assert plain["results"]["simulations"] == sims
    assert r["prompt_tokens_per_call"]["p50"] > plain["results"]["prompt_tokens_per_call"]["p50"]


def test_with_the_reasoning_knob_the_budget_goes_to_the_call_after_the_notes(tmp_path):
    s = campaign(tmp_path, "local", 30, plan_calls=1, think_budget=64, model={"stub_decode_tps": 1e6})
    t = s["results"]["thinking"]
    assert (
        s["results"]["decision_calls"] == s["results"]["simulations"] + 30 == t["thinking_per_decision_call"]["count"]
    )
    assert s["results"]["decision_calls_without_tool_call"] == 0 and s["ok"] and "decision_calls" not in t


def test_note_runs_with_several_lookups_and_after_a_nudge():
    b = Benchmark(plan_calls=2, lookup_calls=3)
    start = [SystemMessage("s"), HumanMessage("task")]

    def conv(*names):
        out = list(start)
        for n in names:
            out += [_ask(n), _tool(n)]
        return out

    lookups = ("lookup_reference",) * 3
    assert note_runs(conv(*lookups, "note", "note", "simulate", "analyze", "note", "note", "report"), b) == ([2, 2], 0)
    # a note between the lookups opens a decision point of its own, so that agent is not exact
    between = conv("lookup_reference", "note", "lookup_reference", "lookup_reference", "note", "note", "simulate")
    assert note_runs(between, b) == ([1, 2], 0)
    # after a nudge, a note still counts at the last decision point
    one = Benchmark(plan_calls=2)
    nudged = [*conv("lookup_reference", "note", "note", "simulate", "analyze"), AIMessage("done"),
              HumanMessage(prompts.NUDGE), _ask("note"), _tool("note"), _ask("report"), _tool("report")]  # fmt: skip
    assert note_runs(nudged, one) == ([2, 1], 0)


def test_the_notes_summary_counts_what_a_straying_model_does():
    from autonmi.demo.launch.campaign import notes_summary

    rows = [
        {"sims": [1, 2], "note_runs": [2, 2, 2], "notes": 6, "note_chars": 600},  # exact
        {"sims": [1], "note_runs": [3, 1], "notes_misplaced": 1, "notes": 5, "note_chars": 500},  # one extra, one short
        {"sims": [1, 2], "note_runs": [2], "notes": 2, "note_chars": 200},  # stopped after its plan
    ]
    s = notes_summary(Benchmark(agents=3, plan_calls=2), rows)
    assert s == {
        "plan_calls": 2, "notes": 13, "notes_per_agent": 4.33, "decision_points": 8, "decision_points_exact": 4,
        "agents_exact": 1, "notes_extra": 2, "notes_missing": 5, "note_chars_per_note": 100.0,
    }  # fmt: skip
    assert notes_summary(Benchmark(agents=3), rows) is None

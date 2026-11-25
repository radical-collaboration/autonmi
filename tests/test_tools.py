"""The `analyze` tool tells a key the model made up from a result the store lost."""

import asyncio
import json
from types import SimpleNamespace

from autonmi.demo.config import Benchmark
from autonmi.demo.host.agent_host import AgentRecord
from autonmi.demo.store import MemoryStore
from autonmi.demo.telemetry import AgentStates
from autonmi.demo.workflow import physics
from autonmi.demo.workflow.tools import inline_tools


def ctx_for(cid: str):
    bench = Benchmark(agents=10)
    rec = AgentRecord(cid)
    ctx = SimpleNamespace(
        bench=bench,
        store=MemoryStore(),
        records={cid: rec},
        candidates={cid: physics.candidate(physics.index_of(cid), bench)},
        states=AgentStates([cid]),
    )
    return ctx, rec, {t.name: t for t in inline_tools(ctx)}


def call(tool, args, cid):
    return json.loads(asyncio.run(tool.ainvoke(args, {"configurable": {"thread_id": cid}})))


def test_analyze_reads_a_written_tensor():
    cid = "mat-000003"
    ctx, rec, tools = ctx_for(cid)
    key = f"res/{cid}/call-1"
    ctx.store.put_tensor(key, physics.spectrum(ctx.candidates[cid], 800.0, 0.1, 16))
    rec.sims.append((800.0, 0.1, key))
    out = call(tools["analyze"], {"result_key": key}, cid)
    assert out["score"] == round(physics.score(ctx.candidates[cid], 800.0, 0.1), 4)
    assert rec.analyses == 1 and rec.store_misses == 0 and rec.wrong_keys == []


def test_a_key_no_simulation_returned_is_the_models_deviation():
    cid = "mat-000003"
    _ctx, rec, tools = ctx_for(cid)
    out = call(tools["analyze"], {"result_key": f"res/{cid}/made-up"}, cid)
    assert "error" in out
    assert rec.wrong_keys == [f"res/{cid}/made-up"] and rec.store_misses == 0


def test_a_wrong_key_is_answered_with_the_keys_simulate_returned():
    cid = "mat-000003"
    _ctx, rec, tools = ctx_for(cid)
    good = f"res/{cid}/chatcmpl-tool-98f6d3e3dc001aef"
    rec.sims.append((800.0, 0.1, good))
    out = call(tools["analyze"], {"result_key": good + "8"}, cid)  # one character too many
    assert out["result_keys_returned_by_simulate"] == [good]
    assert rec.wrong_keys == [good + "8"]


def test_a_written_key_missing_from_the_store_is_a_store_miss():
    cid = "mat-000003"
    _ctx, rec, tools = ctx_for(cid)
    rec.sims.append((800.0, 0.1, f"res/{cid}/call-1"))  # returned by simulate, never written
    out = call(tools["analyze"], {"result_key": f"res/{cid}/call-1"}, cid)
    assert "error" in out
    assert rec.store_misses == 1 and rec.wrong_keys == []


def test_lookups_are_sent_again_after_a_lost_connection():
    """A lookup can safely run twice, so the tool service resends it; Flowgentic does not by default."""
    from autonmi.demo.workflow.tools import LOOKUP

    assert LOOKUP.idempotent

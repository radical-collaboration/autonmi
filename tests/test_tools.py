"""The `analyze` tool tells a key the model made up from a result the store lost."""

import asyncio
import json
from types import SimpleNamespace

from rascal.config import Benchmark
from rascal.host.agent_host import AgentRecord
from rascal.store import MemoryStore
from rascal.telemetry import AgentStates
from rascal.workflow import physics
from rascal.workflow.tools import make_tools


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
    return ctx, rec, {t.name: t for t in make_tools(ctx)}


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


def test_a_written_key_missing_from_the_store_is_a_store_miss():
    cid = "mat-000003"
    _ctx, rec, tools = ctx_for(cid)
    rec.sims.append((800.0, 0.1, f"res/{cid}/call-1"))  # returned by simulate, never written
    out = call(tools["analyze"], {"result_key": f"res/{cid}/call-1"}, cid)
    assert "error" in out
    assert rec.store_misses == 1 and rec.wrong_keys == []

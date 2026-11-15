"""M2's harness: the admission gate, the token estimate, and the characterization's arithmetic."""

import asyncio
import math

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rascal.config import ModelConfig
from rascal.fleet import AdmissionGate, Fleet, TokenEstimator, make_fleet, share_of
from rascal.launch import characterize as ch
from rascal.telemetry.vllm import kv_capacity, parse


def test_gate_counts_tokens_and_requests():
    async def go():
        gate = AdmissionGate(tokens=100, requests=3)
        order = []

        async def req(name, n, hold):
            await gate.acquire(n)
            order.append(name)
            await asyncio.sleep(hold)
            gate.release(n)

        # a and b fit (90 tokens); c (30) waits for a; d is behind c, though it would fit
        await asyncio.gather(req("a", 60, 0.05), req("b", 30, 0.2), req("c", 30, 0.01), req("d", 5, 0.01))
        return gate, order

    gate, order = asyncio.run(go())
    assert order == ["a", "b", "c", "d"]  # first come, first served
    m = gate.metrics(1.0)
    assert m["tokens_in_flight_max"] <= 100 and m["queued"] == 2 and m["blocked_s"] > 0
    assert gate.tokens == 0 and gate.requests == 0


def test_gate_admits_an_oversized_request_alone():
    async def go():
        gate = AdmissionGate(tokens=10, requests=8)
        await gate.acquire(50)
        assert gate.tokens == 50
        gate.release(50)

    asyncio.run(go())


def test_gate_request_cap_and_cancellation():
    async def go():
        gate = AdmissionGate(tokens=10**6, requests=1)
        await gate.acquire(1)
        waiter = asyncio.ensure_future(gate.acquire(1))
        await asyncio.sleep(0.01)
        assert gate.waiting == 1
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert gate.waiting == 0
        gate.release(1)
        await gate.acquire(1)  # the cancelled waiter took nothing
        assert gate.requests == 1

    asyncio.run(go())


def test_caps_are_shared_over_processes():
    assert share_of(220_000, 0.5) == 110_000 and share_of(1, 0.25) == 1
    fleet = make_fleet(ModelConfig(kind="stub", cap_tokens_per_replica=220_000, cap_per_replica=1024), None, share=0.5)
    assert fleet.gates[0].cap_tokens == 110_000 and fleet.gates[0].cap_requests == 512
    off = make_fleet(ModelConfig(kind="stub", cap_tokens_per_replica=0, cap_per_replica=4), None)
    assert off.cap_tokens is None and off.gates[0].cap_requests == 4


def test_token_estimate_follows_the_server():
    est = TokenEstimator()
    assert est.estimate("a", 1000) == 450  # first call, the starting ratio
    est.update("a", 1000, 100, prompt=600, completion=30)
    # the agent's own size from the server, plus what was added since at the delta ratio
    assert est.estimate("a", 1100 + 200) == 630 + int(200 * est.delta_ratio)
    est.update("a", 1300, 0, prompt=700, completion=20)
    assert est.delta_ratio != 0.3


class Usage:
    """A replica that reports prompt, completion and cached tokens."""

    def __init__(self, cached):
        self.cached = cached

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        m = AIMessage("ok")
        m.usage_metadata = {"input_tokens": 100 * len(messages), "output_tokens": 10, "total_tokens": 0,
                            "input_token_details": {"cache_read": self.cached}}  # fmt: skip
        return m


def test_fleet_records_cache_and_gaps():
    fleet = Fleet([Usage(cached=64)], cap=4, cap_tokens=10_000)

    async def go():
        await fleet.ainvoke("a", [HumanMessage("x")])
        await fleet.ainvoke(
            "a", [HumanMessage("x"), AIMessage("y"), ToolMessage("r", tool_call_id="1", name="simulate")]
        )

    asyncio.run(go())
    raw = fleet.raw()
    assert raw["prompt"] == [100, 300] and raw["cached"] == [64, 64]
    assert raw["prev_prompt"] == [-1, 100] and raw["after_sim"] == [0, 1]
    assert raw["gap"][0] == -1.0 and raw["gap"][1] >= 0
    m = fleet.metrics(1.0)
    assert m["cached_tokens"] == 128 and m["calls_with_cache_count"] == 2


def test_prefix_cache_groups():
    calls = {
        "prompt": [500, 800, 900, 1200, 1300],
        "cached": [400, 784, 128, 1184, 128],
        "completion": [20] * 5,
        "prev_prompt": [-1, 500, 800, 900, 1200],
        "after_sim": [0, 0, 1, 0, 1],
        "gap": [-1, 0.01, 20.0, 0.02, 200.0],
        "service": [0.1, 0.2, 0.9, 0.2, 1.1],
    }
    pc = ch.prefix_cache(calls, cache_reported=5)
    assert pc["first_calls"]["calls"] == 1
    sim = pc["after_simulation"]
    assert sim["calls"] == 2 and sim["context_kept_share"] == 0.0 and sim["evicted"] == 2
    assert sim["recomputed_tokens_evicted_mean"] == (772 + 1172) / 2
    other = pc["after_other_tool"]
    assert other["context_kept_share"] == 1.0
    assert [b["gap_s"] for b in pc["after_simulation_by_gap"]] == [[15, 30], [120, 300]]
    assert ch.prefix_cache(calls, cache_reported=0) == {"reported": False, "calls": 5}


def test_bounds_and_throughput():
    b = ch.lower_bounds(100.0, 8000.0, 100, 2000, 2, 20.0, [30.0, 45.0])
    assert b["simulations_s"] == 80.0 and b["model_s"] == 50.0 and b["longest_agent_chain_s"] == 45.0
    assert b["binding"] == "simulations_s" and b["wall_over_bound"] == 1.25 and b["over_wall"] == []
    # a rate too low puts the model's bound above the wall: it does not bind
    b = ch.lower_bounds(100.0, 8000.0, 100, 2000, 2, 5.0, [30.0])
    assert b["model_s"] == 200.0 and b["over_wall"] == ["model_s"] and b["binding"] == "simulations_s"
    t = ch.throughput_over_time(0.0, 10.0, 5.0, [1, 2, 9], [0.5, 6, 7, 8], [11.0])
    assert t["agents_done_per_s"] == [0.4, 0.2] and t["model_calls_per_s"] == [0.2, 0.6]
    assert t["simulations_per_s"] == [0.0, 0.2]  # a late one counts in the last bin


METRICS = """# HELP vllm:num_requests_running x
vllm:num_requests_running{engine="0",model_name="Qwen3-8B"} 12.0
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen3-8B"} 0.25
vllm:prompt_tokens_total{engine="0",model_name="Qwen3-8B"} 1000.0
vllm:prefix_cache_queries_total{engine="0",model_name="Qwen3-8B"} 1000.0
vllm:prefix_cache_hits_total{engine="0",model_name="Qwen3-8B"} 800.0
vllm:cache_config_info{block_size="16",cache_dtype="auto",num_gpu_blocks="30845"} 1.0
vllm:e2e_request_latency_seconds_bucket{le="0.3"} 5.0
"""


def test_vllm_metrics():
    values, info = parse(METRICS)
    assert values["num_requests_running"] == 12 and values["prefix_cache_hits_total"] == 800
    assert "e2e_request_latency_seconds_bucket" not in values
    assert kv_capacity(info) == 30845 * 16
    s = {"t": [0.0, 2.0, 4.0], "num_requests_running": [0, 10, 0], "num_requests_waiting": [0, 2, 0],
         "kv_cache_usage_perc": [0.0, 0.5, 0.1], "prompt_tokens_total": [0, 1000, 3000],
         "generation_tokens_total": [0, 100, 200], "prefix_cache_queries_total": [0, 1000, 3000],
         "prefix_cache_hits_total": [0, 900, 2000], "num_preemptions_total": [0, 0, 0],
         "request_success_total": [0, 5, 10], "request_prefill_kv_computed_tokens_sum": [0, 100, 1000]}  # fmt: skip
    raw = {"series": {"u": s}}
    v = ch.vllm_summary(raw, 0.0, 4.0)["u"]
    assert v["prefix_hit_rate"] == round(2000 / 3000, 4) and v["busy_share"] == round(1 / 3, 4)
    assert v["prompt_tokens_per_s"] == 750.0
    o = ch.vllm_over_time(raw, 0.0, 4.0, 2.0)["replicas"]["u"]
    assert o["prompt_tokens_total_per_s"] == [500.0, 1000.0] and o["num_requests_running"] == [0.0, 10.0]
    ws = ch.working_set(1000, 2, {"prompt": [900, 1100], "completion": [100, 100], "after_sim": [1, 1],
                                  "prev_prompt": [800, 1000]}, 480_000, {"u": v}, 4.0)  # fmt: skip
    assert ws["context_tokens_mean"] == 1100.0 and ws["agents_whose_context_fits"] == 436
    assert math.isclose(ws["kv_turnover_s"], 480_000 / ((1000 + 200) / 4.0), rel_tol=1e-3)

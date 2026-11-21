"""The rate probe: the conversations a campaign keeps, replayed at N requests in flight."""

import asyncio
import json
import time

import pytest
from test_end_to_end import campaign

from rascal.launch import rate


@pytest.fixture(scope="module")
def kept(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kept")
    s = campaign(tmp, "local", 30, launch={"keep_conversations": 12}, plan_calls=1, tool_result_tokens=200)
    assert s["ok"]
    return tmp / "run"


def test_a_campaign_keeps_the_conversations_of_its_first_agents(kept):
    bench, convs, tools = rate.conversations(kept)
    assert bench.plan_calls == 1 and len(convs) == 12
    names = {t["function"]["name"] for t in tools}
    assert names == {"simulate", "lookup_reference", "analyze", "report", "note"}
    for calls in convs:
        assert [c.depth for c in calls] == list(range(len(calls)))
        assert len(calls) == bench.model_calls_per_agent((len(calls) - 3) // 3)  # lookup, report, DONE; 3 per sim
        assert calls[0].messages[0]["role"] == "system" and len(calls[0].messages) == 2
        assert sum(c.decision for c in calls) == (len(calls) - 3) // 3 + 1  # one per decision point
        assert calls[-1].expects_tool is False and all(c.expects_tool for c in calls[:-1])
        # each prompt extends the one before it
        for a, b in zip(calls, calls[1:]):
            assert b.messages[: len(a.messages)] == a.messages


def fake_server(latency: float = 0.01):
    seen = []

    async def send(call: rate.Call, budget: int) -> dict:
        seen.append((call.conv, call.depth, budget))
        t0 = time.time()
        await asyncio.sleep(latency)
        n = len(json.dumps(call.messages)) // 4
        return {"t0": t0, "t1": time.time(), "prompt": n, "completion": 20 + budget // 2, "cached": n // 2,
                "thinking": budget // 2, "tool": call.expects_tool}  # fmt: skip

    return send, seen


def test_cached_agents_walk_their_conversations_call_by_call(kept):
    _, convs, _ = rate.conversations(kept)
    send, seen = fake_server()
    records = asyncio.run(rate.run_point(convs, 4, "cached", 128, send, min_calls=60, min_s=0.3, max_s=5))
    by_agent: dict[int, list] = {}
    for r in records[:-1]:
        by_agent.setdefault(r["worker"], []).append((r["conv"], r["depth"]))
    for a, steps in by_agent.items():
        for (c0, d0), (c1, d1) in zip(steps, steps[1:]):
            assert (c1, d1) == (c0, d0 + 1) or d1 == 0  # the next call, or the next conversation
    assert all(b == (128 if convs[c][d].decision else 0) for c, d, b in seen)
    p = rate.summarize(records, 4, "cached", 128)
    assert p["calls"] >= 60 and p["calls_per_s"] > 0 and p["errors"] == 0
    assert p["prefix_cache_hit"] == pytest.approx(0.5, abs=0.01)
    assert p["thinking_per_decision_call"]["p50"] == 64 and p["no_tool_where_recorded"] == 0
    late = rate.summarize(records, 4, "cached", 128, warmup_s=0.1)
    assert late["calls_after_warmup"] > 0 and late["calls_per_s_after_warmup"] > 0


def test_evicted_workers_take_the_queue_in_turn(kept):
    _, convs, _ = rate.conversations(kept)
    send, seen = fake_server()
    records = asyncio.run(rate.run_point(convs, 3, "evicted", 0, send, min_calls=60, min_s=0.3, max_s=5))
    # a conversation comes back only after the others in the queue: its calls are spread out
    order = [c for c, _, _ in seen]
    gaps = [
        j - i
        for c in set(order)
        for i, j in zip(*(lambda xs: (xs, xs[1:]))([k for k, x in enumerate(order) if x == c]))
    ]
    assert min(gaps) >= len(convs) - 3 - 1
    p = rate.summarize(records, 3, "evicted", 0)
    assert p["calls"] >= 60 and p["conversations_touched"] == len(convs)
    with pytest.raises(ValueError, match="more conversations"):
        asyncio.run(rate.run_point(convs, len(convs), "evicted", 0, send))


def test_the_table(kept):
    _, convs, _ = rate.conversations(kept)
    send, _ = fake_server()
    records = asyncio.run(rate.run_point(convs, 2, "cached", 0, send, min_calls=20, min_s=0.1, max_s=5))
    t = rate.table([rate.summarize(records, 2, "cached", 0)])
    assert t.splitlines()[0].startswith("| mode | budget | N | calls/s") and "| cached | 0 | 2 |" in t


def test_copies_share_the_system_prompt_and_nothing_after_it(kept):
    _, convs, _ = rate.conversations(kept)
    big = rate.pool(convs, 3)
    assert len(big) == 3 * len(convs) and [c[0].conv for c in big] == list(range(len(big)))
    a, b = convs[0], big[len(convs)]  # conversation 0 and its first copy
    assert len(a) == len(b) and b[0].messages[0] == a[0].messages[0]  # the system prompt
    assert b[0].messages[1]["content"] == a[0].messages[1]["content"] + " Run 1."
    for x, y in zip(a, b):
        assert y.messages[2:] == x.messages[2:] and (y.decision, y.expects_tool) == (x.decision, x.expects_tool)
    assert rate.context_tokens(a) > 0


def _convs(n: int = 6, calls: int = 4) -> list[list[rate.Call]]:
    """Synthetic conversations, for the window's own logic."""
    return [
        [rate.Call(c, d, [{"role": "user", "content": "x" * (100 * (d + 1))}], d == 0, True) for d in range(calls)]
        for c in range(n)
    ]


def test_a_window_that_never_opens_says_so():
    convs = _convs()
    fast, _ = fake_server(0.01)

    async def send(call: rate.Call, budget: int) -> dict:
        if call.conv == 0:  # one worker's first call outlasts the point: the window never opens
            await asyncio.sleep(60)
        return await fast(call, budget)

    records = asyncio.run(rate.run_point(convs, 2, "cached", 0, send, min_calls=10, min_s=0.1, max_s=1.0))
    p = rate.summarize(records, 2, "cached", 0)
    assert p["window_opened"] is False and p["calls"] > 0
    assert p["window_s"] == pytest.approx(records[-1]["window"][1] - records[-1]["t_start"], abs=0.05)
    send_ok, _ = fake_server(0.01)
    ok = asyncio.run(rate.run_point(convs, 2, "cached", 0, send_ok, min_calls=10, min_s=0.1, max_s=5))
    assert rate.summarize(ok, 2, "cached", 0)["window_opened"] is True


def test_the_rate_after_the_warm_up_needs_a_span_as_long_as_the_window_minimum():
    convs = _convs()
    send, _ = fake_server(0.01)
    records = asyncio.run(rate.run_point(convs, 2, "evicted", 0, send, min_calls=10, min_s=0.4, max_s=5))
    meta = records[-1]
    length = meta["window"][1] - meta["t_start"]
    long = rate.summarize(records, 2, "evicted", 0, warmup_s=length - 0.5)
    assert long["after_warmup_s"] == pytest.approx(0.5, abs=0.06) and long["calls_per_s_after_warmup"] > 0
    short = rate.summarize(records, 2, "evicted", 0, warmup_s=length - 0.2)
    assert short["after_warmup_s"] == pytest.approx(0.2, abs=0.06) and short["calls_after_warmup"] > 0
    assert short["calls_per_s_after_warmup"] is None  # a few seconds' count, at a real point's scale
    past = rate.summarize(records, 2, "evicted", 0, warmup_s=length + 1)
    assert past["after_warmup_s"] == 0.0 and past["calls_per_s_after_warmup"] is None

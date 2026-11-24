"""The rate probe: the conversations a campaign keeps, replayed at N requests in flight."""

import asyncio
import itertools
import json
import time

import pytest
from test_end_to_end import campaign

from autonmi.demo.launch import rate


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
        for a, b in itertools.pairwise(calls):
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
    for steps in by_agent.values():
        for (c0, d0), (c1, d1) in itertools.pairwise(steps):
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


def test_kept_conversations_come_in_the_order_of_their_agents(kept):
    # the hosts write them as the agents end; the probe orders them by agent, which says nothing of their length
    _, convs, _ = rate.conversations(kept)
    tasks = [next(m["content"] for m in calls[0].messages if m["role"] == "user") for calls in convs]
    assert all(f"mat-{i:06d}" in t for i, t in enumerate(tasks))
    _, first, _ = rate.conversations(kept, limit=3)
    assert [c[0].messages for c in first] == [c[0].messages for c in convs[:3]]


def _short_first(n: int = 40) -> list[list[rate.Call]]:
    """Conversations in the order agents end: the short ones (4 calls) first, then the long ones (12)."""
    return [
        [rate.Call(c, d, [{"role": "user", "content": "x"}], False, True) for d in range(4 if c < n // 2 else 12)]
        for c in range(n)
    ]


def test_cached_agents_start_on_a_shuffled_choice_of_conversations():
    convs = _short_first()
    send, _ = fake_server()
    records = asyncio.run(rate.run_point(convs, 8, "cached", 0, send, min_calls=40, min_s=0.3, max_s=5))
    starts = {r["conv"] for r in records[:-1] if r["first"]}
    assert len(starts) == 8 and any(c >= 20 for c in starts)  # not the 8 shortest, as `a % len` took
    p = rate.summarize(records, 8, "cached", 0, depth_all=rate.depth_mean(convs))
    assert p["depth_mean_conversations"] == round((20 * 6 + 20 * 66) / (20 * 4 + 20 * 12), 2)
    assert rate.summarize(records, 8, "cached", 0)["depth_mean_conversations"] is None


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


@pytest.mark.parametrize("mode", ["cached", "evicted"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_window_that_never_opens_says_so(mode, seed):
    convs = _convs()
    fast, _ = fake_server(0.01)
    calls = {"n": 0}

    async def send(call: rate.Call, budget: int) -> dict:
        calls["n"] += 1
        if calls["n"] == 1:  # the first call sent is a worker's first: it outlasts the point, so the window never opens
            await asyncio.sleep(60)
        return await fast(call, budget)

    records = asyncio.run(rate.run_point(convs, 2, mode, 0, send, min_calls=10, min_s=0.1, max_s=1.0, seed=seed))
    p = rate.summarize(records, 2, mode, 0)
    assert p["window_opened"] is False and p["window_complete"] is False and p["calls"] > 0
    assert p["window_s"] == pytest.approx(records[-1]["window"][1] - records[-1]["t_start"], abs=0.05)
    send_ok, _ = fake_server(0.01)
    ok = asyncio.run(rate.run_point(convs, 2, mode, 0, send_ok, min_calls=10, min_s=0.1, max_s=5, seed=seed))
    assert rate.summarize(ok, 2, mode, 0)["window_opened"] is True


def test_a_window_cut_off_at_max_s_says_so():
    convs = _convs()
    send, _ = fake_server(0.01)
    # it opens, but max_s comes before the rule's 100,000 calls
    cut = asyncio.run(rate.run_point(convs, 2, "evicted", 0, send, min_calls=100_000, min_s=0.1, max_s=1.0))
    p = rate.summarize(cut, 2, "evicted", 0)
    assert (p["window_opened"], p["window_complete"]) == (True, False) and p["calls"] > 0
    closed = asyncio.run(rate.run_point(convs, 2, "evicted", 0, send, min_calls=10, min_s=0.1, max_s=5))
    assert rate.summarize(closed, 2, "evicted", 0)["window_complete"] is True
    # points written before the flag read as complete
    old = [*closed[:-1], {k: v for k, v in closed[-1].items() if k != "window_complete"}]
    assert rate.summarize(old, 2, "evicted", 0)["window_complete"] is True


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


def test_the_servers_counters_over_a_window():
    url = "http://srv:8000"
    series = {
        "t": [0.0, 1.0, 2.0, 3.0],
        "kv_cache_usage_perc": [0.1, 0.5, 0.7, 0.9],
        "num_requests_running": [1, 4, 4, 2],
        "num_requests_waiting": [0, 2, None, 0],
        "prompt_tokens_total": [0, 1000, 3000, 5000],
        "generation_tokens_total": [0, 10, 30, 50],
        "request_prefill_kv_computed_tokens_sum": [0, 500, 1500, 2500],
        "num_preemptions_total": [0, 0, 0, None],
    }
    raw = {"series": {url: series, "http://idle:8000": {**series, "t": [9.0]}},
           "cache_info": {url: {"num_gpu_blocks": "100", "block_size": "16"}}}  # fmt: skip
    v = rate.vllm_window(raw, 0.5, 3.0)
    assert list(v) == [url]  # a server with fewer than two samples in the window is left out
    w = v[url]
    assert w["kv_cache_usage"] == {"mean": 0.7, "max": 0.9} and w["waiting"] == {"mean": 1.0, "max": 2}
    assert w["prompt_tokens_per_s"] == 2000.0 and w["prompt_tokens_computed_per_s"] == 1000.0
    assert w["generation_tokens_per_s"] == 20.0 and w["preemptions_per_s"] is None
    assert w["kv_capacity_tokens"] == 1600


class FakeServer:
    """A model server that speaks enough of vLLM's OpenAI API and metrics for the probe: every reply
    a `note` call with some reasoning, half its prompt from the prefix cache."""

    def __init__(self, kv_tokens: int) -> None:
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.bodies: list[dict] = []
        self.prompt = self.generated = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _send(self, body: bytes, kind: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                metrics = (
                    f'vllm:num_requests_running{{model_name="m"}} 1\n'
                    f'vllm:num_requests_waiting{{model_name="m"}} 0\n'
                    f'vllm:kv_cache_usage_perc{{model_name="m"}} 0.5\n'
                    f'vllm:prompt_tokens_total{{model_name="m"}} {server.prompt}\n'
                    f'vllm:generation_tokens_total{{model_name="m"}} {server.generated}\n'
                    f'vllm:request_prefill_kv_computed_tokens_sum{{model_name="m"}} {server.prompt // 2}\n'
                    f'vllm:cache_config_info{{block_size="16",num_gpu_blocks="{kv_tokens // 16}"}} 1.0\n'
                )
                self._send(metrics.encode(), "text/plain")

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.bodies.append(body)
                time.sleep(0.005)
                prompt = len(json.dumps(body["messages"])) // 4
                server.prompt += prompt
                server.generated += 20
                reply = {
                    "id": "r", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                        "role": "assistant", "content": None, "reasoning_content": "a" * 30,
                        "tool_calls": [{"id": "t", "type": "function",
                                        "function": {"name": "note", "arguments": '{"text": "x"}'}}]}}],
                    "usage": {"prompt_tokens": prompt, "completion_tokens": 20, "total_tokens": prompt + 20,
                              "prompt_tokens_details": {"cached_tokens": prompt // 2}},
                }  # fmt: skip
                self._send(json.dumps(reply).encode(), "application/json")

        class Server(ThreadingHTTPServer):
            request_queue_size = 256  # the default 5 drops connections when many requests arrive at once

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()


def test_the_sender_asks_for_the_budget_and_reads_the_reply():
    from autonmi.demo.config import ModelConfig

    srv = FakeServer(kv_tokens=16_000)
    try:
        model = ModelConfig(name="Qwen3-8B")
        send = rate.openai_sender(srv.url, "key", model, [{"type": "function", "function": {"name": "note"}}], 512)
        call = rate.Call(0, 3, [{"role": "user", "content": "x" * 400}], True, True)
        rec = asyncio.run(send(call, 64))
        plain = asyncio.run(send(call, 0))
    finally:
        srv.close()
    thought, nothing = srv.bodies
    assert thought["thinking_token_budget"] == 64 and thought["max_tokens"] == 512 + 64
    assert thought["chat_template_kwargs"] == model.thinking_on and thought["temperature"] == 0
    assert "thinking_token_budget" not in nothing and nothing["max_tokens"] == 512
    assert nothing["chat_template_kwargs"] == model.thinking_off
    prompt = len(json.dumps(call.messages)) // 4
    assert (rec["prompt"], rec["cached"], rec["completion"], rec["tool"]) == (prompt, prompt // 2, 20, True)
    # thinking tokens without a tokenizer: the completion's tokens shared by characters, reasoning against the rest
    assert rec["thinking"] == round(20 * 30 / (30 + len('{"text": "x"}'))) and plain["t1"] >= plain["t0"]


def test_the_probe_end_to_end_against_a_server(kept, tmp_path):
    _, convs, _ = rate.conversations(kept)
    tokens = sum(rate.context_tokens(c) for c in convs)
    kv = int(1.5 * tokens) // 16 * 16  # the kept contexts fill 2/3 of it: the evicted walk takes copies
    srv = FakeServer(kv_tokens=kv)
    out = tmp_path / "rates.json"
    try:
        argv = ["--run", str(kept), "--endpoint", srv.url, "--ns", "2", "--modes", "cached,evicted", "--think-budgets",
                "64", "--min-calls", "10", "--min-s", "2.2", "--max-s", "10", "--pause-s", "0", "--raw-dir",
                str(tmp_path / "raw"), "--out", str(out), "--label", "fake"]  # fmt: skip
        assert rate.main(argv) == 0
    finally:
        srv.close()
    r = json.loads(out.read_text())
    assert r["evicted_copies"] == -(-2 * kv // int(tokens)) >= 3 and r["conversations"] == len(convs)
    assert r["kv_capacity_tokens"] == kv and r["label"] == "fake"
    cached, evicted = r["points"]
    assert (cached["mode"], evicted["mode"]) == ("cached", "evicted") and cached["window_opened"]
    assert evicted["conversations_touched"] > len(convs)  # the copies
    assert all(p["calls"] >= 10 and p["errors"] == 0 and p["prefix_cache_hit"] == pytest.approx(0.5, abs=0.01)
               for p in r["points"])  # fmt: skip
    v = next(iter(cached["vllm"].values()))
    assert v["kv_capacity_tokens"] == kv and v["prompt_tokens_per_s"] > 0
    budgets = {b.get("thinking_token_budget", 0) for b in srv.bodies}
    assert budgets == {0, 64}  # decision calls think, the others don't
    assert sorted(p.name for p in (tmp_path / "raw").iterdir()) == ["rate-cached-64-2.jsonl", "rate-evicted-64-2.jsonl"]
    assert "| cached | 64 | 2 |" in r["table"]


def test_every_host_that_keeps_conversations_writes_them_and_the_tools(tmp_path):
    s = campaign(tmp_path, "local", 20, launch={"keep_conversations": 20}, plan_calls=1)
    assert s["ok"]
    raw = tmp_path / "run" / "raw"
    assert sorted(p.name for p in raw.glob("conversations-*.jsonl")) == [
        "conversations-0.jsonl",
        "conversations-1.jsonl",
    ]
    tools = json.loads((raw / "tools.json").read_text())
    assert sorted(t["function"]["name"] for t in tools) == ["analyze", "lookup_reference", "note", "report", "simulate"]
    note = next(t for t in tools if t["function"]["name"] == "note")["function"]["parameters"]
    assert list(note["properties"]) == ["text"]  # the injected state, call id and config stay hidden from the model
    _, convs, _ = rate.conversations(tmp_path / "run")
    assert len(convs) == 20


def test_the_cached_walk_needs_a_conversation_per_agent(kept, tmp_path):
    convs = _convs()
    send, _ = fake_server(0.01)
    with pytest.raises(ValueError, match="a conversation per agent"):
        asyncio.run(rate.run_point(convs, len(convs) + 1, "cached", 0, send))
    # the probe gives the cached walk copies when N exceeds the kept conversations
    _, kept_convs, _ = rate.conversations(kept)
    srv = FakeServer(kv_tokens=1_600_000)
    out = tmp_path / "rates.json"
    try:
        argv = ["--run", str(kept), "--endpoint", srv.url, "--ns", str(len(kept_convs) + 4), "--modes", "cached",
                "--min-calls", "40", "--min-s", "0.3", "--max-s", "10", "--pause-s", "0", "--out", str(out)]  # fmt: skip
        assert rate.main(argv) == 0
    finally:
        srv.close()
    (p,) = json.loads(out.read_text())["points"]
    assert p["errors"] == 0 and p["conversations_touched"] > len(kept_convs)  # copies of the kept ones

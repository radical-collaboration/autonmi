"""One model server's rate on a setting's own conversations: calls/s and generated tokens/s at N
requests in flight, as spike part 2's G2 measured it, for any setting of the benchmark.

    python -m autonmi.demo.launch.rate --run RUN_DIR --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key \\
        --ns 64,128 --modes cached,evicted --think-budgets 0,256 --out rates.json

The load replays the conversations a campaign kept (`autonmi-launch --keep-conversations k`): each
call sends a recorded conversation up to one of its model calls, with the run's tools and the
model's settings, and lets the server answer; the answer is counted and dropped. So the prompts have
the setting's exact shape (its tool results, notes, context lengths), and the replies are the
model's own. A decision call (`autonmi.demo.workflow.graph.decision_call`) gets the thinking budget.

Two ways to walk the conversations:

- `cached`: N agents, each walking one conversation call by call, then the next (in a shuffled
  order, as the evicted walk's queue), as G2's agents did.
  An agent's context stays in the server's prefix cache while the cache holds the N agents'
  contexts. Each agent starts at a random depth (a steady state at once); its first call prefills
  its whole history, so a point's window opens when every agent has made its first call.
- `evicted`: a queue of the P kept conversations, each at a random depth; N workers take the queue's
  head and put the conversation back at its tail, one call further, as a campaign's first-come
  first-served admission does when many agents wait. When the P contexts exceed the KV cache, an
  agent's context is gone by the time it comes back, so every call recomputes it: what a campaign of
  10K agents or more sees (M2). When the kept conversations' contexts fit in the KV cache, the
  queue holds copies of each (`pool`): the task message of copy j ends with " Run j.", so the copies
  share the system prompt, as agents do, and nothing after it. By default the copies' contexts make
  twice the server's KV cache.

A point's window opens when every worker has made its first call and closes after `min_calls`
calls, `min_s` seconds and twice the median latency so far, or at `max_s`. Rates count the calls
that end in the window; the server's counters (`autonmi.demo.telemetry.vllm`) are read every second. A
window that has not opened by `max_s` starts at the point's start, and the point says so
(`window_opened: false`); a window that `max_s` cut off before the rule closed it says so too
(`window_complete: false`): its rate is not G2's steady state, and `autonmi.demo.launch.size` refuses it
unless the entry asks for the rate after the warm-up. For slow points that rate, after the first
`warmup_s`, is given too, when that span is at least `min_s`.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import random
import statistics
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonmi.demo.config import Benchmark, ModelConfig
from autonmi.demo.telemetry import percentiles


@dataclass(frozen=True)
class Call:
    conv: int  # the conversation's index
    depth: int  # the model call's index in its conversation
    messages: list  # the prompt, in OpenAI's format
    decision: bool  # a decision call: it gets the thinking budget
    expects_tool: bool  # the recorded reply called a tool


def conversations(run_dir: str | Path, limit: int = 0) -> tuple[Benchmark, list[list[Call]], list[dict]]:
    """The run's benchmark, its kept conversations as calls, and its tools in OpenAI's format.

    The hosts write the conversations in the order their agents ended, so the first ones are the
    shortest: the agents that ran the fewest simulations finish first. They are returned in the
    order of their agents' indices, which has nothing to do with their length, so that the first
    `limit` of them, or the first N a walk takes, have the setting's mix of calls."""
    from langchain_core.messages import AIMessage, convert_to_openai_messages, messages_from_dict

    from autonmi.demo.workflow.graph import decision_call

    run_dir = Path(run_dir)
    bench = Benchmark.from_dict(json.loads((run_dir / "summary.json").read_text())["params"]["benchmark"])
    kept = [
        json.loads(line)
        for f in sorted((run_dir / "raw").glob("conversations-*.jsonl"))
        for line in f.read_text().splitlines()
    ]
    kept.sort(key=lambda k: k["cid"])  # mat-000000, mat-000001, ...: by the agent's index
    convs: list[list[Call]] = []
    for k in kept:
        msgs = messages_from_dict(k["messages"])
        dicts = convert_to_openai_messages(msgs)
        if len(dicts) != len(msgs):  # one dict per message, so a prompt is a slice
            dicts = None
        calls = []
        for j, m in enumerate(msgs):
            if isinstance(m, AIMessage):
                prompt = dicts[:j] if dicts is not None else convert_to_openai_messages(msgs[:j])
                calls.append(Call(len(convs), len(calls), prompt, decision_call(msgs[:j], bench), bool(m.tool_calls)))
        if calls:
            convs.append(calls)
        if limit and len(convs) >= limit:
            break
    saved = run_dir / "raw" / "tools.json"  # the tools as the model servers saw them
    tools = json.loads(saved.read_text()) if saved.exists() else tool_schemas(bench)
    return bench, convs, tools


def tool_schemas(bench: Benchmark) -> list[dict]:
    """The workflow's tools in OpenAI's format, from their argument models, for runs that did not save
    `raw/tools.json`."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from autonmi.demo.host.compute import SimulateArgs
    from autonmi.demo.workflow.tools import LOOKUP, LookupArgs, inline_tools

    def schema(name: str, description: str, args) -> dict:
        params = args.model_json_schema()
        params.pop("title", None)
        params.pop("description", None)
        return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}

    return [
        schema("simulate", SimulateArgs.__doc__ or "", SimulateArgs),
        schema("lookup_reference", LOOKUP.description, LookupArgs),
        *(convert_to_openai_tool(t) for t in inline_tools(SimpleNamespace(bench=bench))),
    ]


def depth_mean(convs: list[list[Call]]) -> float:
    """The mean depth of the conversations' calls: what a point's own `depth_mean` should come near,
    if its window took the setting's mix of calls."""
    depths = [c.depth for calls in convs for c in calls]
    return statistics.fmean(depths) if depths else 0.0


def context_tokens(calls: list[Call]) -> float:
    """A conversation's mean prompt over its calls, in tokens, at four characters a token."""
    return sum(len(json.dumps(c.messages)) for c in calls) / len(calls) / 4


def pool(convs: list[list[Call]], copies: int) -> list[list[Call]]:
    """`copies` copies of the conversations: copy j's task message (the first user message) ends with
    " Run j.", so copies share the system prompt and nothing after it. Copy 0 is the original."""
    out = list(convs)
    for j in range(1, copies):
        for calls in convs:
            first = calls[-1].messages
            k = next(i for i, m in enumerate(first) if m.get("role") == "user")
            salted = {**first[k], "content": f"{first[k]['content']} Run {j}."}
            out.append(
                [
                    Call(len(out), c.depth, [*c.messages[:k], salted, *c.messages[k + 1 :]], c.decision, c.expects_tool)
                    for c in calls
                ]
            )
    return out


def openai_sender(
    url: str, key: str, model: ModelConfig, tools: list[dict], max_tokens: int, tokenizer=None, connections: int = 1024
) -> Callable[[Call, int], Awaitable[dict]]:
    """A function that sends one call to the server at `url` with a thinking budget, and returns its record."""
    import httpx
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=url.rstrip("/") + "/v1",
        api_key=key or "EMPTY",
        timeout=1800.0,
        max_retries=0,
        http_client=httpx.AsyncClient(
            limits=httpx.Limits(max_connections=connections, max_keepalive_connections=connections), timeout=1800.0
        ),
    )

    async def send(call: Call, budget: int) -> dict:
        body: dict[str, Any] = {"chat_template_kwargs": dict(model.thinking_on if budget else model.thinking_off)}
        if budget:
            body["thinking_token_budget"] = budget
        t0 = time.time()
        r = await client.chat.completions.create(
            model=model.name, messages=call.messages, tools=tools, temperature=0,
            max_tokens=max_tokens + budget, extra_body=body,
        )  # fmt: skip
        t1 = time.time()
        msg = r.choices[0].message
        extra = getattr(msg, "model_extra", None) or {}
        reasoning = getattr(msg, "reasoning", None) or extra.get("reasoning") or extra.get("reasoning_content") or ""
        u = r.usage
        details = getattr(u, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", None) if details is not None else None
        thinking = 0
        if reasoning:
            if tokenizer is not None:
                thinking = len(tokenizer.encode(reasoning, add_special_tokens=False).ids)
            else:
                visible = len(msg.content or "") + sum(len(c.function.arguments or "") for c in msg.tool_calls or [])
                thinking = round(u.completion_tokens * len(reasoning) / (len(reasoning) + visible))
        return {
            "t0": t0, "t1": t1, "prompt": u.prompt_tokens, "completion": u.completion_tokens,
            "cached": cached, "thinking": thinking, "tool": bool(msg.tool_calls),
        }  # fmt: skip

    return send


async def run_point(
    convs: list[list[Call]],
    n: int,
    mode: str,
    budget: int,
    send: Callable[[Call, int], Awaitable[dict]],
    min_calls: int = 600,
    min_s: float = 60.0,
    max_s: float = 300.0,
    seed: int = 0,
) -> list[dict]:
    """Runs one point; returns every call's record, with `in_window` set for the calls that count."""
    if mode not in ("cached", "evicted"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "evicted" and len(convs) <= n:
        raise ValueError(f"evicted needs more conversations ({len(convs)}) than requests in flight ({n})")
    if mode == "cached" and len(convs) < n:  # agents sharing a conversation would share its cached context
        raise ValueError(f"cached needs a conversation per agent ({len(convs)} for {n}): give copies (`pool`)")
    # the seed's string keeps the demo's old name: the workload's results depend on it
    rng = random.Random(f"rascal-rate/{seed}/{mode}/{n}/{budget}")
    records: list[dict] = []
    started: set[int] = set()  # workers that finished their first call
    window: dict[str, float] = {}
    queue = collections.deque((c, rng.randrange(len(convs[c]))) for c in rng.sample(range(len(convs)), len(convs)))
    order = rng.sample(range(len(convs)), len(convs))  # the cached walk's conversations, shuffled as the queue's

    async def one(worker: int, call: Call, first: bool) -> None:
        try:
            rec = await send(call, budget if call.decision else 0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed call is counted, not fatal
            rec = {"t0": time.time(), "t1": time.time(), "error": f"{type(exc).__name__}: {exc}"[:300]}
        rec.update(worker=worker, conv=call.conv, depth=call.depth, decision=call.decision,
                   expects_tool=call.expects_tool, first=first)  # fmt: skip
        records.append(rec)
        if worker not in started:
            started.add(worker)
            if len(started) == n:
                window["open"] = time.time()

    async def agent(a: int) -> None:  # cached: one conversation after another, call by call
        c = order[a % len(order)]
        d = rng.randrange(len(convs[c]))
        first = True
        k = 0
        while True:
            await one(a, convs[c][d], first)
            first = False
            d += 1
            if d == len(convs[c]):
                k += 1
                c, d = order[(a + k * n) % len(order)], 0

    async def worker(w: int) -> None:  # evicted: the queue's head, then back to its tail
        first = True
        while True:
            c, d = queue.popleft()
            try:
                await one(w, convs[c][d], first)
            finally:
                queue.append((c, (d + 1) % len(convs[c])))
            first = False

    tasks = [asyncio.create_task(agent(a) if mode == "cached" else worker(a)) for a in range(n)]
    t_start = time.time()
    try:
        while True:
            await asyncio.sleep(0.5)
            now = time.time()
            if now - t_start > max_s:
                window["opened"] = "open" in window  # if not, the rate below includes the ramp
                window["complete"] = False  # cut off: not closed by the rule
                window.setdefault("open", t_start)
                break
            if "open" not in window:
                continue
            done = [r for r in records if r["t1"] >= window["open"] and "error" not in r]
            lat = [r["t1"] - r["t0"] for r in done]
            if (
                len(done) >= min_calls
                and now - window["open"] >= min_s
                and now - window["open"] >= 2 * (statistics.median(lat) if lat else 0)
            ):
                window["complete"] = True
                break
    finally:
        window["close"] = time.time()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    for r in records:
        r["in_window"] = window["open"] <= r["t1"] <= window["close"]
    records.append(
        {"window": [window["open"], window["close"]], "t_start": t_start, "window_opened": window.get("opened", True),
         "window_complete": window.get("complete", False), "min_s": min_s}
    )  # fmt: skip
    return records


def summarize(
    records: list[dict],
    n: int,
    mode: str,
    budget: int,
    vllm: dict | None = None,
    warmup_s: float = 60.0,
    depth_all: float | None = None,
) -> dict:
    """A point's rates, tokens, latencies and deviations from its records, and the server's counters.
    With `depth_all`, the mean depth of all the conversations' calls (`depth_mean`), beside the
    window's: a window well below it sampled the short, shallow calls, and its rate is too high."""
    meta = records[-1]
    t_open, t_close = meta["window"]
    span = max(t_close - t_open, 1e-9)
    win = [r for r in records[:-1] if r.get("in_window") and "error" not in r]
    lat = [r["t1"] - r["t0"] for r in win]
    prompt = sum(r["prompt"] for r in win)
    cached = [r["cached"] for r in win if r.get("cached") is not None]
    decisions = [r for r in win if r["decision"]]
    # Slow servers leave a short window after the warm-up; with contexts recomputed anyway, the calls
    # that end after the point's first `warmup_s` count as well (G2's window is the stricter measure).
    # That rate is given only over a span as long as the window's minimum: a fast point closes soon
    # after the warm-up, and a few seconds' count says little.
    after = [r for r in records[:-1] if "error" not in r and r["t1"] >= meta["t_start"] + warmup_s]
    after_span = t_close - meta["t_start"] - warmup_s
    after_ok = after_span > 0 and after_span >= meta.get("min_s", 0.0)
    out = {
        "n": n,
        "mode": mode,
        "think_budget": budget,
        "window_s": round(span, 1),
        # False when not every worker finished its first call by `max_s`: the window then starts at the
        # point's start, and `calls_per_s` counts the ramp, when few calls end
        "window_opened": meta.get("window_opened", True),
        # False when `max_s` closed the window before `min_calls`, `min_s` and twice the median latency did
        "window_complete": meta.get("window_complete", True),
        "calls": len(win),
        "calls_per_s": round(len(win) / span, 3),
        "calls_after_warmup": len(after),
        "after_warmup_s": round(max(after_span, 0.0), 1),
        "calls_per_s_after_warmup": round(len(after) / after_span, 3) if after_ok else None,
        "output_tokens_per_s": round(sum(r["completion"] for r in win) / span, 1),
        "prompt_tokens_per_call": round(prompt / len(win), 1) if win else None,
        "completion_tokens_per_call": round(sum(r["completion"] for r in win) / len(win), 1) if win else None,
        "prefix_cache_hit": round(sum(cached) / prompt, 4) if cached and prompt else None,
        "prompt_tokens_computed_per_s": round((prompt - sum(cached)) / span, 1) if cached else None,
        "latency_s": percentiles(lat, ps=(50, 90, 99)) if lat else None,
        "decision_calls": len(decisions),
        "thinking_per_decision_call": percentiles([r["thinking"] for r in decisions], ps=(10, 50, 90))
        if decisions and budget
        else None,
        "decisions_without_tool_call": sum(1 for r in decisions if not r["tool"]),
        "no_tool_where_recorded": sum(1 for r in win if r["expects_tool"] and not r["tool"]),
        "errors": sum(1 for r in records[:-1] if "error" in r),
        "depth_mean": round(statistics.fmean(r["depth"] for r in win), 2) if win else None,
        "depth_mean_conversations": round(depth_all, 2) if depth_all is not None else None,
        "conversations_touched": len({r["conv"] for r in win}),
    }
    if vllm:
        out["vllm"] = vllm_window(vllm, t_open, t_close)
    return out


def vllm_window(raw: dict, t0: float, t1: float) -> dict:
    """The server's gauges (mean, max) and counters (per second) over a window, from `VllmSampler.raw()`."""
    from autonmi.demo.telemetry.vllm import kv_capacity

    out: dict[str, Any] = {}
    for url, s in raw["series"].items():
        idx = [i for i, t in enumerate(s["t"]) if t0 <= t <= t1]
        if len(idx) < 2:
            continue
        a, b = idx[0], idx[-1]
        dt = s["t"][b] - s["t"][a] or 1.0

        def gauge(name: str) -> dict | None:
            v = [s[name][i] for i in idx if s[name][i] is not None]
            return {"mean": round(statistics.fmean(v), 3), "max": round(max(v), 3)} if v else None

        def rate(name: str) -> float | None:
            x, y = s[name][a], s[name][b]
            return round((y - x) / dt, 2) if x is not None and y is not None else None

        out[url] = {
            "kv_cache_usage": gauge("kv_cache_usage_perc"),
            "running": gauge("num_requests_running"),
            "waiting": gauge("num_requests_waiting"),
            "prompt_tokens_per_s": rate("prompt_tokens_total"),
            "generation_tokens_per_s": rate("generation_tokens_total"),
            "prompt_tokens_computed_per_s": rate("request_prefill_kv_computed_tokens_sum"),
            "preemptions_per_s": rate("num_preemptions_total"),
            "kv_capacity_tokens": kv_capacity(raw["cache_info"].get(url, {})),
        }
    return out


def table(points: list[dict]) -> str:
    """The points as a Markdown table."""
    head = "| mode | budget | N | calls/s | output tok/s | prompt tok/call | out tok/call | prefix hits | p50 s | p99 s | KV use mean | waiting mean | no tool |"
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    for p in points:
        v = next(iter((p.get("vllm") or {}).values()), {})
        lat = p.get("latency_s") or {}
        kv, wait = v.get("kv_cache_usage") or {}, v.get("waiting") or {}
        rows.append(
            f"| {p['mode']} | {p['think_budget']} | {p['n']} | {p['calls_per_s']} | {p['output_tokens_per_s']} |"
            f" {p['prompt_tokens_per_call']} | {p['completion_tokens_per_call']} | {p['prefix_cache_hit']} |"
            f" {lat.get('p50')} | {lat.get('p99')} | {kv.get('mean')} | {wait.get('mean')} |"
            f" {p['no_tool_where_recorded']} |"
        )
    return "\n".join(rows)


async def main_async(a: argparse.Namespace) -> dict:
    from autonmi.demo.fleet import load_tokenizer
    from autonmi.demo.telemetry.vllm import VllmSampler

    bench, convs, tools = conversations(a.run, a.conversations)
    url = a.endpoint or Path(a.endpoints_file).read_text().split()[0]
    key = Path(a.api_key_file).read_text().strip() if a.api_key_file else ""
    model = ModelConfig(name=a.model_name, thinking_off=a.thinking_off, thinking_on=a.thinking_on)
    tokenizer = load_tokenizer(a.tokenizer) if a.tokenizer else None
    send = openai_sender(url, key, model, tools, a.max_tokens, tokenizer)
    sampler = VllmSampler([url], key, interval=1.0)
    sampler.start()
    copies = a.copies
    kv = None
    if copies == 0:  # enough copies that the evicted walk's contexts make twice the KV cache
        from autonmi.demo.telemetry.vllm import fetch, kv_capacity, parse

        kv = kv_capacity(parse(fetch(url, key))[1])
        tokens = sum(context_tokens(c) for c in convs)
        copies = max(1, -(-2 * (kv or 0) // max(int(tokens), 1)))
    evicted = pool(convs, copies) if copies > 1 else convs
    print(f"[rate] evicted walk: {copies} copies, {len(evicted)} conversations (KV cache {kv} tokens)", flush=True)
    points = []
    calls = [len(c) for c in convs]
    print(
        f"[rate] {len(convs)} conversations, {sum(calls)} calls ({statistics.fmean(calls):.1f} each), {url}", flush=True
    )
    try:
        for mode in a.modes:
            for budget in a.think_budgets:
                for n in a.ns:
                    walk = evicted if mode == "evicted" else convs
                    if mode == "cached" and n > len(convs):  # a conversation per agent: copies, as the evicted walk's
                        walk = pool(convs, -(-n // len(convs)))
                    records = await run_point(walk, n, mode, budget, send, a.min_calls, a.min_s, a.max_s, a.seed)
                    p = summarize(records, n, mode, budget, sampler.raw(), depth_all=depth_mean(walk))
                    points.append(p)
                    print(f"[rate] {json.dumps({k: v for k, v in p.items() if k != 'vllm'})}", flush=True)
                    if a.raw_dir:
                        Path(a.raw_dir).mkdir(parents=True, exist_ok=True)
                        with open(Path(a.raw_dir) / f"rate-{mode}-{budget}-{n}.jsonl", "w") as f:
                            f.writelines(json.dumps(r) + "\n" for r in records)
                    await asyncio.sleep(a.pause_s)
    finally:
        sampler.stop()
    kv = next((v for p in points for v in (p.get("vllm") or {}).values() if v.get("kv_capacity_tokens")), {})
    capacity = kv.get("kv_capacity_tokens")
    return {
        "label": a.label,
        "model": a.model_name,
        "endpoint": url,
        "run": str(a.run),
        "benchmark": bench.asdict(),
        "conversations": len(convs),
        "evicted_copies": copies,
        "calls_per_conversation": round(statistics.fmean(calls), 2),
        "kv_capacity_tokens": capacity,
        "points": points,
        "table": table(points),
    }


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ints = lambda s: [int(x) for x in s.split(",") if x]  # noqa: E731
    m = ModelConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="a campaign's run directory, with kept conversations in raw/")
    p.add_argument("--endpoint", default=None, help="the server's base URL (without /v1)")
    p.add_argument("--endpoints-file", default=None, help="or the model job's endpoints file (its first line)")
    p.add_argument("--api-key-file", default=None)
    p.add_argument("--model-name", default=m.name)
    p.add_argument("--ns", type=ints, default=[64, 128], help="requests in flight, comma-separated")
    p.add_argument("--modes", type=lambda s: s.split(","), default=["cached", "evicted"])
    p.add_argument("--think-budgets", type=ints, default=[0], help="thinking budgets of the decision calls")
    p.add_argument("--max-tokens", type=int, default=m.max_tokens)
    p.add_argument("--min-calls", type=int, default=600)
    p.add_argument("--min-s", type=float, default=60.0)
    p.add_argument("--max-s", type=float, default=300.0)
    p.add_argument("--pause-s", type=float, default=5.0, help="seconds between points")
    p.add_argument("--conversations", type=int, default=0, help="use at most this many (0: all kept)")
    p.add_argument(
        "--copies", type=int, default=0,
        help="copies of the conversations in the evicted walk (0: enough for twice the server's KV cache)",
    )  # fmt: skip
    p.add_argument("--tokenizer", default=None, help="the model's tokenizer, to count thinking tokens exactly")
    p.add_argument("--thinking-off", type=json.loads, default=m.thinking_off)
    p.add_argument("--thinking-on", type=json.loads, default=m.thinking_on)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label", default="")
    p.add_argument("--raw-dir", default=None, help="write every call's record here")
    p.add_argument("--out", default=None, help="write the results here, as JSON")
    a = p.parse_args(argv)
    if not (a.endpoint or a.endpoints_file):
        p.error("give --endpoint or --endpoints-file")
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    result = asyncio.run(main_async(a))
    print(result["table"], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

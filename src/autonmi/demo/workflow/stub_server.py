"""The stub model behind vLLM's HTTP API: fake model servers for local runs of the live dashboard.

Each server answers what the campaign asks of vLLM's OpenAI-compatible server: `/health`,
`/version`, `/v1/chat/completions` (with tool calls, the thinking budget and the prompt's cached
tokens) and `/metrics`, with the counters of vLLM 0.19 that `autonmi.demo.telemetry.vllm` reads, under
the same names: requests running and waiting, KV-cache use, prompt and generated tokens, prefix-cache
queries and hits, requests done. The replies are `WorkflowStub`'s, so the agents run the workflow and
the campaign verifies. The stub follows the workflow the campaign's own options set (`--seed`,
`--lookup-calls`, `--plan-calls`, `--max-sims`, the physics and the thinking budget): give the servers
those options as `--campaign-args`, or they answer for autonmi-launch's defaults and a campaign with
other ones does not verify.

A server runs at most `--max-num-seqs` requests at once, as vLLM does, and queues the rest; each
takes `--latency` seconds, plus the stub's thinking with a budget. It writes `endpoints` and
`api-key` as the model job does, so a campaign reads them the same way:

    python -m autonmi.demo.workflow.stub_server --servers 2 --fleet FLEET --latency 0.5 --campaign-args "--plan-calls 1" &
    autonmi-launch --model openai --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key --plan-calls 1 ...

It stops when `FLEET/stop` appears (`--stop-file`), or on Ctrl-C.
"""

from __future__ import annotations

import argparse
import asyncio
import secrets
import shlex
import socket
import time
from collections import Counter
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai.chat_models.base import _convert_dict_to_message, _convert_message_to_dict

from autonmi.demo.config import Benchmark
from autonmi.demo.workflow.stub import WorkflowStub

VERSION = "0.19.1+stub"
BLOCK = 16  # tokens per KV-cache block, as vLLM's default


class StubServer:
    """One fake vLLM server: the stub, a limit on requests running, and vLLM's counters."""

    def __init__(
        self, name: str, key: str | None, latency_s: float, max_num_seqs: int, kv_tokens: int, bench: Benchmark
    ) -> None:
        self.name, self.key = name, key
        self.stub = WorkflowStub(bench=bench, latency_s=latency_s, kv_tokens=kv_tokens)
        self.kv_tokens = kv_tokens
        self.slots = asyncio.Semaphore(max_num_seqs)
        self.running = self.waiting = 0
        self.running_tokens = 0
        self.counters: Counter[str] = Counter()

    def app(self):
        from starlette.applications import Starlette
        from starlette.responses import JSONResponse, PlainTextResponse
        from starlette.routing import Route

        async def health(request):
            return PlainTextResponse("")

        async def version(request):
            return JSONResponse({"version": VERSION})

        async def metrics(request):
            return PlainTextResponse(self.metrics_text(), media_type="text/plain; version=0.0.4")

        async def chat(request):
            if self.key and request.headers.get("authorization") != f"Bearer {self.key}":
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            return JSONResponse(await self.complete(await request.json()))

        return Starlette(
            routes=[
                Route("/health", health),
                Route("/version", version),
                Route("/metrics", metrics),
                Route("/v1/chat/completions", chat, methods=["POST"]),
            ]
        )

    async def complete(self, body: dict) -> dict:
        messages, names = [], {}
        for d in body["messages"]:
            m = _convert_dict_to_message(d)
            for call in d.get("tool_calls") or []:
                names[call["id"]] = call["function"]["name"]
            if isinstance(m, ToolMessage) and not m.name:
                m.name = names.get(m.tool_call_id)  # the stub reads the conversation by tool name
            messages.append(m)
        budget = int(body.get("thinking_token_budget") or 0)
        self.waiting += 1
        async with self.slots:
            self.waiting -= 1
            self.running += 1
            context = sum(len(str(m.content)) for m in messages) // 4
            self.running_tokens += context
            try:
                result = await self.stub._agenerate(messages, think_budget=budget)
            finally:
                self.running -= 1
                self.running_tokens -= context
        reply: AIMessage = result.generations[0].message
        usage = reply.usage_metadata or {}
        prompt, out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        cached = (usage.get("input_token_details") or {}).get("cache_read", 0)
        think = (usage.get("output_token_details") or {}).get("reasoning", 0)
        message = _convert_message_to_dict(reply)
        message.pop("name", None)
        if think:
            message["reasoning"] = " ".join(["think"] * think)
        reason = "tool_calls" if reply.tool_calls else "stop"
        c = self.counters
        c["prompt_tokens_total"] += prompt
        c["generation_tokens_total"] += out
        c["prefix_cache_queries_total"] += prompt
        c["prefix_cache_hits_total"] += cached
        c["request_prefill_kv_computed_tokens_sum"] += prompt - cached
        c["request_prefill_kv_computed_tokens_count"] += 1
        c["request_success_total|stop"] += 1  # vLLM's engine counts a reply with tool calls as stopped
        return {
            "id": f"chatcmpl-{secrets.token_hex(8)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.name,
            "choices": [{"index": 0, "message": message, "finish_reason": reason}],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": out,
                "total_tokens": prompt + out,
                "prompt_tokens_details": {"cached_tokens": cached} if self.kv_tokens else None,
            },
        }

    def metrics_text(self) -> str:
        """vLLM's metrics, in Prometheus's text format, under vLLM's names."""
        labels = f'engine="0",model_name="{self.name}"'
        gauges = {
            "num_requests_running": self.running,
            "num_requests_waiting": self.waiting,
            "kv_cache_usage_perc": min(1.0, self.running_tokens / self.kv_tokens) if self.kv_tokens else 0.0,
        }
        lines = []
        for name, value in gauges.items():
            lines += [f"# TYPE vllm:{name} gauge", f"vllm:{name}{{{labels}}} {float(value)}"]
        for name in (
            "prompt_tokens_total",
            "generation_tokens_total",
            "prefix_cache_queries_total",
            "prefix_cache_hits_total",
            "num_preemptions_total",
        ):
            lines += [f"# TYPE vllm:{name} counter", f"vllm:{name}{{{labels}}} {float(self.counters[name])}"]
        lines.append("# TYPE vllm:request_success_total counter")
        for reason in ("stop", "length", "abort"):
            n = self.counters[f"request_success_total|{reason}"]
            lines.append(f'vllm:request_success_total{{{labels},finished_reason="{reason}"}} {float(n)}')
        lines.append("# TYPE vllm:request_prefill_kv_computed_tokens histogram")
        for suffix in ("sum", "count"):
            n = self.counters[f"request_prefill_kv_computed_tokens_{suffix}"]
            lines.append(f"vllm:request_prefill_kv_computed_tokens_{suffix}{{{labels}}} {float(n)}")
        blocks = self.kv_tokens // BLOCK
        lines += [
            "# TYPE vllm:cache_config_info gauge",
            f'vllm:cache_config_info{{block_size="{BLOCK}",num_gpu_blocks="{blocks}",engine="0"}} 1.0',
        ]
        return "\n".join(lines) + "\n"


def campaign_bench(campaign_args: str) -> Benchmark:
    """The benchmark of a campaign started with these autonmi-launch options, read as autonmi-launch reads
    them: the workflow the stub follows."""
    from autonmi.demo.launch.cli import parse

    return parse(shlex.split(campaign_args)).bench


def free_port(host: str) -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


async def serve(args: argparse.Namespace) -> None:
    import uvicorn

    fleet = Path(args.fleet)
    fleet.mkdir(parents=True, exist_ok=True)
    key_file = fleet / "api-key"
    if not key_file.exists():
        key_file.touch(mode=0o600)
        key_file.write_text(secrets.token_hex(24) + "\n")
    key = key_file.read_text().strip()
    stop = Path(args.stop_file) if args.stop_file else fleet / "stop"
    stop.unlink(missing_ok=True)
    advertise = args.advertise or (socket.gethostname() if args.host == "0.0.0.0" else args.host)
    bench = campaign_bench(args.campaign_args)
    servers, urls = [], []
    for _ in range(args.servers):
        port = free_port(args.host)
        app = StubServer(args.model_name, key, args.latency, args.max_num_seqs, args.kv_tokens, bench).app()
        config = uvicorn.Config(app, host=args.host, port=port, log_level="warning", access_log=False)
        servers.append(uvicorn.Server(config))
        urls.append(f"http://{advertise}:{port}")
    tasks = [asyncio.create_task(s.serve()) for s in servers]
    while not all(s.started for s in servers):
        await asyncio.sleep(0.05)
    tmp = fleet / "endpoints.tmp"
    tmp.write_text("".join(u + "\n" for u in urls))
    tmp.replace(fleet / "endpoints")
    print(f"stub servers: {' '.join(urls)}", flush=True)
    while not stop.exists():
        await asyncio.sleep(1)
    for s in servers:
        s.should_exit = True
    await asyncio.gather(*tasks)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fleet", required=True, help="directory for `endpoints` and `api-key`, as the model job's")
    p.add_argument("--servers", type=int, default=1)
    p.add_argument("--host", default="127.0.0.1", help="the interface the servers listen on")
    p.add_argument("--advertise", default=None, help="the host name written to `endpoints` (default: --host)")
    p.add_argument("--latency", type=float, default=0.5, help="seconds per call")
    p.add_argument("--max-num-seqs", type=int, default=64, help="requests a server runs at once; more wait")
    p.add_argument("--kv-tokens", type=int, default=235_000, help="each server's prefix cache, in tokens")
    p.add_argument("--model-name", default="Qwen3-8B")
    p.add_argument(
        "--campaign-args", default="", metavar="OPTIONS",
        help="the campaign's autonmi-launch options, quoted, for the workflow the stub follows (default: its defaults)",
    )  # fmt: skip
    p.add_argument("--stop-file", default=None, help="stop when it appears (default: FLEET/stop)")
    asyncio.run(serve(p.parse_args(argv)))


if __name__ == "__main__":
    main()

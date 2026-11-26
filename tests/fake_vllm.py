"""A stand-in for `vllm serve` in tests: an application's stub model behind OpenAI's chat API.

It answers what the framework and its sampler ask a vLLM server: `GET /health`,
`POST /v1/chat/completions` (with the bearer key, when it has one) and `GET /metrics`, whose
`vllm:*` counters count what it served, as vLLM's do. The stub is a Flowgentic transport that
answers from the messages alone, such as `autonmi.conformance.toy.ToolStub`; its replies go back as
OpenAI chat completions.

    with FakeVllm(stub, key="secret") as server:
        server.url    # http://127.0.0.1:<port>

With `refuse=N` it answers its first N chat requests 503, as a server that is not ready yet does:
the fleet waits it out (`autonmi.models.ServerRecovery`) and sends them again.
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self

COUNTERS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "request_success_total",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
    "num_preemptions_total",
)
GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024  # a campaign's start opens many connections at once (the default is 5)


class FakeVllm:
    def __init__(self, stub, key: str | None = None, model: str = "fake-model", refuse: int = 0) -> None:
        self.stub = stub
        self.key = key
        self.model = model
        self.refuse = refuse  # chat requests still to refuse
        self.refused = 0
        self.counts = dict.fromkeys(COUNTERS, 0)
        self.requests: list[dict] = []  # the request bodies, in order
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._loop.run_forever, name="fake-vllm-loop", daemon=True)
        self.server = _Server(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> Self:
        self._loop_thread.start()
        threading.Thread(target=self.server.serve_forever, name="fake-vllm-http", daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._loop.call_soon_threadsafe(self._loop.stop)

    # --- what the server answers ----------------------------------------------------------------

    def complete(self, body: dict) -> dict:
        coro = self.stub.complete(body["messages"], body.get("tools"))
        reply = asyncio.run_coroutine_threadsafe(coro, self._loop).result(60)
        usage = reply.usage
        with self._lock:
            self.requests.append(body)
            self.counts["prompt_tokens_total"] += usage.prompt_tokens
            self.counts["generation_tokens_total"] += usage.completion_tokens
            self.counts["request_success_total"] += 1
            self.counts["prefix_cache_queries_total"] += usage.prompt_tokens
        calls = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}
            for c in reply.tool_calls
        ]
        message = {"role": "assistant", "content": reply.content or None, "tool_calls": calls or None}
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "model": body.get("model", self.model),
            "choices": [{"index": 0, "message": message, "finish_reason": reply.finish_reason}],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.prompt_tokens + usage.completion_tokens,
            },
        }

    def metrics(self) -> str:
        label = f'{{model_name="{self.model}"}}'
        with self._lock:
            lines = [f"vllm:{name}{label} {float(v)}" for name, v in self.counts.items()]
        lines += [f"vllm:{name}{label} 0.0" for name in GAUGES]
        return "\n".join(lines) + "\n"

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # quiet
                return None

            def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send(200, b"")
                elif self.path == "/metrics":
                    self._send(200, fake.metrics().encode(), "text/plain")
                else:
                    self._send(404, b"{}")

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._send(404, b"{}")
                    return
                if fake.key and self.headers.get("Authorization") != f"Bearer {fake.key}":
                    self._send(401, b'{"error": {"message": "bad key", "code": 401}}')
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with fake._lock:
                    refuse = fake.refuse > 0
                    if refuse:
                        fake.refuse -= 1
                        fake.refused += 1
                if refuse:
                    self._send(503, b'{"error": {"message": "not ready", "code": 503}}')
                    return
                try:
                    out = fake.complete(body)
                except Exception as exc:  # noqa: BLE001 - the stub's failure is the server's 500
                    self._send(500, json.dumps({"error": {"message": str(exc), "code": 500}}).encode())
                    return
                self._send(200, json.dumps(out).encode())

        return Handler

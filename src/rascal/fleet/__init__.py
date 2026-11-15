"""The model fleet's client.

One chat model per replica: LangChain's `ChatOpenAI` on a vLLM server, or the workflow's stub. Each
agent goes to one replica, chosen by a stable hash of its thread id, so its growing prompt stays in
that replica's prefix cache.

Admission. Each replica admits requests while the tokens of live context in flight stay under a
cap, and the requests in flight under a second cap; the other agents wait in its queue, first come
first served (`AdmissionGate`). Spike part 2 (G2) found that one GPU's rate for agent conversations
is set by how much context its KV cache holds, not by the number of requests: past the cap, the
prefix cache evicts contexts about to be reused and calls recompute their whole history. The caps
hold per replica across all agent processes: each process gets an equal share (`share`), since
every process routes its agents over the replicas by the same hash.

A request's live context is estimated before it is sent: the agent's last known size (the server's
prompt and completion tokens for its previous call) plus the characters added since, at the
tokens-per-character the server's counts give; plus a reserve for the reply.

Per call it records the wait for admission, the time at the server, the tokens, how many prompt
tokens the server found in its prefix cache (vLLM with `--enable-prompt-tokens-details`), the gap
since the agent's previous call, and whether a simulation ran in between. From these the launcher
works out how often an agent's context was evicted while it waited, and what that cost.
"""

from __future__ import annotations

import asyncio
import json
import time
import zlib
from array import array
from collections import Counter, deque
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from rascal.config import ModelConfig
from rascal.telemetry import HOST, MODEL, MODEL_QUEUE, AgentStates


def stable_hash(key: str) -> int:
    """The same in every process, unlike `hash()`."""
    return zlib.crc32(key.encode())


def route(thread_id: str, replicas: int) -> int:
    return stable_hash(thread_id) % replicas


def share_of(cap: int, share: float) -> int:
    """A process's share of a replica's cap: at least 1."""
    return max(1, int(cap * share))


class AdmissionGate:
    """Admits requests to one replica while the tokens of live context and the requests in flight
    stay under their caps. First come, first served: a request waits behind earlier ones, so a long
    context is not overtaken forever. A request larger than the token cap is admitted alone.
    """

    def __init__(self, tokens: int, requests: int) -> None:
        if tokens < 1 or requests < 1:
            raise ValueError("the admission caps must be at least 1")
        self.cap_tokens = tokens
        self.cap_requests = requests
        self.tokens = 0
        self.requests = 0
        self.tokens_max = 0
        self.requests_max = 0
        self.admitted = 0
        self.queued = 0  # requests that had to wait
        self.blocked_s = 0.0  # time with a request waiting
        self._blocked_since: float | None = None
        self._waiters: deque[tuple[int, asyncio.Future]] = deque()

    def _fits(self, n: int) -> bool:
        if self.requests == 0:
            return True
        return self.requests < self.cap_requests and self.tokens + n <= self.cap_tokens

    def _take(self, n: int) -> None:
        self.tokens += n
        self.requests += 1
        self.admitted += 1
        self.tokens_max = max(self.tokens_max, self.tokens)
        self.requests_max = max(self.requests_max, self.requests)

    async def acquire(self, n: int) -> None:
        if not self._waiters and self._fits(n):
            self._take(n)
            return
        fut = asyncio.get_running_loop().create_future()
        if not self._waiters:
            self._blocked_since = time.perf_counter()
        entry = (n, fut)
        self._waiters.append(entry)
        self.queued += 1
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self.release(n)  # admitted, then cancelled before it ran
            else:
                try:
                    self._waiters.remove(entry)
                except ValueError:
                    pass
                self._wake()
            raise

    def release(self, n: int) -> None:
        self.tokens -= n
        self.requests -= 1
        self._wake()

    def _wake(self) -> None:
        while self._waiters and self._fits(self._waiters[0][0]):
            n, fut = self._waiters.popleft()
            if fut.done():
                continue
            self._take(n)
            fut.set_result(None)
        if not self._waiters and self._blocked_since is not None:
            self.blocked_s += time.perf_counter() - self._blocked_since
            self._blocked_since = None

    @property
    def waiting(self) -> int:
        return len(self._waiters)

    def metrics(self, wall_s: float | None = None) -> dict:
        blocked = self.blocked_s
        if self._blocked_since is not None:
            blocked += time.perf_counter() - self._blocked_since
        return {
            "cap_tokens": self.cap_tokens,
            "cap_requests": self.cap_requests,
            "admitted": self.admitted,
            "queued": self.queued,
            "tokens_in_flight_max": self.tokens_max,
            "requests_in_flight_max": self.requests_max,
            "blocked_s": round(blocked, 1),
            "blocked_share": round(blocked / wall_s, 4) if wall_s else None,
        }


def message_chars(messages: list[BaseMessage]) -> int:
    """Characters of a conversation: contents and tool calls."""
    n = 0
    for m in messages:
        c = m.content
        n += len(c) if isinstance(c, str) else len(str(c))
        for call in getattr(m, "tool_calls", None) or ():
            n += len(call.get("name", "")) + len(json.dumps(call.get("args", {})))
    return n


class TokenEstimator:
    """Tokens of a conversation before it is sent, from its characters.

    An agent's previous call gives its size exactly (the server's prompt and completion tokens);
    what was added since is counted at the tokens-per-character of earlier additions. A first call
    is counted at the ratio of earlier first calls, which folds in the tool schemas the model was
    bound with. Both ratios are running averages of the server's counts.
    """

    def __init__(self, first_ratio: float = 0.45, delta_ratio: float = 0.3, alpha: float = 0.05) -> None:
        self.first_ratio = first_ratio
        self.delta_ratio = delta_ratio
        self.alpha = alpha
        self.known: dict[str, tuple[int, int]] = {}  # thread -> (characters, tokens) after its last call

    def estimate(self, thread_id: str, chars: int) -> int:
        k = self.known.get(thread_id)
        if k is None:
            return int(chars * self.first_ratio)
        return k[1] + int(max(chars - k[0], 0) * self.delta_ratio)

    def update(self, thread_id: str, chars: int, reply_chars: int, prompt: int, completion: int) -> None:
        if prompt <= 0:
            return
        k = self.known.get(thread_id)
        a = self.alpha
        if k is None:
            if chars > 0:
                self.first_ratio += a * (prompt / chars - self.first_ratio)
        elif chars - k[0] > 50:
            self.delta_ratio += a * (max(prompt - k[1], 0) / (chars - k[0]) - self.delta_ratio)
        self.known[thread_id] = (chars + reply_chars, prompt + completion)


# Per call: when it ended, its replica, admission wait and service (s), tokens (prompt, of them in
# the prefix cache, completion), the gap since the agent's previous call ended (s, -1 for a first
# call), whether a simulation ran just before it, the admission estimate (tokens), and the agent's
# previous prompt (tokens, -1 for a first call).
CALL_FIELDS = (
    "t_end", "replica", "wait", "service", "prompt", "cached", "completion", "gap", "after_sim", "estimate", "prev_prompt",
)  # fmt: skip
_TYPES = {"replica": "h", "prompt": "l", "cached": "l", "completion": "l", "after_sim": "b", "estimate": "l", "prev_prompt": "l"}  # fmt: skip


class Fleet:
    def __init__(
        self,
        models: list,
        cap: int,
        states: AgentStates | None = None,
        name: str = "",
        cap_tokens: int | None = None,
        reply_reserve: int = 64,
    ) -> None:
        if not models:
            raise ValueError("a fleet needs at least one replica")
        if cap < 1:
            raise ValueError("the admission cap must be at least 1")
        self.models = list(models)
        self.bound = list(models)
        self.cap = cap
        self.cap_tokens = cap_tokens
        self.reply_reserve = reply_reserve
        self.name = name
        self.states = states
        # without a token cap only requests count: each request weighs nothing
        self.gates = [AdmissionGate(cap_tokens or 1, cap) for _ in models]
        self.tokens = TokenEstimator()
        self.calls = [0] * len(models)
        self.waits = array("d")
        self.services = array("d")
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.cache_reported = 0  # calls whose usage carried a prefix-cache count
        self.in_flight = 0
        self.in_flight_max = 0
        self.replies_tool = 0
        self.replies_final = 0
        self.deviations: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()
        self.per_agent: dict[str, list] = {}  # thread id -> [calls, admission wait s, service s]
        self.last_end: dict[str, float] = {}
        self.prev_prompt: dict[str, int] = {}
        self.rec = {f: array(_TYPES.get(f, "d")) for f in CALL_FIELDS}

    @property
    def replicas(self) -> int:
        return len(self.models)

    def bind_tools(self, tools: list) -> None:
        self.bound = [m.bind_tools(tools) for m in self.models]

    def gate_snapshot(self) -> list[int]:
        """Per replica: tokens of live context in flight, then requests in flight, then requests waiting."""
        return [g.tokens for g in self.gates] + [g.requests for g in self.gates] + [g.waiting for g in self.gates]

    async def ainvoke(self, thread_id: str, messages: list[BaseMessage]) -> AIMessage:
        i = route(thread_id, len(self.models))
        gate = self.gates[i]
        chars = message_chars(messages)
        estimate = self.tokens.estimate(thread_id, chars) + self.reply_reserve
        weight = estimate if self.cap_tokens else 0
        after_sim = bool(messages) and isinstance(messages[-1], ToolMessage) and messages[-1].name == "simulate"
        states = self.states
        if states is not None:
            states.enter(thread_id, MODEL_QUEUE)
        asked_at = time.time()
        asked = time.perf_counter()
        try:
            await gate.acquire(weight)
            try:
                got = time.perf_counter()
                if states is not None:
                    states.enter(thread_id, MODEL)
                self.in_flight += 1
                self.in_flight_max = max(self.in_flight_max, self.in_flight)
                try:
                    reply = await self.bound[i].ainvoke(messages)
                except Exception as exc:
                    self.errors[type(exc).__name__] += 1
                    raise
                finally:
                    self.in_flight -= 1
                done = time.perf_counter()
            finally:
                gate.release(weight)
        finally:
            if states is not None:
                states.enter(thread_id, HOST)
        t_end = time.time()
        self.calls[i] += 1
        rec = self.per_agent.get(thread_id)
        if rec is None:
            rec = self.per_agent[thread_id] = [0, 0.0, 0.0]
        rec[0] += 1
        rec[1] += got - asked
        rec[2] += done - got
        self.waits.append(got - asked)
        self.services.append(done - got)
        usage = getattr(reply, "usage_metadata", None) or {}
        prompt = usage.get("input_tokens", 0) or 0
        completion = usage.get("output_tokens", 0) or 0
        cached = (usage.get("input_token_details") or {}).get("cache_read")
        if cached is not None:
            self.cache_reported += 1
        cached = int(cached or 0)
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.cached_tokens += cached
        self.tokens.update(thread_id, chars, message_chars([reply]), prompt, completion)
        last = self.last_end.get(thread_id)
        r = self.rec
        r["t_end"].append(t_end)
        r["replica"].append(i)
        r["wait"].append(got - asked)
        r["service"].append(done - got)
        r["prompt"].append(prompt)
        r["cached"].append(cached)
        r["completion"].append(completion)
        r["gap"].append(asked_at - last if last is not None else -1.0)
        r["after_sim"].append(after_sim)
        r["estimate"].append(estimate)
        r["prev_prompt"].append(self.prev_prompt.get(thread_id, -1))
        self.prev_prompt[thread_id] = prompt
        self.last_end[thread_id] = t_end
        self._check(reply)
        return reply

    def _check(self, reply: AIMessage) -> None:
        """Count replies by kind, and the deviations from a parsed tool call."""
        if reply.tool_calls:
            self.replies_tool += 1
        else:
            self.replies_final += 1
        if getattr(reply, "invalid_tool_calls", None):
            self.deviations["invalid_tool_call"] += 1
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        if "<tool_call>" in content:
            self.deviations["unparsed_tool_call_text"] += 1
        if len(reply.tool_calls) > 1:
            self.deviations["several_tool_calls"] += 1

    def metrics(self, wall_s: float | None = None) -> dict:
        from rascal.telemetry import percentiles

        r = self.rec
        errors = [e / (p + c) - 1 for e, p, c in zip(r["estimate"], r["prompt"], r["completion"]) if p + c > 0]
        return {
            "replicas": self.replicas,
            "cap_per_replica": self.cap,
            "cap_tokens_per_replica": self.cap_tokens,
            "reply_reserve_tokens": self.reply_reserve,
            "calls": sum(self.calls),
            "calls_per_replica": list(self.calls),
            "admission_wait_s": percentiles(self.waits),
            "service_s": percentiles(self.services),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens if self.cache_reported else None,
            "calls_with_cache_count": self.cache_reported,
            "in_flight_max": self.in_flight_max,
            "gates": [g.metrics(wall_s) for g in self.gates],
            # the admission estimate against the server's prompt and completion tokens
            "estimate_error": percentiles(errors, ps=(10, 50, 90)),
            "tokens_per_char": {
                "first_call": round(self.tokens.first_ratio, 4),
                "added": round(self.tokens.delta_ratio, 4),
            },
            "replies_tool_call": self.replies_tool,
            "replies_final": self.replies_final,
            "deviations": dict(self.deviations),
            "errors": dict(self.errors),
        }

    def raw(self) -> dict:
        out = {f: list(a) for f, a in self.rec.items()}
        out["waits"], out["services"] = out["wait"], out["service"]  # M1's names
        return out


def openai_models(cfg: ModelConfig) -> list:
    """A `ChatOpenAI` per vLLM server, with G0's settings: temperature 0, thinking off."""
    from langchain_openai import ChatOpenAI

    return [
        ChatOpenAI(
            model=cfg.name,
            base_url=url.rstrip("/") + "/v1",
            api_key=cfg.api_key or "EMPTY",
            temperature=0,
            max_tokens=cfg.max_tokens,
            timeout=cfg.timeout_s,
            max_retries=2,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        for url in cfg.endpoints
    ]


def make_fleet(cfg: ModelConfig, states: AgentStates | None, bench: Any = None, share: float = 1.0) -> Fleet:
    """The fleet of one agent process, which gets `share` of each replica's caps."""
    if cfg.kind == "openai":
        models = openai_models(cfg)
    elif cfg.kind == "stub":
        from rascal.workflow.stub import WorkflowStub

        stub = {"latency_s": cfg.stub_latency_s, "kv_tokens": cfg.stub_kv_tokens, "tool_retries": cfg.stub_tool_retries}
        models = [WorkflowStub(bench=bench, **stub) for _ in range(cfg.stub_replicas)]
    else:
        raise ValueError(f"unknown model kind {cfg.kind!r}")
    cap_tokens = share_of(cfg.cap_tokens_per_replica, share) if cfg.cap_tokens_per_replica else None
    return Fleet(
        models,
        share_of(cfg.cap_per_replica, share),
        states,
        name=cfg.name,
        cap_tokens=cap_tokens,
        reply_reserve=cfg.reply_reserve_tokens,
    )

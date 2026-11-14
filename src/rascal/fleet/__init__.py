"""The model fleet's client.

One chat model per replica: LangChain's `ChatOpenAI` on a vLLM server, or the workflow's stub. Each
agent goes to one replica, chosen by a stable hash of its thread id, so its growing prompt stays in
that replica's prefix cache. Each replica admits at most `cap` requests at once; the other agents
wait in its queue. The cap is passed in (spike part 2's G2 sets it).

Per call it records the wait for admission, the time at the server, the tokens, and whether a
reply that should be a tool call parsed as one.
"""

from __future__ import annotations

import asyncio
import time
import zlib
from array import array
from collections import Counter
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from rascal.config import ModelConfig
from rascal.telemetry import HOST, MODEL, MODEL_QUEUE, AgentStates


def stable_hash(key: str) -> int:
    """The same in every process, unlike `hash()`."""
    return zlib.crc32(key.encode())


def route(thread_id: str, replicas: int) -> int:
    return stable_hash(thread_id) % replicas


class Fleet:
    def __init__(self, models: list, cap: int, states: AgentStates | None = None, name: str = "") -> None:
        if not models:
            raise ValueError("a fleet needs at least one replica")
        if cap < 1:
            raise ValueError("the admission cap must be at least 1")
        self.models = list(models)
        self.bound = list(models)
        self.cap = cap
        self.name = name
        self.states = states
        self._slots = [asyncio.Semaphore(cap) for _ in models]
        self.calls = [0] * len(models)
        self.waits = array("d")
        self.services = array("d")
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.in_flight = 0
        self.in_flight_max = 0
        self.replies_tool = 0
        self.replies_final = 0
        self.deviations: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()
        self.per_agent: dict[str, list] = {}  # thread id -> [calls, admission wait s, service s]

    @property
    def replicas(self) -> int:
        return len(self.models)

    def bind_tools(self, tools: list) -> None:
        self.bound = [m.bind_tools(tools) for m in self.models]

    async def ainvoke(self, thread_id: str, messages: list[BaseMessage]) -> AIMessage:
        i = route(thread_id, len(self.models))
        states = self.states
        if states is not None:
            states.enter(thread_id, MODEL_QUEUE)
        asked = time.perf_counter()
        try:
            async with self._slots[i]:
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
            if states is not None:
                states.enter(thread_id, HOST)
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
        self.prompt_tokens += usage.get("input_tokens", 0)
        self.completion_tokens += usage.get("output_tokens", 0)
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

    def metrics(self) -> dict:
        from rascal.telemetry import percentiles

        return {
            "replicas": self.replicas,
            "cap_per_replica": self.cap,
            "calls": sum(self.calls),
            "calls_per_replica": list(self.calls),
            "admission_wait_s": percentiles(self.waits),
            "service_s": percentiles(self.services),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "in_flight_max": self.in_flight_max,
            "replies_tool_call": self.replies_tool,
            "replies_final": self.replies_final,
            "deviations": dict(self.deviations),
            "errors": dict(self.errors),
        }

    def raw(self) -> dict:
        return {"waits": list(self.waits), "services": list(self.services)}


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


def make_fleet(cfg: ModelConfig, states: AgentStates | None, bench: Any = None) -> Fleet:
    if cfg.kind == "openai":
        models = openai_models(cfg)
    elif cfg.kind == "stub":
        from rascal.workflow.stub import WorkflowStub

        models = [WorkflowStub(bench=bench, latency_s=cfg.stub_latency_s) for _ in range(cfg.stub_replicas)]
    else:
        raise ValueError(f"unknown model kind {cfg.kind!r}")
    return Fleet(models, cfg.cap_per_replica, states, name=cfg.name)

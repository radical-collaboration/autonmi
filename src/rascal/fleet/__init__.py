"""The model fleet's client: Flowgentic's fleet, with the characterization's records.

Flowgentic's `Fleet` routes each agent to one replica by a stable hash of its thread id, and
admits requests per replica while the tokens of live context in flight stay under a cap and the
requests in flight under a second cap (spike part 2, G2). Each agent process gets an equal share of
each replica's caps (`share`). Flowgentic counts agents queued for admission and in flight at a
server in its agent states.

This module keeps what the characterization needs from each call (Flowgentic hands it a
`CallRecord`): the wait for admission, the time at the server, the tokens, how many prompt tokens
the server found in its prefix cache, the gap since the agent's previous call, and whether a
simulation ran in between; and the deviations from a parsed tool call.
"""

from __future__ import annotations

from array import array
from collections import Counter
from typing import Any

from flowgentic.fleet import CallRecord, RequestAdmission, TokenAdmission
from flowgentic.fleet import Fleet as FlowgenticFleet
from langchain_core.messages import AIMessage, BaseMessage

from rascal.config import ModelConfig
from rascal.telemetry import AgentStates


def share_of(cap: int, share: float) -> int:
    """A process's share of a replica's cap: at least 1."""
    return max(1, int(cap * share))


# Per call: when it ended, its replica, admission wait and service (s), tokens (prompt, of them in
# the prefix cache, completion), the gap since the agent's previous call ended (s, -1 for a first
# call), whether a simulation ran just before it, the admission estimate (tokens), and the agent's
# previous prompt (tokens, -1 for a first call).
CALL_FIELDS = (
    "t_end", "replica", "wait", "service", "prompt", "cached", "completion", "gap", "after_sim", "estimate", "prev_prompt",
)  # fmt: skip
_TYPES = {"replica": "h", "prompt": "l", "cached": "l", "completion": "l", "after_sim": "b", "estimate": "l", "prev_prompt": "l"}  # fmt: skip


class Fleet:
    """`cap` and `cap_tokens` are this process's caps per replica (already its share)."""

    def __init__(
        self,
        models: list,
        cap: int,
        states: AgentStates | None = None,
        name: str = "",
        cap_tokens: int | None = None,
        reply_reserve: int = 64,
    ) -> None:
        if cap < 1:
            raise ValueError("the admission cap must be at least 1")
        admission = TokenAdmission(cap_tokens, cap) if cap_tokens else RequestAdmission(cap)
        self.fleet = FlowgenticFleet(models, admission=admission, reply_reserve=reply_reserve)
        self.fleet.add_listener(self._record)
        self.bound = self.fleet
        self.cap = cap
        self.cap_tokens = cap_tokens
        self.reply_reserve = reply_reserve
        self.name = name
        self.waits = array("d")
        self.services = array("d")
        self.deviations: Counter[str] = Counter()
        self.per_agent: dict[str, list] = {}  # thread id -> [calls, admission wait s, service s]
        self.rec = {f: array(_TYPES.get(f, "d")) for f in CALL_FIELDS}

    @property
    def replicas(self) -> int:
        return self.fleet.replicas

    def bind_tools(self, tools: list) -> None:
        self.bound = self.fleet.bind_tools(tools)

    def gate_snapshot(self) -> list[int]:
        """Per replica: tokens of live context in flight, then requests in flight, then requests waiting."""
        loads = self.fleet.load()
        return [x.tokens for x in loads] + [x.requests for x in loads] + [x.waiting for x in loads]

    async def ainvoke(self, thread_id: str, messages: list[BaseMessage]) -> AIMessage:
        return await self.bound.ainvoke(thread_id, messages)

    def _record(self, c: CallRecord, reply: AIMessage) -> None:
        rec = self.per_agent.get(c.agent_id)
        if rec is None:
            rec = self.per_agent[c.agent_id] = [0, 0.0, 0.0]
        rec[0] += 1
        rec[1] += c.wait_s
        rec[2] += c.service_s
        self.waits.append(c.wait_s)
        self.services.append(c.service_s)
        r = self.rec
        r["t_end"].append(c.t_end)
        r["replica"].append(c.replica)
        r["wait"].append(c.wait_s)
        r["service"].append(c.service_s)
        r["prompt"].append(c.prompt_tokens)
        r["cached"].append(c.cached_tokens or 0)
        r["completion"].append(c.completion_tokens)
        r["gap"].append(c.gap_s if c.gap_s is not None else -1.0)
        r["after_sim"].append(c.after_tool == "simulate")
        r["estimate"].append(c.estimate)
        r["prev_prompt"].append(c.prev_prompt_tokens if c.prev_prompt_tokens is not None else -1)
        if getattr(reply, "invalid_tool_calls", None):
            self.deviations["invalid_tool_call"] += 1
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        if "<tool_call>" in content:
            self.deviations["unparsed_tool_call_text"] += 1
        if len(reply.tool_calls) > 1:
            self.deviations["several_tool_calls"] += 1

    def metrics(self, wall_s: float | None = None) -> dict:
        from rascal.telemetry import percentiles

        s = self.fleet.stats()
        r = self.rec
        errors = [e / (p + c) - 1 for e, p, c in zip(r["estimate"], r["prompt"], r["completion"]) if p + c > 0]
        gates = []
        for g in s["gates"]:
            g = dict(g)
            g["blocked_share"] = round(g.get("blocked_s", 0.0) / wall_s, 4) if wall_s else None
            gates.append(g)
        return {
            "replicas": s["replicas"],
            "cap_per_replica": self.cap,
            "cap_tokens_per_replica": self.cap_tokens,
            "reply_reserve_tokens": self.reply_reserve,
            "calls": s["calls"],
            "calls_per_replica": s["calls_per_replica"],
            "admission_wait_s": percentiles(self.waits),
            "service_s": percentiles(self.services),
            "prompt_tokens": s["prompt_tokens"],
            "completion_tokens": s["completion_tokens"],
            "cached_tokens": s["cached_tokens"],
            "calls_with_cache_count": s["calls_with_cache_count"],
            "in_flight_max": s["in_flight_max"],
            "gates": gates,
            # the admission estimate against the server's prompt and completion tokens
            "estimate_error": percentiles(errors, ps=(10, 50, 90)),
            "tokens_per_char": s["tokens_per_char"],
            "replies_tool_call": s["replies_tool_call"],
            "replies_final": s["replies_final"],
            "deviations": dict(self.deviations),
            "errors": s["errors"],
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

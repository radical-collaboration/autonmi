"""The model fleet's client: Flowgentic's fleet, with the characterization's records.

Flowgentic's `Fleet` routes each agent to one replica by a stable hash of its thread id, and
admits requests per replica while the tokens of live context in flight stay under a cap and the
requests in flight under a second cap (spike part 2, G2). Each agent process gets an equal share of
each replica's caps (`share`). Flowgentic counts agents queued for admission and in flight at a
server in its agent states.

Admission order. By default Flowgentic's gates admit first come, first served. With
`admission="cache"` (`ModelConfig.admission`) they keep a working set of agents per replica whose
contexts stay in the server's prefix cache (`rascal.fleet.admission`): a resident agent's call goes
first, and others become resident as the budget allows. The fleet tells the gate whose call it is,
records per call whether it was a resident's, forgets an agent that ended (`agent_done`), and,
with `own_tokens`, learns the prefix all agents share from the first calls' cached tokens, so that
each request counts only its own tokens.

A model server that goes away (it crashed and is restarting, or its job was preempted and
requeued) is waited out by Flowgentic's `Recovery`: one watch per replica, while the calls wait for
admission again. This module's `Recovery` is the check that watch runs: it rereads the model job's
endpoints and key files, asks the server's `/health`, and builds a new model when a requeued job
came back on another port or with another key.

This module keeps what the characterization needs from each call (Flowgentic hands it a
`CallRecord`): the wait for admission, the time at the server, the tokens, how many prompt tokens
the server found in its prefix cache, the gap since the agent's previous call, and whether a
simulation ran in between; and the deviations from a parsed tool call.

The reasoning knob. A call can carry a thinking budget (`ainvoke(..., think_budget=b)`): to vLLM,
the model's thinking switch turned on (`ModelConfig.thinking_on`, `chat_template_kwargs:
{enable_thinking: true}` for Qwen3) and `thinking_token_budget: b` (the servers need a reasoning
parser and `--reasoning-config`), with `max_tokens` raised by b; to the stub, the budget itself. A
call without one is sent as before, with thinking off (`thinking_off`). Flowgentic's fleet passes
these settings to the replica for that call only, so a model rebuilt after an outage gets them
too; it adds the budget to the call's admission estimate (`reserve`), carries it into the call's
record (`meta`), and leaves the thinking tokens out of the agent's learned size. Per call this
module records the budget and the thinking tokens. vLLM 0.19's chat API does not split those out of
its usage, so `ReasoningChatOpenAI` counts them from the reasoning text, which it then drops: like
`ChatOpenAI`, it keeps the thinking out of the reply, and so out of the conversation's history.
"""

from __future__ import annotations

import asyncio
import functools
import json
import urllib.request
from array import array
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from flowgentic.fleet import CallRecord, RequestAdmission, TokenAdmission
from flowgentic.fleet import Fleet as FlowgenticFleet
from flowgentic.fleet import Recovery as FlowgenticRecovery
from langchain_core.messages import AIMessage, BaseMessage

from rascal.config import ModelConfig
from rascal.fleet.admission import CacheAdmission, calling, current_call
from rascal.telemetry import AgentStates, percentiles


def message_chars(messages: list[BaseMessage]) -> int:
    """Characters of a conversation: contents and tool calls."""
    n = 0
    for m in messages:
        c = m.content
        n += len(c) if isinstance(c, str) else len(str(c))
        for call in getattr(m, "tool_calls", None) or ():
            n += len(call.get("name", "")) + len(json.dumps(call.get("args", {})))
    return n


def share_of(cap: int, share: float) -> int:
    """A process's share of a replica's cap: at least 1."""
    return max(1, int(cap * share))


# Per call: when it ended, its replica, admission wait and service (s), tokens (prompt, of them in
# the prefix cache, completion), the gap since the agent's previous call ended (s, -1 for a first
# call), whether a simulation ran just before it, the admission estimate (tokens), and the agent's
# previous prompt (tokens, -1 for a first call). With the reasoning knob, also the call's thinking
# budget and its thinking tokens (`THINK_FIELDS`).
CALL_FIELDS = (
    "t_end", "replica", "wait", "service", "prompt", "cached", "completion", "gap", "after_sim", "estimate", "prev_prompt",
)  # fmt: skip
THINK_FIELDS = ("budget", "thinking")
# With the cache admission, also whether the call was admitted as a resident's.
CACHE_FIELDS = ("resident",)
SHARED_SAMPLES = 16  # first calls whose cached tokens give the shared prefix
_TYPES = {"resident": "b", "replica": "h", "prompt": "l", "cached": "l", "completion": "l", "after_sim": "b", "estimate": "l", "prev_prompt": "l", "budget": "l", "thinking": "l"}  # fmt: skip


class Fleet:
    """`cap` and `cap_tokens` are this process's caps per replica (already its share). `admission`
    replaces them with another Flowgentic `Admission`, such as `CacheAdmission`; with
    `learn_shared`, a `CacheAdmission` gets the shared prefix from the first calls."""

    def __init__(
        self,
        models: list,
        cap: int,
        states: AgentStates | None = None,
        name: str = "",
        cap_tokens: int | None = None,
        reply_reserve: int = 64,
        think_kwargs=None,
        recovery: Recovery | None = None,
        admission=None,
        learn_shared: bool = False,
    ) -> None:
        if cap < 1:
            raise ValueError("the admission cap must be at least 1")
        if admission is None:
            admission = TokenAdmission(cap_tokens, cap) if cap_tokens else RequestAdmission(cap)
        self.admission = admission
        self.cache = isinstance(admission, CacheAdmission)
        self.learn_shared = learn_shared and self.cache
        self._first_cached: list[int] = []
        self.recovery = recovery
        if recovery is not None:
            recovery.models = list(models)
        self._models = list(models)
        self.fleet = FlowgenticFleet(
            models,
            admission=admission,
            reply_reserve=reply_reserve,
            recovery=None if recovery is None else recovery.watch,
            name=name,
        )
        self.fleet.add_listener(self._record)
        self.bound = self.fleet
        self.cap = cap
        self.cap_tokens = cap_tokens
        self.reply_reserve = reply_reserve
        self.name = name
        self.waits = array("d")
        self.services = array("d")
        self.deviations: Counter[str] = Counter()
        self.per_agent: dict[str, list] = {}  # thread id -> [calls, admission wait s, service s, thinking tokens]
        self.rec = {f: array(_TYPES.get(f, "d")) for f in CALL_FIELDS + (CACHE_FIELDS if self.cache else ())}
        # the reasoning knob: what a call with a thinking budget sends (`budget -> kwargs`), and its record
        self.think_kwargs = think_kwargs or (lambda b: {"think_budget": b})
        self.think_on = False  # set by the first call that carries a budget
        self.decision_calls = 0
        self.decisions_without_tool_call = 0
        self.thinking_tokens = 0
        self.calls_with_thinking = 0
        self.over_budget = 0  # calls whose thinking tokens exceeded their budget
        self.over_budget_max = 0  # by how many tokens, at most
        self.thinking_counted = "usage"  # how the replicas count thinking tokens (`make_fleet` says)

    @property
    def replicas(self) -> int:
        return self.fleet.replicas

    @property
    def models(self) -> list:
        """Each replica's model now: a requeued model job's replica gets a new one."""
        return self.recovery.models if self.recovery is not None else self._models

    def bind_tools(self, tools: list) -> None:
        self.bound = self.fleet.bind_tools(tools)

    def gate_snapshot(self) -> list[int]:
        """Per replica: tokens of live context in flight, then requests in flight, then requests waiting."""
        loads = self.fleet.load()
        return [x.tokens for x in loads] + [x.requests for x in loads] + [x.waiting for x in loads]

    async def ainvoke(self, thread_id: str, messages: list[BaseMessage], think_budget: int | None = None) -> AIMessage:
        """One model call. With `think_budget` (not None: the knob is on) it is recorded, and a
        budget above 0 makes the call think within it: its settings go to the replica for this call
        only, and the budget is added to the call's admission estimate."""
        kwargs = self.think_kwargs(think_budget) if think_budget else {}
        with calling(thread_id):  # whose call it is, for the cache admission's gate
            return await self.bound.ainvoke(thread_id, messages, reserve=think_budget or 0, meta=think_budget, **kwargs)

    def agent_done(self, thread_id: str) -> None:
        """An agent ended: Flowgentic's fleet forgets its size, and its gates hear it; the cache
        admission gives its place to others."""
        self.fleet.agent_done(thread_id)
        if self.cache:
            self.admission.forget(thread_id)

    def _record(self, c: CallRecord, reply: AIMessage) -> None:
        rec = self.per_agent.get(c.agent_id)
        if rec is None:
            rec = self.per_agent[c.agent_id] = [0, 0.0, 0.0, 0]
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
        if self.cache:
            call = current_call()
            r["resident"].append(bool(call is not None and call.resident))
            if self.learn_shared and c.gap_s is None and c.cached_tokens:
                self._learn_shared(c.cached_tokens)
        if getattr(reply, "invalid_tool_calls", None):
            self.deviations["invalid_tool_call"] += 1
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        if "<tool_call>" in content:
            self.deviations["unparsed_tool_call_text"] += 1
        if len(reply.tool_calls) > 1:
            self.deviations["several_tool_calls"] += 1
        if c.meta is not None or self.think_on:  # `meta` is the call's thinking budget
            rec[3] += self._think(c.meta or 0, reply, c.reasoning_tokens or 0)

    def _learn_shared(self, cached: int) -> None:
        """The prefix every agent shares (the system prompt and the tools): the median of the cached
        tokens of the first calls that found some, once `SHARED_SAMPLES` have."""
        if len(self._first_cached) >= SHARED_SAMPLES:
            return
        self._first_cached.append(cached)
        if len(self._first_cached) == SHARED_SAMPLES:
            self.admission.set_shared(sorted(self._first_cached)[SHARED_SAMPLES // 2])

    def _think(self, budget: int, reply: AIMessage, thinking: int) -> int:
        """Record a knob call's budget and thinking tokens; returns the thinking tokens."""
        r = self.rec
        if not self.think_on:
            self.think_on = True
            n = len(r["t_end"]) - 1  # calls before the knob's first: none had a budget
            for f in THINK_FIELDS:
                r[f] = array(_TYPES[f], bytes(array(_TYPES[f]).itemsize * n))
        r["budget"].append(budget)
        r["thinking"].append(thinking)
        if budget > 0:
            self.decision_calls += 1
            if not reply.tool_calls:
                self.decisions_without_tool_call += 1
        if thinking:
            self.calls_with_thinking += 1
            self.thinking_tokens += thinking
            if thinking > budget:
                self.over_budget += 1
                self.over_budget_max = max(self.over_budget_max, thinking - budget)
        return thinking

    def metrics(self, wall_s: float | None = None) -> dict:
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
            "admission": "cache" if self.cache else "fcfs",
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
            "retried_calls": s["retried_calls"],
            "recovery": self.recovery.metrics() if self.recovery is not None else None,
            **({"thinking": self.think_metrics()} if self.think_on else {}),
        }

    def think_metrics(self) -> dict:
        """The reasoning knob's calls: decision calls (with a budget), thinking tokens, the budget held."""
        r = self.rec
        decisions = [t for b, t in zip(r["budget"], r["thinking"]) if b > 0]
        return {
            "decision_calls": self.decision_calls,
            "decisions_without_tool_call": self.decisions_without_tool_call,
            "thinking_tokens": self.thinking_tokens,
            "calls_with_thinking": self.calls_with_thinking,
            "thinking_per_decision_call": percentiles(decisions, ps=(10, 50, 90, 99)) if decisions else None,
            "budget_per_decision_call": percentiles([b for b in r["budget"] if b > 0], ps=(10, 50, 90))
            if decisions
            else None,
            "over_budget_calls": self.over_budget,
            "over_budget_max_tokens": self.over_budget_max,
            "counted_by": self.thinking_counted,
        }

    def raw(self) -> dict:
        out = {f: list(a) for f, a in self.rec.items()}
        out["waits"], out["services"] = out["wait"], out["service"]  # M1's names
        return out


def http_health(url: str, timeout: float = 5.0) -> bool:
    """vLLM's `/health` answers 200 once the server serves, without the API key."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - down, refused, timed out: not healthy
        return False


class Recovery:
    """The check behind Flowgentic's recovery: is replica `i`'s server back, and on which URL and key?

    Flowgentic waits out a replica whose calls failed with a transient error (a connection error,
    a timeout, a 5xx, a 401 after a new key), for at most `cfg.outage_s`, with one watch per
    replica that calls `check` every `poll_s`; a check that raises, or does not answer within
    Flowgentic's `check_timeout_s` (30 s), counts as the replica still down. The check rereads the
    model job's endpoints and key files and asks the server's `/health`: a server restarted in place
    comes back at the same URL, while a model job that was preempted and requeued comes back on new
    ports with a new key, for every replica at once. Each replica's model is rebuilt (`build`) the
    first time its own check finds its URL or the key changed from those the model was built with,
    and `generation` counts it: the other replicas' watches then get new models too, rather than
    retrying their old URLs until `outage_s`.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        build: Callable[[str, str], Any],
        health: Callable[[str], bool] = http_health,
        poll_s: float = 5.0,
    ) -> None:
        self.endpoints = list(cfg.endpoints)
        self.api_key = cfg.api_key
        self.endpoints_file = cfg.endpoints_file
        self.api_key_file = cfg.api_key_file
        self.outage_s = cfg.outage_s
        self.build = build
        self.health = health
        self.generation = [0] * len(self.endpoints)
        self.models: list = []  # each replica's model now; the fleet sets the first ones
        # the URL and key each replica's model was built with
        self.built = [(url, self.api_key) for url in self.endpoints]
        self.watch = FlowgenticRecovery(self.check, outage_s=cfg.outage_s, poll_s=poll_s)

    @property
    def poll_s(self) -> float:
        return self.watch.poll_s

    @poll_s.setter
    def poll_s(self, value: float) -> None:
        self.watch.poll_s = value

    def _reread(self) -> tuple[list[str], str] | None:
        """The model job's endpoints and key now, or None while its files are missing or partial."""
        endpoints, key = self.endpoints, self.api_key
        try:
            if self.endpoints_file:
                endpoints = [u.strip() for u in Path(self.endpoints_file).read_text().splitlines() if u.strip()]
            if self.api_key_file:
                key = Path(self.api_key_file).read_text().strip()
        except OSError:
            return None
        if len(endpoints) != len(self.endpoints) or not key:
            return None  # a job still starting, or one with another number of servers
        return endpoints, key

    async def check(self, i: int):
        """Replica `i`'s model once its server answers, a new one if its URL or key changed; else None."""
        now = await asyncio.to_thread(self._reread)
        if now is None or not await asyncio.to_thread(self.health, now[0][i]):
            return None
        endpoints, key = now
        self.endpoints, self.api_key = endpoints, key
        if (endpoints[i], key) != self.built[i]:
            self.generation[i] += 1
            self.built[i] = (endpoints[i], key)
            self.models[i] = self.build(endpoints[i], key)
        return self.models[i]

    def _per_replica(self, counts) -> list:
        return [counts.get(i, 0) for i in range(len(self.generation))]

    @property
    def outages(self) -> list[int]:
        """Watches that saw the replica come back."""
        return self._per_replica(self.watch.outages)

    @property
    def gave_up(self) -> list[int]:
        """Watches that waited `outage_s` in vain."""
        return self._per_replica(self.watch.gave_up)

    @property
    def down_s(self) -> list[float]:
        return [round(s, 1) for s in self._per_replica(self.watch.down_s)]

    def metrics(self) -> dict:
        return {
            "outage_s": self.outage_s,
            "outages": self.outages,
            "down_s": self.down_s,
            "gave_up": self.gave_up,
            "endpoint_changes": list(self.generation),
        }


def load_tokenizer(path: str):
    """A Hugging Face fast tokenizer from a model directory or its `tokenizer.json`."""
    import os

    from tokenizers import Tokenizer

    return Tokenizer.from_file(os.path.join(path, "tokenizer.json") if os.path.isdir(path) else path)


def _reasoning_of(choice: Any) -> str | None:
    """The reasoning text vLLM's reasoning parser split out of a choice's message (`reasoning`, or
    `reasoning_content` in older vLLM)."""
    message = choice.get("message") if isinstance(choice, dict) else getattr(choice, "message", None)
    if message is None:
        return None
    for name in ("reasoning", "reasoning_content"):
        text = message.get(name) if isinstance(message, dict) else getattr(message, name, None)
        if text:
            return text
    return None


def thinking_tokens(reasoning: str, reply: AIMessage, completion: int, tokenizer=None) -> int:
    """Thinking tokens of a reply: the reasoning text's tokens with a tokenizer; without one, the
    reasoning's share of the reply's characters (with its tool calls), times the completion tokens."""
    if not reasoning:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(reasoning, add_special_tokens=False).ids)
    visible = message_chars([reply])
    return round(completion * len(reasoning) / (len(reasoning) + visible)) if completion else 0


@functools.cache
def reasoning_chat_openai():
    """`ChatOpenAI`, counting the thinking tokens of each reply into its `usage_metadata`
    (`output_token_details.reasoning`), from the reasoning text vLLM sends apart from the content.
    The text itself is dropped, as `ChatOpenAI` drops it: it stays out of the conversation."""
    from langchain_openai import ChatOpenAI
    from pydantic import PrivateAttr

    class ReasoningChatOpenAI(ChatOpenAI):
        tokenizer_path: str | None = None
        _tokenizer: Any = PrivateAttr(default=None)

        def _create_chat_result(self, response, generation_info=None):
            choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
            texts = [_reasoning_of(c) for c in choices or ()]
            result = super()._create_chat_result(response, generation_info)
            if self.tokenizer_path and self._tokenizer is None:
                self._tokenizer = load_tokenizer(self.tokenizer_path)  # `openai_models` loads it first
            for gen, text in zip(result.generations, texts):
                usage = getattr(gen.message, "usage_metadata", None)
                if not text or not usage:
                    continue
                n = thinking_tokens(text, gen.message, usage.get("output_tokens", 0) or 0, self._tokenizer)
                usage.setdefault("output_token_details", {})["reasoning"] = n
            return result

    return ReasoningChatOpenAI


def openai_model(cfg: ModelConfig, url: str, api_key: str | None = None, tokenizer=None):
    """A `ChatOpenAI` on one vLLM server, with G0's settings: temperature 0, thinking off (the model's
    `thinking_off` switch). It counts the thinking tokens of the calls with a budget
    (`reasoning_chat_openai`), with `tokenizer` if given; the fleet builds it again, with the same
    tokenizer, when the server's URL or key changes (`Recovery`)."""
    m = reasoning_chat_openai()(
        model=cfg.name,
        base_url=url.rstrip("/") + "/v1",
        api_key=(api_key if api_key is not None else cfg.api_key) or "EMPTY",
        temperature=0,
        max_tokens=cfg.max_tokens,
        timeout=cfg.timeout_s,
        max_retries=2,
        extra_body={"chat_template_kwargs": dict(cfg.thinking_off)} if cfg.thinking_off else None,
        tokenizer_path=cfg.tokenizer,
    )
    if tokenizer is not None:
        m._tokenizer = tokenizer
    return m


def openai_models(cfg: ModelConfig) -> list:
    """A `ChatOpenAI` per vLLM server. The calls with a thinking budget turn thinking on
    (`openai_think_kwargs`). The tokenizer is loaded once, at start-up: loading it in a reply held an
    agent process's loop for 6.7 s."""
    tokenizer = load_tokenizer(cfg.tokenizer) if cfg.tokenizer else None
    return [openai_model(cfg, url, tokenizer=tokenizer) for url in cfg.endpoints]


def openai_think_kwargs(cfg: ModelConfig):
    """What a call with thinking budget `b` sends to vLLM 0.19: the model's thinking switch on, the
    budget, and room for it in `max_tokens`. (A budget of 0 with thinking on does not stop the
    thinking in vLLM 0.19.1, so a call without a budget keeps thinking off instead.)"""

    def kwargs(b: int) -> dict:
        return {
            "extra_body": {"chat_template_kwargs": dict(cfg.thinking_on), "thinking_token_budget": b},
            "max_tokens": cfg.max_tokens + b,
        }

    return kwargs


def make_fleet(cfg: ModelConfig, states: AgentStates | None, bench: Any = None, share: float = 1.0) -> Fleet:
    """The fleet of one agent process, which gets `share` of each replica's caps."""
    recovery = None
    if cfg.kind == "openai":
        models = openai_models(cfg)
        think, counted = openai_think_kwargs(cfg), ("tokenizer" if cfg.tokenizer else "characters")
        if cfg.outage_s > 0:
            tokenizer = models[0]._tokenizer if models else None  # loaded once by `openai_models`
            recovery = Recovery(cfg, build=lambda url, key: openai_model(cfg, url, key, tokenizer=tokenizer))
    elif cfg.kind == "stub":
        from rascal.workflow.stub import WorkflowStub

        stub = {
            "latency_s": cfg.stub_latency_s, "kv_tokens": cfg.stub_kv_tokens, "tool_retries": cfg.stub_tool_retries,
            "decode_tps": cfg.stub_decode_tps, "think_median": cfg.stub_think_median, "think_sigma": cfg.stub_think_sigma,
        }  # fmt: skip
        models = [WorkflowStub(bench=bench, **stub) for _ in range(cfg.stub_replicas)]
        think, counted = None, "stub"
    else:
        raise ValueError(f"unknown model kind {cfg.kind!r}")
    cap_tokens = share_of(cfg.cap_tokens_per_replica, share) if cfg.cap_tokens_per_replica else None
    admission = None
    if cfg.admission == "cache":
        admission = CacheAdmission(
            cap_tokens,
            share_of(cfg.cap_per_replica, share),
            share_of(cfg.resident_tokens_per_replica, share),
            keep_s=cfg.keep_s,
        )
    elif cfg.admission != "fcfs":
        raise ValueError(f"unknown admission {cfg.admission!r}")
    fleet = Fleet(
        models,
        share_of(cfg.cap_per_replica, share),
        states,
        name=cfg.name,
        cap_tokens=cap_tokens,
        reply_reserve=cfg.reply_reserve_tokens,
        think_kwargs=think,
        recovery=recovery,
        admission=admission,
        learn_shared=cfg.own_tokens,
    )
    fleet.thinking_counted = counted
    return fleet

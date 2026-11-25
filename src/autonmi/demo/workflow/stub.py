"""A stub chat model that plays the workflow exactly as the prompt asks, without a GPU.

It reads the conversation (the candidate in the first human message, then the tool results) and
answers with the next tool call: look the material up `bench.lookup_calls` times, simulate at the
reference's conditions, analyze, simulate at each analysis's next point until one says converged
(or the simulation budget is spent), report the best analysis, then say DONE. With
`bench.plan_calls` N it calls `note` N times at each decision point, as the prompt asks: after the
last lookup (or first, with no lookups), and after each analysis. Every reply carries
`usage_metadata` at characters / 4. With `latency_s` it sleeps that long per call, as a server would.

A lookup that fails (the tool answers `{"error": ...}`, e.g. after the tool service's timeout) is
asked for again, as a model that reads the error would, up to `tool_retries` times in a row; after
that the stub raises `ToolGaveUp`, and the agent ends with that error (MTU-120).

With `kv_tokens` it keeps a prefix cache of that many tokens, least recently used first out, one
entry per conversation, and reports the prompt tokens it found there (`cache_read`), as vLLM does
with `--enable-prompt-tokens-details`.

A call with a thinking budget (`think_budget`, the reasoning knob) thinks for min(budget, a natural
length), as Qwen3-8B does: the natural length is a seeded lognormal per agent and call (median
`think_median`, shape `think_sigma`; with a median of 0 it thinks for the whole budget). It takes
`thinking / decode_tps` seconds longer, and reports the thinking tokens
(`output_token_details.reasoning`), within its output tokens.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
from collections import OrderedDict
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from autonmi.demo.config import Benchmark
from autonmi.demo.workflow import physics
from autonmi.demo.workflow.graph import DECIDES_AFTER, NOTE, trailing_notes

CID = re.compile(r"mat-\d{6}")


class ToolGaveUp(RuntimeError):
    """A tool kept failing after the stub's retries."""


def _data(m: ToolMessage) -> dict:
    try:
        d = json.loads(m.content)
    except (TypeError, ValueError):
        return {"error": str(m.content)}
    return d if isinstance(d, dict) else {"error": str(d)}


class WorkflowStub(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    bench: Any = None
    latency_s: float = 0.0
    kv_tokens: int = 0
    kv: Any = None  # conversation -> tokens cached, oldest first
    tool_retries: int = 3
    decode_tps: float = 30.0  # thinking tokens per second of a call
    think_median: float = 320.0  # the natural length of a decision call's thinking (0: the whole budget)
    think_sigma: float = 0.25

    @property
    def _llm_type(self) -> str:
        return "autonmi-workflow-stub"

    def bind_tools(self, tools: list, **kwargs: Any) -> WorkflowStub:
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("WorkflowStub is async only")

    def next_call(self, messages: list[BaseMessage]) -> tuple[str, dict] | None:
        """The next tool call, `(name, args)`, or None when the agent is done."""
        bench: Benchmark = self.bench or Benchmark()
        human = next(m for m in messages if isinstance(m, HumanMessage))
        cid = CID.search(str(human.content)).group(0)
        results = [m for m in messages if isinstance(m, ToolMessage)]

        def by(name):
            return [_data(m) for m in results if m.name == name]

        lookups, sims, analyses = by("lookup_reference"), by("simulate"), by("analyze")
        if by("report"):
            return None
        found = [d for d in lookups if "error" not in d]
        if len(found) < bench.lookup_calls:
            failed = 0  # the lookups that failed since the last that did not
            for d in reversed(lookups):
                if "error" not in d:
                    break
                failed += 1
            if failed > self.tool_retries:
                raise ToolGaveUp(f"lookup_reference failed {failed} times in a row: {lookups[-1]['error']}"[:400])
            return "lookup_reference", {"material": cid}
        start = physics.reference(physics.candidate(physics.index_of(cid), bench), bench)
        if bench.plan_calls:
            k, before = trailing_notes(messages)
            at_decision = before.name in DECIDES_AFTER if before is not None else not bench.lookup_calls
            if at_decision and k < bench.plan_calls:
                return NOTE, {"text": self.note_text(cid, before, k)}
            results = [m for m in results if m.name != NOTE]  # the workflow's own results
        if not results:  # no look-ups asked for: start from the conditions in the task
            return "simulate", {"temperature": start[0], "doping": start[1]}
        last = results[-1]
        data = _data(last)
        if last.name == "lookup_reference":
            return "simulate", {"temperature": data["synthesis_temperature_k"], "doping": data["dopant_fraction"]}
        if last.name == "simulate" and "result_key" in data:
            return "analyze", {"result_key": data["result_key"]}
        if last.name == "analyze" and "next" in data and not data.get("converged") and len(sims) < bench.max_sims:
            return "simulate", {"temperature": data["next"]["temperature"], "doping": data["next"]["doping"]}
        good = [a for a in analyses if "score" in a]
        if not good:
            return "report", {"temperature": start[0], "doping": start[1], "score": 0.0}
        best = max(good, key=lambda a: a["score"])
        return "report", {"temperature": best["temperature"], "doping": best["doping"], "score": best["score"]}

    @staticmethod
    def note_text(cid: str, before: ToolMessage | None, k: int) -> str:
        """A plan before the first simulation, or a reflection after an analysis."""
        if before is None or before.name != "analyze":
            return f"Plan for {cid}, part {k + 1}: simulate at the suggested starting conditions, analyze the result, and follow its next conditions until it converges."
        d = _data(before)
        then = "report the best analysis" if d.get("converged") else "simulate at the suggested next conditions"
        return f"Reflection on {cid}, part {k + 1}: the analysis scored {d.get('score')} and converged is {d.get('converged')}. Next I {then}."

    def thinking(self, messages: list[BaseMessage], budget: int) -> int:
        """Thinking tokens of a call with this budget: min(budget, the call's natural length)."""
        if budget <= 0 or self.think_median <= 0:
            return max(budget, 0)
        human = next((m for m in messages if isinstance(m, HumanMessage)), None)
        found = CID.search(str(human.content)) if human is not None else None
        n = sum(1 for m in messages if isinstance(m, AIMessage))
        seed = (self.bench or Benchmark()).seed
        # the seed's string keeps the demo's old name: the workload's results depend on it
        r = random.Random(f"rascal-think/{seed}/{found.group(0) if found else ''}/{n}")
        return min(budget, max(1, round(r.lognormvariate(math.log(self.think_median), self.think_sigma))))

    async def _agenerate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        think = self.thinking(messages, int(kwargs.get("think_budget") or 0))
        latency = self.latency_s + (think / self.decode_tps if think and self.decode_tps > 0 else 0.0)
        if latency > 0:
            await asyncio.sleep(latency)
        else:
            await asyncio.sleep(0)
        call = self.next_call(messages)
        if call is None:
            reply = AIMessage("DONE")
        else:
            name, args = call
            n = sum(1 for m in messages if isinstance(m, ToolMessage))
            reply = AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{n}", "type": "tool_call"}])
        prompt_chars = sum(len(str(m.content)) for m in messages)
        out_chars = len(str(reply.content)) + sum(len(json.dumps(c["args"])) for c in reply.tool_calls)
        prompt, out = prompt_chars // 4, out_chars // 4 + think
        reply.usage_metadata = {"input_tokens": prompt, "output_tokens": out, "total_tokens": prompt + out}
        if think:
            reply.usage_metadata["output_token_details"] = {"reasoning": think}
        if self.kv_tokens > 0:
            # the thinking is not kept in the conversation, so not in the cache either
            reply.usage_metadata["input_token_details"] = {"cache_read": self._cache(messages, prompt, out - think)}
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _cache(self, messages: list[BaseMessage], prompt: int, out: int) -> int:
        """The prompt tokens found in the cache; then cache this conversation, evicting the oldest."""
        if self.kv is None:
            self.kv = OrderedDict()
        human = next((m for m in messages if isinstance(m, HumanMessage)), None)
        key = str(human.content)[:200] if human is not None else ""
        hit = min(self.kv.pop(key, 0), prompt)
        self.kv[key] = prompt + out
        total = sum(self.kv.values())
        while total > self.kv_tokens and len(self.kv) > 1:
            _, n = self.kv.popitem(last=False)
            total -= n
        return hit

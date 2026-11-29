"""PROTOTYPE (A2A in populations): a tool-calling application whose agents call agents of other populations.

Agent `a<i>` of N, in P populations. A caller calls agent `a<(i + shift) mod N>` `calls` times, one
call after another, through the tool `call_agent` (a2a-hpc's `call_agent_tool`, which the population
hands over in `pop.state["a2a_call"]`), after waiting `delay_s`. `shift` is N/P by default: with
AUTONMI's in-order split, the target is in the next population. A run that answers a call gets
"ping <k> from a<i>" and answers "pong from a<j>: ping <k> from a<i>". The stub model plays every
agent; no GPU, no model server.

Knobs: agents, callers (the share of agents that call, from the first), calls, delay_s, shift,
quiet (populations whose agents never call, by the in-order split's index).
"""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path

from flowgentic.fleet import Reply, ToolCall, Usage
from flowgentic.host import current_agent

from autonmi.agent import AgentSpec, Check, PopulationContext, ToolAgent

_CALLER = re.compile(r"^You are agent (\S+)\. Call agent (\S+) (\d+) times?, after ([\d.]+) s\.")


class CallStub:
    """A Flowgentic transport that plays every agent of the toy: callers, quiet agents and answers."""

    model = "a2a-toy-stub"

    async def complete(self, messages, tools=None, **kwargs) -> Reply:
        messages = list(messages)
        first = next(m["content"] for m in messages if m.get("role") == "user")
        usage = Usage(prompt_tokens=8 * len(messages), completion_tokens=8)
        if first.startswith("ping"):  # a run answering a call: its id is <agent>:<task>:<message>
            me = (current_agent() or "").split(":", 1)[0]
            return Reply(content=f"pong from {me}: {first}", usage=usage, finish_reason="stop", model=self.model)
        m = _CALLER.match(first)
        if m is None:
            return Reply(content="DONE alone", usage=usage, finish_reason="stop", model=self.model)
        me, target, k, delay = m.group(1), m.group(2), int(m.group(3)), float(m.group(4))
        replies = [x["content"] for x in messages if x.get("role") == "tool"]
        if len(replies) < k:
            if not replies and delay:
                await asyncio.sleep(delay)
            call = ToolCall(id=f"c{len(replies)}", name="call_agent", args={"agent_id": target, "message": f"ping {len(replies)} from {me}"})
            return Reply(content="", tool_calls=(call,), usage=usage, finish_reason="tool_calls", model=self.model)
        return Reply(content=f"DONE {replies[-1]}", usage=usage, finish_reason="stop", model=self.model)


class A2AToy:
    """The application (`autonmi.agent.AgentDefinition`)."""

    name = "a2a-toy"

    def __init__(
        self,
        agents: int,
        populations: int,
        callers: float = 1.0,
        calls: int = 1,
        delay_s: float = 0.0,
        shift: int | None = None,
        quiet: tuple[int, ...] = (),
    ) -> None:
        self.knobs = {
            "agents": agents,
            "populations": populations,
            "callers": callers,
            "calls": calls,
            "delay_s": delay_s,
            "shift": agents // populations if shift is None else shift,
            "quiet": list(quiet),
        }

    def _block(self, i: int) -> int:
        share, extra = divmod(self.knobs["agents"], self.knobs["populations"])
        edge = extra * (share + 1)
        return i // (share + 1) if i < edge else extra + (i - edge) // share

    def caller(self, i: int) -> bool:
        k = self.knobs
        return i < round(k["callers"] * k["agents"]) and self._block(i) not in k["quiet"]

    def target(self, i: int) -> str:
        return f"a{(i + self.knobs['shift']) % self.knobs['agents']}"

    def agents(self):
        k = self.knobs
        for i in range(k["agents"]):
            if self.caller(i):
                text = f"You are agent a{i}. Call agent {self.target(i)} {k['calls']} times, after {k['delay_s']} s."
            else:
                text = f"You are agent a{i}. Answer and finish."
            yield AgentSpec(f"a{i}", text)

    def stub(self, replica: int) -> CallStub:
        return CallStub()

    def services(self, run_dir: Path, servers: int = 1):
        return [], []

    def build(self, pop: PopulationContext) -> ToolAgent:
        results = pop.state.setdefault("results", {})
        calls = pop.state.setdefault("calls", [])  # (caller run, target, seconds, reply)

        async def call_agent(agent_id: str, message: str) -> str:
            """Send a message to another agent of the campaign by its id, and return its reply."""
            t0 = time.perf_counter()
            reply = await pop.state["a2a_call"](agent_id, message)
            calls.append((current_agent(), agent_id, time.perf_counter() - t0, reply[:120]))
            return reply

        def on_done(result, output) -> None:
            if result.status == "done":
                results[result.id] = output.messages[-1]["content"]

        return ToolAgent(
            system_prompt="Call the agent you are told to with `call_agent`, then finish.",
            tools=[call_agent],
            max_model_calls=self.knobs["calls"] + 2,
            on_done=on_done,
        )

    def rows(self, pop: PopulationContext) -> list[dict]:
        results, calls = pop.state.get("results", {}), pop.state.get("calls", [])
        by_agent: dict[str, list] = {}
        for caller, target, seconds, reply in calls:
            by_agent.setdefault(caller, []).append({"target": target, "s": round(seconds, 6), "reply": reply})
        return [
            {"agent_id": a, "finished": a in results, "reply": results.get(a), "calls": by_agent.get(a, [])}
            for a in pop.agent_ids
        ]

    def verify(self, rows: list[dict], store) -> list[Check]:
        wrong, answered, total = [], 0, 0
        for r in rows:
            i = int(r["agent_id"][1:])
            if not self.caller(i):
                continue
            total += self.knobs["calls"]
            good = [c for c in r["calls"] if c["reply"].startswith(f"pong from {self.target(i)}: ping")]
            answered += len(good)
            if len(good) != self.knobs["calls"]:
                wrong.append(r["agent_id"])
        return [Check("every_call_answered", not wrong, {"answered": answered, "expected": total, "wrong": wrong[:10]})]

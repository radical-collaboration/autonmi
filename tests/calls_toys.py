"""A scripted toy whose agents call each other in the ways a test needs (`test_calls.py`).

`EchoToy(agents, calls)` is `CallingToy` with called runs that reply at once, with no simulation:
what a call itself costs, for `dragon_calls.py`'s timings.

`ProbeToy(agents, target=..., nested=..., nap_s=..., deadline_s=..., fail_in=...)`: agent `a<i>`
makes one call, to `a<i+1>` (`target="next"`), to `a<i>` itself (`"self"`), or to an id that cannot
be called (`"nobody"`), with `deadline_s`. A called run makes a call of its own first when
`nested`, then doubles its number in a simulation that sleeps `nap_s` seconds, during which it
suspends, and replies with the double. Population `fail_in` fails as it builds. An agent's result
is its call's reply, or `"<outcome>: <why>"`.
"""

from __future__ import annotations

import time
from collections import Counter

from flowgentic.tools import task_tool
from pydantic import BaseModel

from autonmi.calls import CallReply, called
from autonmi.conformance.toy import CallingToy, called_suspends
from autonmi.scripted import Call, Done, Report, ScriptedAgent, Simulate


class NapArgs(BaseModel):
    x: float
    s: float


def nap(x: float, s: float) -> dict:
    """Sleep `s` seconds, then double `x`."""
    time.sleep(s)
    return {"y": 2 * x}


def reply_of(event: CallReply) -> str:
    """Return the reply's text, or `"<outcome>: <why>"` when there is none."""
    return event.text if event.outcome == "reply" else f"{event.outcome}: {event.why}"


class EchoToy(CallingToy):
    """`CallingToy` whose called runs double their number at once, with no simulation."""

    name = "echo-toy"

    def build(self, pop):
        agent = super().build(pop)
        step = agent.step

        def answer_at_once(s: dict, event):
            return (s, Done(str(2 * s["x"]))) if s["phase"] == "answer" else step(s, event)

        agent.step = answer_at_once
        return agent


class ProbeToy(CallingToy):
    name = "probe-toy"

    def __init__(
        self,
        agents: int,
        target: str = "next",
        nested: bool = False,
        nap_s: float = 0.0,
        deadline_s: float | None = None,
        fail_in: int | None = None,
    ) -> None:
        self.knobs = {
            "agents": agents,
            "target": target,
            "nested": nested,
            "nap_s": nap_s,
            "deadline_s": deadline_s,
            "fail_in": fail_in,
        }

    def build(self, pop):
        if pop.index == self.knobs["fail_in"]:
            raise RuntimeError(f"population {pop.index} cannot build")
        results = pop.state.setdefault("results", {})
        pop.state.setdefault("completed", Counter())
        k = self.knobs

        def start(agent_id: str, spec) -> dict:
            if called(agent_id) is not None:
                return {"phase": "nested" if k["nested"] else "answer", "x": int(spec)}
            return {"phase": "call", "i": spec["i"]}

        def step(s: dict, event):
            if s["phase"] == "nested":
                return {**s, "phase": "answer"}, Call("a0", "0", call_id="n0")
            if s["phase"] == "answer":
                nested = reply_of(event) if isinstance(event, CallReply) else None
                return {**s, "phase": "answered", "nested": nested}, Simulate({"x": s["x"], "s": k["nap_s"]})
            if s["phase"] == "answered":
                return s, Done(f"{int(event['y'])} {s['nested']}" if s["nested"] else str(int(event["y"])))
            if s["phase"] == "call":
                i, n = s["i"], k["agents"]
                target = {"next": f"a{(i + 1) % n}", "self": f"a{i}", "nobody": "nobody"}[k["target"]]
                return {**s, "phase": "report"}, Call(target, str(i), deadline_s=k["deadline_s"])
            if s["phase"] == "report":
                return {**s, "phase": "done", "reply": reply_of(event)}, Report(reply_of(event))
            return s, Done(s["reply"])

        return ScriptedAgent(
            start=start,
            step=step,
            simulate=task_tool(nap, name="nap", args_schema=NapArgs, suspend=called_suspends),
            report=lambda agent_id, result: results.__setitem__(agent_id, result),
            model_calls_limit=0,
        )

    def verify(self, rows, store):
        return []

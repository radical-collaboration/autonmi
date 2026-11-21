"""Scripted agents: the application's code chooses each step, and a model is one of its services.

A scripted agent is a step function over a state that can be saved:

    state = agent.start(agent_id, input)
    state, action = agent.step(state, event)      # event: the result of the previous action

Its actions: `Model` (a call through the fleet; the event is the reply's text), `Simulate` (a task
on the population's engine; the agent suspends while it runs, and the event is the task's value),
`Lookup` (a tool call, inline; the event is its result), `Remember` (the agent's memory, in the
store), `Report` (its result, to the campaign) and `Done`.

`ScriptRunner` is a Flowgentic runner for the agent host, beside Flowgentic's `LoopRunner` for
tool-calling agents. Because the state is data, a suspended agent holds no memory: its state goes to
the store with the action it waits on, and comes back when the task ends. A repeat of the task is
safe: the tool runtime keys it by agent, call and step.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from flowgentic import _agents
from flowgentic.host import AgentState, Finished, Suspended


@dataclass(frozen=True)
class Model:
    messages: list
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Simulate:
    args: dict


@dataclass(frozen=True)
class Lookup:
    what: Any


@dataclass(frozen=True)
class Remember:
    value: Any


@dataclass(frozen=True)
class Report:
    result: Any


@dataclass(frozen=True)
class Done:
    output: Any = None


Action = Model | Simulate | Lookup | Remember | Report | Done


@dataclass
class ScriptedAgent:
    """What a scripted application gives a population (see the module's docstring)."""

    start: Callable[[str, Any], dict]  # (agent id, its input) -> its first state
    step: Callable[[dict, Any], tuple[dict, Action]]
    simulate: Any  # a Flowgentic task_tool, run on the population's engine
    lookup: Callable[[str, Any], Awaitable[Any]] | None = None
    remember: Callable[[str, Any], None] | None = None
    report: Callable[[str, Any], None] | None = None
    model_calls_limit: int = 100
    order: Any = None
    on_task: Callable | None = None
    on_done: Callable | None = None
    on_call: Callable | None = None


class ScriptRunner:
    """Runs scripted agents in Flowgentic's agent host (its `Runner` protocol)."""

    def __init__(self, fleet, agent: ScriptedAgent, runtime, store, key_prefix: str = "script/") -> None:
        self.fleet = fleet
        self.agent = agent
        self.runtime = runtime
        self.store = store
        self.key_prefix = key_prefix
        self.model_calls = self.simulations = self.lookups = self.suspensions = 0

    def key(self, agent_id: str) -> str:
        return f"{self.key_prefix}{agent_id}"

    async def start(self, agent) -> Any:
        state = self.agent.start(agent.id, agent.input)
        return await self._run(agent.id, state, None, {"calls": 0, "sims": 0})

    async def resume(self, agent, done: dict) -> Any:
        saved = self.store.get(self.key(agent.id), None)
        if saved is None:
            raise RuntimeError(f"agent {agent.id!r} has no saved state")
        self.store.delete(self.key(agent.id))
        job = self.runtime.submit(self.agent.simulate, agent.id, saved["call_id"], saved["args"], scope=saved["scope"])
        event = self._value(job)
        return await self._run(agent.id, saved["state"], event, saved["count"])

    def stats(self) -> dict:
        return {
            "model_calls": self.model_calls,
            "simulations": self.simulations,
            "lookups": self.lookups,
            "suspensions": self.suspensions,
        }

    def _value(self, job) -> Any:
        if job.cancelled():
            raise RuntimeError("the simulation's task was cancelled")
        value = job.result()
        tool = self.agent.simulate
        return tool.output(value) if tool.output is not None else value

    async def _run(self, agent_id: str, state: dict, event: Any, count: dict) -> Any:
        a = self.agent
        while True:
            state, action = a.step(state, event)
            event = None
            if isinstance(action, Model):
                if count["calls"] >= a.model_calls_limit:
                    raise RuntimeError(f"agent {agent_id!r} reached its limit of {count['calls']} model calls")
                reply = await self.fleet.ainvoke(agent_id, action.messages, **action.kwargs)
                count["calls"] += 1
                self.model_calls += 1
                event = reply.content
            elif isinstance(action, Simulate):
                call_id, scope = f"sim{count['sims']}", str(count["calls"])
                tool = a.simulate
                suspends = tool.suspends(agent_id, action.args)
                job = self.runtime.submit(tool, agent_id, call_id, action.args, scope=scope)
                count["sims"] += 1
                self.simulations += 1
                if not job.done() and suspends:
                    self.store.put(
                        self.key(agent_id),
                        {"state": state, "call_id": call_id, "args": action.args, "scope": scope, "count": count},
                    )
                    self.suspensions += 1
                    return Suspended(((call_id, self.runtime.key(agent_id, call_id, scope)),))
                with _agents.activity(AgentState.TOOL_WAIT):
                    await _agents.wait((job,))
                event = self._value(job)
            elif isinstance(action, Lookup):
                with _agents.activity(AgentState.TOOL_CALL):
                    event = await a.lookup(agent_id, action.what)
                self.lookups += 1
            elif isinstance(action, Remember):
                if a.remember is not None:
                    a.remember(agent_id, action.value)
            elif isinstance(action, Report):
                if a.report is not None:
                    a.report(agent_id, action.result)
            elif isinstance(action, Done):
                return Finished(action.output)
            else:
                raise TypeError(f"unknown action {action!r}")

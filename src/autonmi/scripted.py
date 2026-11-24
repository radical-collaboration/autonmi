"""Scripted agents: the application's code chooses each step, and a model is one of its services.

A scripted agent is a step function over a state that can be saved:

    state = agent.start(agent_id, input)
    state, action = agent.step(state, event)              # event: the result of the previous action
    state, action = await agent.step(state, event, ask)   # or a coroutine, which may call the model

Its actions: `Model` (a call through the fleet; the event is the reply's text), `Simulate` (a task
on the population's engine; the agent suspends while it runs, and the event is the task's value),
`SimulateAll` (several tasks at once, a fan-out with a barrier: the agent waits for all of them,
and the event is their values, in order), `Lookup` (a tool call, inline; the event is its result),
`Remember` (the agent's memory, in the store), `Report` (its result, to the campaign) and `Done`.

A step that is a coroutine gets `ask(messages, **kwargs) -> str`, the fleet bound to its agent, and
can call the model in the middle of its own code, as `Model` does between steps: an application
whose decision logic already awaits its model (fusion's Generator) runs unchanged. Only
simulations need to be actions: they are where an agent suspends.

`ScriptRunner` is a Flowgentic runner for the agent host, beside Flowgentic's `LoopRunner` for
tool-calling agents. Because the state is data, a suspended agent holds no memory: its state goes to
the store with the tasks it waits on, and comes back when they end. A repeat of a task is safe: the
tool runtime keys it by agent, call and step, and the runner refuses a `call_id` an agent already used.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from flowgentic.host import AgentState, Finished, Suspended, activity, wait

Ask = Callable[..., Awaitable[str]]  # ask(messages, **kwargs) -> the reply's text


@dataclass(frozen=True)
class Model:
    messages: list
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Simulate:
    """One task. `call_id` names it within the agent, which must not use it again (the runner raises
    if it does: the tool runtime would return the earlier task); by default `sim<n>`."""

    args: dict
    call_id: str | None = None


@dataclass(frozen=True)
class SimulateAll:
    """Tasks submitted at once; the agent waits for all of them (suspended, if the tool suspends)."""

    calls: tuple[Simulate, ...]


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


Action = Model | Simulate | SimulateAll | Lookup | Remember | Report | Done


class SimulationFailed(RuntimeError):
    """A simulation's task ended in an error; its `__cause__` is the task's own."""


@dataclass
class ScriptedAgent:
    """What a scripted application gives a population (see the module's docstring)."""

    start: Callable[[str, Any], dict]  # (agent id, its input) -> its first state
    # (state, event) -> (state, action), or a coroutine function (state, event, ask) -> (state, action)
    step: Callable[..., Any]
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
        step = agent.step
        # a coroutine function, or an object whose __call__ is one, gets `ask`
        self._asks = inspect.iscoroutinefunction(step) or (
            not inspect.isroutine(step) and inspect.iscoroutinefunction(type(step).__call__)
        )
        self.model_calls = self.simulations = self.lookups = self.suspensions = 0

    def key(self, agent_id: str) -> str:
        return f"{self.key_prefix}{agent_id}"

    async def start(self, agent) -> Any:
        state = self.agent.start(agent.id, agent.input)
        return await self._run(agent.id, state, None, {"calls": 0, "sims": 0, "ids": []})

    async def resume(self, agent, done: dict) -> Any:
        saved = self.store.get(self.key(agent.id), None)
        if saved is None:
            raise RuntimeError(f"agent {agent.id!r} has no saved state")
        self.store.delete(self.key(agent.id))
        tool = self.agent.simulate
        jobs = [self.runtime.submit(tool, agent.id, c, args, scope=s) for c, args, s in saved["calls"]]
        values = [self._value(job) for job in jobs]
        event = values if saved["many"] else values[0]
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
        exc = job.exception()
        if exc is not None:  # a new error: the job keeps its own, which must not gain this runner's frames
            raise SimulationFailed(f"the simulation's task failed: {type(exc).__name__}: {exc}") from exc
        value = job.result()
        tool = self.agent.simulate
        return tool.output(value) if tool.output is not None else value

    async def _run(self, agent_id: str, state: dict, event: Any, count: dict) -> Any:
        a = self.agent

        async def ask(messages: list, **kwargs) -> str:
            if count["calls"] >= a.model_calls_limit:
                raise RuntimeError(f"agent {agent_id!r} reached its limit of {count['calls']} model calls")
            reply = await self.fleet.ainvoke(agent_id, messages, **kwargs)
            count["calls"] += 1
            self.model_calls += 1
            return reply.content

        while True:
            if self._asks:
                state, action = await a.step(state, event, ask)
            else:
                out = a.step(state, event)
                if inspect.isawaitable(out):
                    if inspect.iscoroutine(out):
                        out.close()  # never awaited: no warning at collection
                    raise TypeError(
                        "the agent's step returned an awaitable: make it a coroutine function (state, event, ask)"
                    )
                state, action = out
            event = None
            if isinstance(action, Model):
                event = await ask(action.messages, **action.kwargs)
            elif isinstance(action, Simulate | SimulateAll):
                event = await self._simulate(agent_id, state, action, count)
                if isinstance(event, Suspended):
                    return event
            elif isinstance(action, Lookup):
                if a.lookup is None:
                    raise TypeError(f"agent {agent_id!r} looked up with no ScriptedAgent.lookup given")
                with activity(AgentState.TOOL_CALL):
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

    async def _simulate(self, agent_id: str, state: dict, action: Simulate | SimulateAll, count: dict) -> Any:
        """Submit the action's tasks; their value(s), or `Suspended` with the state saved."""
        many = isinstance(action, SimulateAll)
        tool, calls, jobs, suspends = self.agent.simulate, [], [], False
        ids = count.setdefault("ids", [])
        sims = action.calls if many else (action,)
        scope = str(count["calls"])
        named = [sim.call_id or f"sim{count['sims'] + n}" for n, sim in enumerate(sims)]
        for call_id in named:  # every id before any task is submitted: none runs for a refused action
            if f"{scope}/{call_id}" in ids or named.count(call_id) > 1:
                raise ValueError(
                    f"agent {agent_id!r} used call_id {call_id!r} again: it would get the earlier task's value"
                )
        for call_id, sim in zip(named, sims, strict=True):
            ids.append(f"{scope}/{call_id}")
            if tool.suspends(agent_id, sim.args):  # asked of every call, as a suspend policy counts them
                suspends = True
            jobs.append(self.runtime.submit(tool, agent_id, call_id, sim.args, scope=scope))
            calls.append((call_id, sim.args, scope))
            count["sims"] += 1
            self.simulations += 1
        if suspends and not all(job.done() for job in jobs):
            self.store.put(self.key(agent_id), {"state": state, "calls": calls, "many": many, "count": count})
            self.suspensions += 1
            return Suspended(tuple((c, self.runtime.key(agent_id, c, s)) for c, _, s in calls))
        with activity(AgentState.TOOL_WAIT):
            await wait(tuple(jobs))
        values = [self._value(job) for job in jobs]
        return values if many else values[0]

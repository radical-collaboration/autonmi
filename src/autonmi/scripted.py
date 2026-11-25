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

A simulation whose worker died (killed for memory, a crash in native code: `autonmi.pools.lost`) is
run again, with the same call and arguments, up to `retries` times (`PopulationConfig.retries`), and
the agent waits for that run instead; the simulation's own errors are not. Every simulation must be
safe to run again for the same call. `max_retries` (`PopulationConfig.max_retries`) caps the runs
again of the whole population: past it, a lost simulation fails its agent at once.

With `variants` (one copy of the simulation's tool per GPU of the population's node, under Dragon),
each new run goes to the copy with the fewest of this runner's tasks in flight.

A simulation that fails, or is cancelled, fails its agent (`SimulationFailed`): by default
(`task_errors="raise"`), an application's code reads only values, as `asyncio.gather` would give
them. An agent that wants to retry or skip a candidate asks for failures as values
(`task_errors="value"`): the event is then a `TaskFailed` in place of the value, in its slot of a
fan-out, and the step decides.

A step that is a coroutine gets `ask(messages, **kwargs) -> str`, the fleet bound to its agent, and
can call the model in the middle of its own code, as `Model` does between steps: an application
whose decision logic already awaits its model (fusion's Generator) runs unchanged. Only
simulations need to be actions: they are where an agent suspends.

`_ScriptRunner` is a Flowgentic runner for the agent host, beside Flowgentic's `LoopRunner` for
tool-calling agents. Because the state is data, a suspended agent holds no memory: its state goes to
the store with the tasks it waits on, and comes back when they end. A repeat of a task is safe: the
tool runtime keys it by agent, call and step, and the runner refuses a `call_id` an agent already used.

What a scripted application promises, beside the agent definition's (`autonmi.agent`):
- The state is plain data that pickles, and changes only through what `step` returns: when the agent
  suspends, the step gets back the store's copy, not the object it returned.
- `step` gives the same action for the same state and event (and the same model replies), so that an
  agent's result does not depend on whether it suspended or on its population.
- A `call_id` is used once per agent, and the simulation is safe to run again for the same call.
- A step never catches `asyncio.CancelledError`: a cancelled run ends its agents as cancelled.
- It should keep in the state, or in the store, everything the agent needs to go on, not in the
  population's memory (closures, `pop.state`): an agent can then resume in another process, once
  populations are recovered elsewhere. Not required yet.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from flowgentic.host import AgentState, Finished, Suspended, activity, wait

from autonmi.pools import lost

__all__ = [
    "Action",
    "Ask",
    "Done",
    "Lookup",
    "Model",
    "Remember",
    "Report",
    "ScriptedAgent",
    "Simulate",
    "SimulateAll",
    "SimulationFailed",
    "TaskFailed",
]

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


@dataclass(frozen=True)
class TaskFailed:
    """A simulation that returned no value, as an agent with `task_errors="value"` reads it: its call,
    and why (the task's error, or that it was cancelled)."""

    call_id: str
    error: str
    cancelled: bool = False


_TASK_ERRORS = ("raise", "value")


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
    # a simulation that fails: "raise" fails the agent (SimulationFailed); "value" gives the step a
    # TaskFailed in the task's place
    task_errors: str = "raise"
    order: Any = None
    on_task: Callable | None = None
    on_done: Callable | None = None
    on_call: Callable | None = None


class _ScriptRunner:
    """Runs scripted agents in Flowgentic's agent host (its `Runner` protocol)."""

    def __init__(
        self,
        fleet,
        agent: ScriptedAgent,
        runtime,
        store,
        key_prefix: str = "script/",
        retries: int = 0,
        max_retries: int | None = None,
        variants: list | None = None,
    ) -> None:
        if retries < 0:
            raise ValueError(f"retries is {retries}: 0 or more")
        if max_retries is not None and max_retries < 0:
            raise ValueError(f"max_retries is {max_retries}: None, or 0 or more")
        self.retries = retries  # runs again of a simulation whose worker died, at most
        self.max_retries = max_retries  # runs again of all of them, at most; None: no cap
        self._variants = list(variants) if variants else None
        self._flight = [0] * len(self._variants) if self._variants else []
        self.fleet = fleet
        self.agent = agent
        self.runtime = runtime
        self.store = store
        self.key_prefix = key_prefix
        if agent.task_errors not in _TASK_ERRORS:
            raise ValueError(f"task_errors is {agent.task_errors!r}: one of {_TASK_ERRORS}")
        step = agent.step
        # a coroutine function, or an object whose __call__ is one, gets `ask`
        self._asks = inspect.iscoroutinefunction(step) or (
            not inspect.isroutine(step) and inspect.iscoroutinefunction(type(step).__call__)
        )
        self.model_calls = self.simulations = self.lookups = self.suspensions = 0
        # tasks whose worker died; of those, run again; and those out of runs, left to fail (`capped`:
        # of those, the ones max_retries stopped)
        self.lost = self.rerun = self.lost_for_good = self.capped = 0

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
        calls = [tuple(c) for c in saved["calls"]]
        runs = dict(saved.get("runs") or {})
        decided = dict(saved.get("decided") or {})
        # the tasks it waited on, by their keys: they have ended, and the runtime gives them back
        jobs = [self.runtime.submit(tool, agent.id, c, args, scope=s) for c, args, s in calls]
        if self._run_lost_again(agent.id, calls, jobs, runs, decided):
            self.store.put(self.key(agent.id), {**saved, "calls": calls, "runs": runs, "decided": decided})
            self.suspensions += 1
            return Suspended(tuple((c, self.runtime.key(agent.id, c, s)) for c, _, s in calls))
        values = self._values(jobs, calls, runs, decided)
        event = values if saved["many"] else values[0]
        return await self._run(agent.id, saved["state"], event, saved["count"])

    def stats(self) -> dict:
        return {
            "model_calls": self.model_calls,
            "simulations": self.simulations,
            "lookups": self.lookups,
            "suspensions": self.suspensions,
            "lost": self.lost,
            "rerun": self.rerun,
            "lost_for_good": self.lost_for_good,
            "max_retries_spent": self.capped > 0,  # max_retries left a lost task to fail
        }

    def _submit(self, agent_id: str, call_id: str, args: dict, scope: str):
        """Submit a new run of a call: of the simulation's tool, or of its variant with the fewest of
        this runner's tasks in flight."""
        if not self._variants:
            return self.runtime.submit(self.agent.simulate, agent_id, call_id, args, scope=scope)
        i = min(range(len(self._variants)), key=self._flight.__getitem__)
        job = self.runtime.submit(self._variants[i], agent_id, call_id, args, scope=scope)
        self._flight[i] += 1

        def ended(_job, i=i) -> None:
            self._flight[i] -= 1

        job.add_done_callback(ended)
        return job

    def _run_lost_again(self, agent_id: str, calls: list, jobs: list, runs: dict, decided: dict) -> bool:
        """Submit again each ended task whose worker died, while its call has runs left: under a new
        scope (`<scope>~r<n>`), so a new task, with the same call id and arguments. `calls`, `jobs`,
        `runs` (runs so far, by call) and `decided` (each run left to fail, and why: "retries" or
        "max_retries") change in place, and a run decided is never counted again. Whether any was
        submitted again."""
        again = False
        for i, job in enumerate(jobs):
            call_id, args, scope = calls[i]
            if f"{scope}/{call_id}" in decided or not job.done() or job.cancelled() or not lost(job.exception()):
                continue
            base = scope.split("~", 1)[0]
            done = runs.get(f"{base}/{call_id}", 1)
            self.lost += 1
            if done > self.retries:
                decided[f"{scope}/{call_id}"] = "retries"
                self.lost_for_good += 1
                continue
            if self.max_retries is not None and self.rerun >= self.max_retries:
                decided[f"{scope}/{call_id}"] = "max_retries"
                self.lost_for_good += 1
                self.capped += 1
                continue
            runs[f"{base}/{call_id}"] = done + 1
            calls[i] = (call_id, args, f"{base}~r{done}")
            jobs[i] = self._submit(agent_id, call_id, args, calls[i][2])
            self.rerun += 1
            again = True
        return again

    def _values(self, jobs: list, calls: list, runs: dict, decided: dict) -> list:
        """The values of a step's calls, each with how many runs it had and why its last was left."""
        out = []
        for job, (call_id, _, scope) in zip(jobs, calls, strict=True):
            n = runs.get(f"{scope.split('~', 1)[0]}/{call_id}", 1)
            out.append(self._value(job, call_id, n, decided.get(f"{scope}/{call_id}")))
        return out

    def _value(self, job, call_id: str, runs: int = 1, why: str | None = None) -> Any:
        """The task's value for the step; or, if it gave none, `TaskFailed` (`task_errors="value"`) or
        `SimulationFailed`. `runs`: the call's runs; `why`: why its last, lost, was not run again."""
        from flowgentic.tools import TaskCancelled

        as_value = self.agent.task_errors == "value"
        if job.cancelled():
            if as_value:
                return TaskFailed(call_id, "the simulation's task was cancelled", cancelled=True)
            raise SimulationFailed("the simulation's task was cancelled")
        exc = job.exception()
        if exc is not None:  # a new error: the job keeps its own, which must not gain this runner's frames
            error = f"{type(exc).__name__}: {exc}"
            if lost(exc):
                died = "its worker died" if runs == 1 else f"its worker died in each of its {runs} runs"
                if why == "max_retries":
                    error = f"{died}, and the population has run max_retries={self.max_retries} again: {error}"
                elif runs > 1:
                    error = f"{died}; the last: {error}"
            if as_value:
                return TaskFailed(call_id, error[:2000], cancelled=isinstance(exc, TaskCancelled))
            raise SimulationFailed(f"the simulation's task failed: {error}") from exc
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
            jobs.append(self._submit(agent_id, call_id, sim.args, scope))
            calls.append((call_id, sim.args, scope))
            count["sims"] += 1
            self.simulations += 1
        if suspends and not all(job.done() for job in jobs):
            self.store.put(self.key(agent_id), {"state": state, "calls": calls, "many": many, "count": count})
            self.suspensions += 1
            return Suspended(tuple((c, self.runtime.key(agent_id, c, s)) for c, _, s in calls))
        runs: dict = {}
        decided: dict = {}
        with activity(AgentState.TOOL_WAIT):
            await wait(tuple(jobs))
            while self._run_lost_again(agent_id, calls, jobs, runs, decided):
                await wait(tuple(jobs))
        values = self._values(jobs, calls, runs, decided)
        return values if many else values[0]

"""Scripted agents: the application's code chooses each step, and a model is one of its services.

A scripted agent (`ScriptedAgent`) is a step function over a state that pickles:

    state = agent.start(agent_id, input)
    state, action = agent.step(state, event)              # event: the result of the previous action
    state, action = await agent.step(state, event, ask)   # or a coroutine, which may call the model

Each step returns an action: `Model`, `Simulate`, `SimulateAll`, `Lookup`, `Call`, `Remember`,
`Report` or `Done`. The next step gets the action's result as its event. Only simulations need to be actions:
they are where an agent suspends. A suspended agent holds no memory: its state goes to the store
with the tasks it waits on, and comes back when they end. A population runs scripted agents with
AUTONMI's own runner, beside Flowgentic's `LoopRunner` for tool-calling agents.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from flowgentic.host import AgentState, Finished, Suspended, activity, wait

from autonmi.calls import CallReply
from autonmi.pools import lost
from autonmi.store import awaited

if TYPE_CHECKING:
    import asyncio

    from flowgentic.fleet import Fleet
    from flowgentic.host import Agent, Step
    from flowgentic.tools import ToolRuntime

__all__ = [
    "Action",
    "Ask",
    "Call",
    "CallReply",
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

Ask = Callable[..., Awaitable[str]]
"""`ask(messages, **kwargs) -> str`: a model call through the fleet, bound to the agent.

A step that is a coroutine function gets it as its third argument. A call takes the arguments of
`Model`, counts as `Model` does, and returns the reply's text.
"""


@dataclass(frozen=True)
class Model:
    """Call the model through the population's fleet; the next event is the reply's text.

    The call counts toward the agent's `ScriptedAgent.model_calls_limit`.

    Attributes:
        messages: The conversation, as OpenAI Chat Completions messages.
        kwargs: Keyword arguments of the fleet's `ainvoke` for this call: the request's own, such as
            `max_tokens`, or the fleet's `reserve` and `meta`.
    """

    messages: list
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Simulate:
    """Run one task of the agent's `simulate` tool; the next event is the task's value.

    The task runs on the population's engine. The agent suspends while it runs when the tool's
    `suspend` says so and the task has not ended at once; otherwise the agent waits in place. The
    value goes through the tool's `output`, if it has one. A task whose worker died runs again, with
    the same call and arguments (`PopulationConfig.retries`), and the event is the last run's. A task
    that fails or is cancelled fails the agent with `SimulationFailed`, or with
    `task_errors="value"` the event is a `TaskFailed`.

    Attributes:
        args: The tool's arguments.
        call_id: The task's name within its agent, which the agent must not use again. None:
            `sim<n>`, where n counts the agent's earlier simulations. The runner refuses one used
            since the agent's last model call, which fails the agent (`ValueError`): the tool runtime
            would give back the earlier task's value.
    """

    args: dict
    call_id: str | None = None


@dataclass(frozen=True)
class SimulateAll:
    """Run several tasks of the `simulate` tool at once; the next event is their values, in order.

    A fan-out with a barrier: every call id is checked before any task is submitted, and the agent
    waits for all of them, suspended when the tool's `suspend` says so for any call and they have not
    all ended at once. Each task runs again and fails as one of `Simulate`'s does; with
    `task_errors="value"` a task that gives no value has a `TaskFailed` in its slot.

    Attributes:
        calls: The tasks, whose call ids must differ.
    """

    calls: tuple[Simulate, ...]


@dataclass(frozen=True)
class Lookup:
    """Await the agent's `lookup(agent_id, what)`, in place; the next event is its result.

    Without a `ScriptedAgent.lookup` the agent fails (`TypeError`).

    Attributes:
        what: What to look up, as the application's `lookup` takes it.
    """

    what: Any


@dataclass(frozen=True)
class Call:
    """Call another agent of the campaign, in place; the next event is a `CallReply`.

    The agent waits for the reply, holding its slot. A call that gets no reply never fails the
    agent: its `CallReply` says it failed or was refused, and why. Needs `CampaignConfig.calls`;
    without it the agent fails (`TypeError`).

    Attributes:
        agent_id: The id to call, which the definition's `can_be_called` must accept.
        message: The message.
        call_id: The call's name within its agent, which joins the call made to the run that
            answered it (its message id is `<agent id>#<call_id>`). None: `call<n>`, where n counts
            the agent's earlier calls.
        deadline_s: The call's deadline in seconds. None: `Calls.deadline_s`.
    """

    agent_id: str
    message: str
    call_id: str | None = None
    deadline_s: float | None = None


@dataclass(frozen=True)
class Remember:
    """Give `value` to the agent's `remember(agent_id, value)`; the next event is None.

    Without a `ScriptedAgent.remember` it does nothing.

    Attributes:
        value: What the agent remembers, as the application's `remember` takes it.
    """

    value: Any


@dataclass(frozen=True)
class Report:
    """Give `result` to the agent's `report(agent_id, result)`; the next event is None.

    Without a `ScriptedAgent.report` it does nothing.

    Attributes:
        result: The agent's result, as the application's `report` takes it.
    """

    result: Any


@dataclass(frozen=True)
class Done:
    """End the agent as done.

    Attributes:
        output: The agent's output, which `ScriptedAgent.on_done` gets.
    """

    output: Any = None


Action = Model | Simulate | SimulateAll | Lookup | Call | Remember | Report | Done
"""Any of the actions a step returns."""


class SimulationFailed(RuntimeError):
    """A simulation's task failed or was cancelled, and so failed its agent (`task_errors="raise"`).

    Its message says why; its `__cause__` is the task's own error, when the task has one.
    """


@dataclass(frozen=True)
class TaskFailed:
    """A simulation that gave no value, as a step reads it with `task_errors="value"`.

    Attributes:
        call_id: The call's id.
        error: Why: the task's error, as `"<type>: <message>"` and at most 2,000 characters, or that
            it was cancelled. For a task whose worker died, it can also say how many runs the call
            had, and that `max_retries` stopped another.
        cancelled: Whether the task was cancelled, or ended as Flowgentic's `TaskCancelled`.
    """

    call_id: str
    error: str
    cancelled: bool = False


_TASK_ERRORS = ("raise", "value")


@dataclass
class ScriptedAgent:
    """A scripted agent, as an application's `build(pop)` gives it to its population.

    The population calls `start` once per agent, then `step` with each event until a step returns
    `Done`. Every callback runs in the population's process, on its event loop.

    What the application promises, beside the agent definition's (`autonmi.agent`):

    - The state is plain data that pickles, and changes only through what `step` returns: when the
      agent suspends, the next step gets the store's copy, not the object the step returned.
    - `step` gives the same action for the same state and event (and the same model replies), so
      that an agent's result does not depend on whether it suspended or on its population.
    - A `call_id` is used once per agent, and a simulation is safe to run again for the same call.
    - A step never catches `asyncio.CancelledError`: a cancelled run ends its agents as cancelled.
    - It should keep everything the agent needs to go on in the state or the store, not in the
      population's memory (closures, `pop.state`). Not required yet: it will be, once an agent can
      resume in another process.

    Attributes:
        start: `(agent_id, input) -> state`: the agent's first state, from its spec's input.
        step: `(state, event) -> (state, action)`, or a coroutine function
            `(state, event, ask) -> (state, action)` that may call the model with `ask` (`Ask`) in
            the middle of its own code. An object whose `__call__` is a coroutine function counts as
            one. The first step's event is None. A plain function that returns an awaitable fails
            its agent (`TypeError`).
        simulate: The Flowgentic `task_tool` that `Simulate` and `SimulateAll` run on the
            population's engine.
        lookup: `async (agent_id, what) -> result`, awaited for each `Lookup`.
        remember: `(agent_id, value)`, called for each `Remember`.
        report: `(agent_id, result)`, called for each `Report`.
        model_calls_limit: Model calls per agent, at most, over its whole run, by `Model` and `ask`
            together; one more fails the agent (`RuntimeError`).
        task_errors: What a simulation that fails, or is cancelled, gives its agent. `"raise"`: the
            agent fails (`SimulationFailed`). `"value"`: the step gets a `TaskFailed` in the task's
            place, and decides. Anything else is refused (`ValueError`) when the population starts.
        order: The tool runtime's order policy (Flowgentic's `TaskOrder`), which decides when the
            population's tasks are submitted. None: at once.
        on_task: A listener on the record of each of the population's tasks (Flowgentic's
            `TaskRecord`), as each ends.
        on_done: `(result, output)`: called as each agent ends, with Flowgentic's `AgentResult`
            and `Done`'s output (None for an agent not done).
        on_call: `(record, reply)`: called after each model call that completes, with Flowgentic's
            `CallRecord` and `Reply`.
    """

    start: Callable[[str, Any], dict]
    step: Callable[..., Any]
    simulate: Any
    lookup: Callable[[str, Any], Awaitable[Any]] | None = None
    remember: Callable[[str, Any], None] | None = None
    report: Callable[[str, Any], None] | None = None
    model_calls_limit: int = 100
    task_errors: Literal["raise", "value"] = "raise"
    order: Any = None
    on_task: Callable | None = None
    on_done: Callable | None = None
    on_call: Callable | None = None


class _ScriptRunner:
    """Run scripted agents in Flowgentic's agent host (its `Runner` protocol).

    A suspended agent's state goes to the store, under `key(agent_id)`, with the tasks it waits on. A
    repeat of a task is safe: the tool runtime keys it by agent, call and scope (the agent's model
    calls so far), and the runner refuses a call id the agent used since its last model call. With
    `variants` (a copy of the simulation's tool per GPU of the population's node, under Dragon),
    each new run goes to the copy with the fewest of this runner's tasks in flight.
    """

    def __init__(
        self,
        fleet: Fleet,
        agent: ScriptedAgent,
        runtime: ToolRuntime,
        store: Any,
        key_prefix: str = "script/",
        retries: int = 0,
        max_retries: int | None = None,
        variants: list | None = None,
        caller: Any = None,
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
        self.caller = caller  # the population's calls (autonmi.calls.Caller); None: calls are off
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

    async def start(self, agent: Agent) -> Step:
        state = self.agent.start(agent.id, agent.input)
        return await self._run(agent.id, state, None, {"calls": 0, "sims": 0, "ids": []})

    async def resume(self, agent: Agent, done: dict) -> Step:
        saved = await awaited(self.store, "get", self.key(agent.id), None)
        if saved is None:
            raise RuntimeError(f"agent {agent.id!r} has no saved state")
        await awaited(self.store, "delete", self.key(agent.id))
        tool = self.agent.simulate
        calls = [tuple(c) for c in saved["calls"]]
        runs = dict(saved.get("runs") or {})
        decided = dict(saved.get("decided") or {})
        # the tasks it waited on, by their keys: they have ended, and the runtime gives them back
        jobs = [self.runtime.submit(tool, agent.id, c, args, scope=s) for c, args, s in calls]
        if self._run_lost_again(agent.id, calls, jobs, runs, decided):
            again = {**saved, "calls": calls, "runs": runs, "decided": decided}
            await awaited(self.store, "put", self.key(agent.id), again)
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
        """Submit a new run of a call, of the simulation's tool or of its least busy variant."""
        if not self._variants:
            return self.runtime.submit(self.agent.simulate, agent_id, call_id, args, scope=scope)
        i = min(range(len(self._variants)), key=self._flight.__getitem__)
        job = self.runtime.submit(self._variants[i], agent_id, call_id, args, scope=scope)
        self._flight[i] += 1

        def ended(_job: asyncio.Future, i: int = i) -> None:
            self._flight[i] -= 1

        job.add_done_callback(ended)
        return job

    def _run_lost_again(self, agent_id: str, calls: list, jobs: list, runs: dict, decided: dict) -> bool:
        """Submit again each lost task while its call has runs left; return whether any was.

        A lost task is an ended one whose worker died. A run again has a new scope (`<scope>~r<n>`),
        so it is a new task, with the same call id and arguments. `calls`, `jobs`, `runs` (runs so
        far, by call) and `decided` (each run left to fail, and why: "retries" or "max_retries")
        change in place, and a run decided is never counted again.
        """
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
        """Return the values of a step's calls, each with how many runs it had and why its last was left."""
        out = []
        for job, (call_id, _, scope) in zip(jobs, calls, strict=True):
            n = runs.get(f"{scope.split('~', 1)[0]}/{call_id}", 1)
            out.append(self._value(job, call_id, n, decided.get(f"{scope}/{call_id}")))
        return out

    def _value(self, job: asyncio.Future, call_id: str, runs: int = 1, why: str | None = None) -> Any:
        """Return the task's value for the step; or, if it gave none, a `TaskFailed`.

        `runs` is the call's runs, and `why` why its last, lost, was not run again.

        Raises:
            SimulationFailed: The task gave no value, and the agent reads failures as errors.
        """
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

        async def ask(messages: list, **kwargs: Any) -> str:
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
            elif isinstance(action, Call):
                if self.caller is None:
                    raise TypeError(f"agent {agent_id!r} called another agent with calls off: set CampaignConfig.calls")
                count["agent_calls"] = count.get("agent_calls", 0) + 1
                call_id = action.call_id or f"call{count['agent_calls'] - 1}"
                event = await self.caller.call(agent_id, action.agent_id, action.message, call_id, action.deadline_s)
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
            saved = {"state": state, "calls": calls, "many": many, "count": count}
            await awaited(self.store, "put", self.key(agent_id), saved)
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

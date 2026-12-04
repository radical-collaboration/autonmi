"""What the tests of remote-side agents run (`tests/test_remote.py`): an application, and engines.

The engines are RHAPSODY's echo engine (`rhapsody.testing.echo_agent`) and variants of it, made by
the factories below, which `RemoteAgents.engine` names as `"remote_toys:<factory>"`. The echo engine
answers each turn with `"<agent id> re: <prompt>"`.
"""

from __future__ import annotations

from rhapsody.api.errors import TaskExecutionError
from rhapsody.backends.agents import AgentState, TurnResult
from rhapsody.testing.echo_agent import EchoAgentBackend

from autonmi.agent import AgentSpec, Check, ToolAgent

ENGINES: list = []
"""Every engine the factories below made, in order."""


class Echoes:
    """A tool-calling application without tools: each agent `a<i>` gets the prompt `task <i>`.

    An agent is done and finished when it ended with an answer, which its row keeps with every
    turn's answer. The agents named in `nudge` are nudged once. `model_kwargs` and `on_call` set
    what a local-side agent would use.
    """

    name = "echoes"

    def __init__(self, n: int, nudge: tuple[str, ...] = (), local_only: bool = False) -> None:
        self.n, self.nudge, self.local_only = n, nudge, local_only
        self.knobs: dict = {"agents": n}

    def agents(self):
        return [AgentSpec(f"a{i}", f"task {i}") for i in range(self.n)]

    def services(self, run_dir, servers=1):
        return [], []

    def stub(self, replica):
        raise AssertionError("a remote-side population makes no stub")

    def build(self, pop):
        ended = pop.state.setdefault("ended", {})

        def on_done(result, output):
            ended[result.id] = (result.status, output)

        def nudge(agent_id: str):
            return "Report now." if agent_id in self.nudge else None

        extra = {"model_kwargs": {"temperature": 0.0}, "on_call": lambda rec, reply: None} if self.local_only else {}
        return ToolAgent(
            system_prompt="Echo.",
            tools=[],
            max_model_calls=5,
            on_done=on_done,
            nudge=nudge if self.nudge else None,
            **extra,
        )

    def rows(self, pop):
        ended = pop.state.get("ended", {})
        rows = []
        for a in pop.agent_ids:
            status, output = ended.get(a, (None, None))
            rows.append(
                {
                    "agent_id": a,
                    "finished": status == "done" and output is not None,
                    "answer": getattr(output, "answer", None),
                    "answers": [t.answer for t in output.turns] if output is not None else [],
                }
            )
        return rows

    def verify(self, rows, store):
        return [Check("every_echo_answered", all(r["finished"] for r in rows), None)]


def by_parity(agent_id: str) -> str:
    """Pipeline `even` for agents with an even number, `odd` for the others."""
    return "even" if int(agent_id[1:]) % 2 == 0 else "odd"


def to_nowhere(agent_id: str) -> str:
    """Pipeline `nowhere` for agent `a1`, which no `Pipeline` defines; `even` for the others."""
    return "nowhere" if agent_id == "a1" else "even"


def broken(agent_id: str) -> str:
    """Raise for agent `a1`; pipeline `even` for the others."""
    if agent_id == "a1":
        raise LookupError("no pipeline for a1")
    return "even"


def held_echo() -> EchoAgentBackend:
    """An echo engine whose turn on `task 0` waits until its gate is set, which no test sets."""
    engine = EchoAgentBackend()
    engine.hold("task 0")
    ENGINES.append(engine)
    return engine


class Flaky(EchoAgentBackend):
    """An echo engine that fails the turn on `task 1`, and ends the session of the agent with `task 2`."""

    async def _turn(self, agent, task):
        prompt = task["prompt"]
        if prompt not in ("task 1", "task 2"):
            return await super()._turn(agent, task)
        ended = prompt == "task 2"
        usage = {"prompt_tokens": 1, "output_tokens": 0, "cached_prompt_tokens": 0, "model_calls": 1, "partial": False}
        task["return_value"] = TurnResult(agent.spec.agent_id, agent.turns, None, "boom", [], 0.0, usage, ended)
        task["usage"] = usage
        task["exception"] = TaskExecutionError(task["uid"], "boom")
        if ended:
            agent.state = AgentState.DEAD
        agent.running = None
        self._callback_func(task, "FAILED")


def flaky() -> Flaky:
    engine = Flaky()
    ENGINES.append(engine)
    return engine


def _done(engine: EchoAgentBackend, agent, task, usage: dict | None, ended: bool = False) -> None:
    """End `task` DONE with the echo's answer, `usage` as the engine's report, and `ended` as its end of session."""
    answer = f"{agent.spec.agent_id} re: {task['prompt']}"
    task["return_value"] = TurnResult(agent.spec.agent_id, agent.turns, answer, None, [], 0.0, usage, ended)
    task["response"], task["usage"] = answer, usage
    agent.turns += 1
    if ended:
        agent.state = AgentState.DEAD
    agent.running = None
    engine._callback_func(task, "DONE")


class Gappy(EchoAgentBackend):
    """An echo engine that reports no usage for the turn on `task 0`, and partial usage for the turn on `task 1`."""

    async def _turn(self, agent, task):
        if task["prompt"] == "task 0":
            return _done(self, agent, task, None)
        if task["prompt"] == "task 1":
            usage = {"prompt_tokens": 1, "output_tokens": 1, "cached_prompt_tokens": 0, "model_calls": 1}
            return _done(self, agent, task, {**usage, "partial": True})
        return await super()._turn(agent, task)


def gappy() -> Gappy:
    return Gappy()


class Ending(EchoAgentBackend):
    """An echo engine whose turn on `task 0` answers, and ends the agent's session."""

    async def _turn(self, agent, task):
        if task["prompt"] != "task 0":
            return await super()._turn(agent, task)
        usage = {"prompt_tokens": 1, "output_tokens": 1, "cached_prompt_tokens": 0, "model_calls": 1, "partial": False}
        return _done(self, agent, task, usage, ended=True)


def ending() -> Ending:
    return Ending()


class Recording(EchoAgentBackend):
    """An echo engine that keeps every spec it is asked to start, in `specs`."""

    def __init__(self, name: str = "agents") -> None:
        super().__init__(name)
        self.specs: list = []

    async def start_agents(self, specs):
        specs = list(specs)
        self.specs.extend(specs)
        return await super().start_agents(specs)


def recording() -> Recording:
    engine = Recording()
    ENGINES.append(engine)
    return engine


class Refusing(EchoAgentBackend):
    """An echo engine that refuses to start agent `a1`."""

    async def start_agents(self, specs):
        specs = list(specs)
        failures = await super().start_agents([s for s in specs if s.agent_id != "a1"])
        failures.update({s.agent_id: RuntimeError("no room for a1") for s in specs if s.agent_id == "a1"})
        return failures


def refusing() -> Refusing:
    return Refusing()


class StopFails(EchoAgentBackend):
    """An echo engine whose shutdown raises."""

    async def shutdown(self) -> None:
        await super().shutdown()
        raise RuntimeError("the engine did not shut down")


def stop_fails() -> StopFails:
    return StopFails()


def not_an_engine() -> object:
    """A factory that gives no agent backend."""
    return object()

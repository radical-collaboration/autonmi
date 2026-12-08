"""What the tests of remote-side agents run (`tests/test_remote.py`): an application, and engines.

The engines are RHAPSODY's echo engine (`rhapsody.testing.echo_agent`) and variants of it, made by
the factories below, which `RemoteAgents.engine` names as `"remote_toys:<factory>"`. The echo engine
answers each turn with `"<agent id> re: <prompt>"`. `StubEngine` calls tools over MCP instead, as
Dragon's agents do, playing the conformance kit's tool-calling toy's model.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json

from rhapsody.api.errors import TaskExecutionError
from rhapsody.backends.agents import AgentState, TurnResult
from rhapsody.testing.echo_agent import EchoAgentBackend

from autonmi.agent import AgentSpec, Check, ToolAgent
from autonmi.conformance.toy import ToolStub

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


class StubEngine(EchoAgentBackend):
    """An engine whose agents call their tools over MCP, as Dragon's do: it plays the conformance kit's `ToolStub`.

    It takes specs with `mcp_servers`, which the echo engine refuses. Each turn of an agent with
    servers runs the stub's steps on the agent's first server, over streamable HTTP with the server's
    token: list the tools, ask the stub for the next call, make it, and add the call and its result
    to the conversation, until the stub answers, at most `max_tool_call_iterations` steps. Each step
    is one model call in the turn's usage. A tool's error, which the stub cannot read, fails the turn.
    An agent without servers is echoed.
    """

    def __init__(self, name: str = "agents") -> None:
        super().__init__(name)
        self.servers: dict[str, list] = {}
        self.stub = ToolStub()

    async def start_agents(self, specs):
        specs = list(specs)
        servers = {s.agent_id: list(s.mcp_servers) for s in specs}
        failures = await super().start_agents([dataclasses.replace(s, mcp_servers=[]) for s in specs])
        self.servers.update({a: given for a, given in servers.items() if a not in failures and given})
        return failures

    async def _turn(self, agent, task):
        agent_id = agent.spec.agent_id
        if agent_id not in self.servers:
            return await super()._turn(agent, task)
        self.started.add((agent_id, task["prompt"]))
        try:
            new, steps = await self._steps(agent, task["prompt"], self.servers[agent_id][0])
        except asyncio.CancelledError:
            self._fail(task, "agent stopped")
        except Exception as exc:  # noqa: BLE001 - the turn fails with it
            self._fail(task, f"the turn failed: {type(exc).__name__}: {exc}")
        else:
            agent.history.extend(new)
            usage = {"prompt_tokens": 8 * len(agent.history), "output_tokens": 8 * steps, "cached_prompt_tokens": 0}
            usage.update(model_calls=steps, partial=False)
            answer = new[-1]["content"]
            task["return_value"] = TurnResult(agent_id, agent.turns, answer, None, new, 0.0, usage)
            task["response"], task["usage"] = answer, usage
            agent.turns += 1
            self._callback_func(task, "DONE")
        finally:
            agent.running = None
            self._run_next(agent)

    async def _steps(self, agent, prompt: str, server) -> tuple[list[dict], int]:
        import httpx2
        from mcp import Client
        from mcp.client.streamable_http import streamable_http_client

        new: list[dict] = [{"role": "user", "content": prompt}]
        headers = {"Authorization": f"Bearer {server.token}"} if server.token else {}
        timeout = httpx2.Timeout(30.0, read=300.0)
        async with (
            httpx2.AsyncClient(headers=headers, timeout=timeout) as http,
            Client(streamable_http_client(server.url, http_client=http)) as client,
        ):
            listed = (await client.list_tools()).tools
            tools = [{"type": "function", "function": {"name": t.name}} for t in listed]
            for step in range(1, agent.spec.max_tool_call_iterations + 1):
                call = self.stub.next_call(agent.history + new, tools)
                if call is None:
                    new.append({"role": "assistant", "content": "Reported."})
                    return new, step
                name, args = call
                call_id = f"call-{len(agent.history) + len(new)}"
                function = {"name": name, "arguments": json.dumps(args)}
                new.append({"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "function": function}]})
                result = await client.call_tool(name, args)
                text = result.content[0].text if result.content else ""
                if result.is_error:
                    raise RuntimeError(f"{name}: {text}")
                new.append({"role": "tool", "tool_call_id": call_id, "content": text})
        raise RuntimeError(f"no answer within {agent.spec.max_tool_call_iterations} model calls")


def stub_engine() -> StubEngine:
    engine = StubEngine()
    ENGINES.append(engine)
    return engine

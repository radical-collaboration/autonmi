"""What the tests of remote-side agents run (`tests/test_remote.py`): an application, and engines.

The engines are RHAPSODY's echo engine (`rhapsody.testing.echo_agent`) and variants of it, made by
the factories below, which `RemoteAgents.engine` names as `"remote_toys:<factory>"`. The echo engine
answers each turn with `"<agent id> re: <prompt>"`. `StubEngine` calls tools over MCP instead, as
Dragon's agents do, playing the conformance kit's tool-calling toy's model. `FakeDragon` stands in for
RHAPSODY's Dragon backends, without Dragon.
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


def _done(
    engine: EchoAgentBackend, agent, task, usage: dict | None, ended: bool = False, new_messages: list | None = None
) -> None:
    """End `task` DONE with the echo's answer, `usage` as the engine's report, `ended` as its end of session, and
    `new_messages` as the messages the turn added."""
    answer = f"{agent.spec.agent_id} re: {task['prompt']}"
    new = new_messages or []
    task["return_value"] = TurnResult(agent.spec.agent_id, agent.turns, answer, None, new, 0.0, usage, ended)
    task["response"], task["usage"] = answer, usage
    agent.turns += 1
    if ended:
        agent.state = AgentState.DEAD
    agent.running = None
    engine._callback_func(task, "DONE")


class Gappy(EchoAgentBackend):
    """An echo engine that reports no usage for the turn on `task 0`, with two model calls in its messages (a
    tool request and the answer), and partial usage for the turn on `task 1`: an engine that reports usage
    and leaves some out."""

    async def _turn(self, agent, task):
        if task["prompt"] == "task 0":
            calls = [{"role": "assistant", "content": None, "tool_calls": [{"id": "c0"}]}]
            calls += [{"role": "tool", "tool_call_id": "c0", "content": "x"}, {"role": "assistant", "content": "ok"}]
            return _done(self, agent, task, None, new_messages=calls)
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


class Started:
    """What a wrong factory gives: no agent backend, but something it started, with a `shutdown`.

    `shutdown` is a coroutine function unless `sync`, and raises after counting when `fails`.
    """

    def __init__(self, sync: bool = False, fails: bool = False) -> None:
        self.sync, self.fails, self.shutdowns = sync, fails, 0

    def _shutdown(self) -> None:
        self.shutdowns += 1
        if self.fails:
            raise RuntimeError("it did not shut down")

    def shutdown(self):
        if self.sync:
            return self._shutdown()

        async def shut() -> None:
            self._shutdown()

        return shut()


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


NAP_S = 6.0
"""How long `Naps`' tool sleeps: longer than `SHORT_TIMEOUT_S`."""

SHORT_TIMEOUT_S = 5.0
"""A server timeout shorter than `NAP_S`: RHAPSODY's default before its `MCPServer.timeout` became None."""


async def nap(seconds: float) -> dict:
    """Sleep `seconds` seconds, then say so."""
    await asyncio.sleep(seconds)
    return {"slept": seconds}


class Naps(Echoes):
    """`Echoes` whose agents have one tool, `nap`."""

    name = "naps"

    def build(self, pop):
        return dataclasses.replace(super().build(pop), tools=[nap])


class DragonClientEngine(StubEngine):
    """An engine whose turns call `nap` once, for `NAP_S`, through Dragon's own MCP client
    (`dragon.ai.agent.tools.mcp_tool.MCPServerClient`), with the agent's server's `timeout`, or with
    `SHORT_TIMEOUT_S` when `short_timeout`. The turn's answer is the call's result."""

    def __init__(self, name: str = "agents", short_timeout: bool = False) -> None:
        super().__init__(name)
        self.short_timeout = short_timeout

    async def _steps(self, agent, prompt: str, server) -> tuple[list[dict], int]:
        from dragon.ai.agent.tools.mcp_tool import MCPServerClient

        timeout = SHORT_TIMEOUT_S if self.short_timeout else server.timeout
        client = MCPServerClient(alias=server.alias, max_retries=1, timeout=timeout)
        await client.start(server.url, server.token)
        try:
            result = await client.call_tool(f"{server.alias}__nap", {"seconds": NAP_S})
        finally:
            await client.close()
        text = result if isinstance(result, str) else json.dumps(result)  # the tool's text, or its structured content
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}], 1


def dragon_client_engine() -> DragonClientEngine:
    engine = DragonClientEngine()
    ENGINES.append(engine)
    return engine


def dragon_client_engine_short() -> DragonClientEngine:
    engine = DragonClientEngine(short_timeout=True)
    ENGINES.append(engine)
    return engine


# --- a stand-in for RHAPSODY's Dragon backends -------------------------------------------------------


class FakeDragon:
    """Stands in for RHAPSODY's Dragon backends (`autonmi.remote._dragon`), without Dragon.

    It records what the campaign starts and with what (`made`, in order), the agents' specs as they
    start (`specs`), and each backend's shutdown, in order (`shutdowns`). The agents are echo agents
    on `hosts`; each pipeline's input queue is the string `"queue of <its name>"`; Dragon's model and
    hardware configs are dataclasses of the fields the tests give, which refuse others, as Dragon's
    do, and its batching config a namespace. `chat_template_kwargs` names the parts that take a
    pipeline's chat template arguments: with `"options"`, `DragonAgentOptions` is one with that field
    too, as a RHAPSODY that passes them has, else RHAPSODY's own; with `"spec"`, Dragon's `AgentSpec`
    has that field, as a Dragon whose agents take them has. A pipeline named in `fail_pipeline` fails
    as it starts; a backend named in `fail_shutdown` raises at each shutdown, and one named in
    `cancel_shutdown` is cancelled at its first. `DragonBatchAgentBackend` is a subclass of the fake
    agent backend, so a test sees which engine started; `batch_backend=False` is a RHAPSODY without it.
    """

    def __init__(
        self,
        hosts=("node-0",),
        fail_pipeline: str | None = None,
        fail_shutdown=(),
        cancel_shutdown=(),
        chat_template_kwargs=(),
        batch_backend: bool = True,
    ) -> None:
        import asyncio
        import dataclasses
        from types import SimpleNamespace

        from rhapsody.backends.agents.dragon import DragonAgentOptions

        self.hosts = tuple(hosts)
        self.made: list = []
        self.specs: list = []
        self.shutdowns: list[str] = []
        fake = self

        class Backend:
            def __init__(self, name: str) -> None:
                self.name = name
                fake.made.append(self)

            def __await__(self):
                return self._init().__await__()

            async def _init(self):
                return self

            async def shutdown(self) -> None:
                fake.shutdowns.append(self.name)
                fake.fail(self.name)

        class Batch(Backend):
            def __init__(self, batch_kwargs=None, name="dragon") -> None:
                super().__init__(name)
                self.batch_kwargs = batch_kwargs

        class Pipeline(Backend):
            def __init__(self, model, hardware=None, batching=None, use_service=True, name="vllm") -> None:
                super().__init__(name)
                self.model, self.hardware, self.batching, self.use_service = model, hardware, batching, use_service

            async def _init(self):
                if self.name == f"pipeline-{fail_pipeline}":
                    raise RuntimeError(f"{self.name} did not start")
                return self

            def input_queue(self) -> str:
                return f"queue of {self.name}"

        class Agents(EchoAgentBackend):
            def __init__(self, name="agents", **kwargs) -> None:
                super().__init__(name)
                self.kwargs = kwargs
                fake.made.append(self)

            @classmethod
            def is_available(cls) -> bool:
                return True

            @property
            def hosts(self) -> tuple[str, ...]:
                return fake.hosts

            def __await__(self):
                async def init():
                    return self

                return init().__await__()

            async def start_agents(self, specs):
                specs = list(specs)
                fake.specs += specs
                return await super().start_agents(specs)

            async def shutdown(self) -> None:
                fake.shutdowns.append(self.name)
                await super().shutdown()
                fake.fail(self.name)

        class BatchAgents(Agents):  # RHAPSODY's DragonBatchAgentBackend
            pass

        @dataclasses.dataclass
        class ModelConfig:
            model_name: str
            hf_token: str
            tp_size: int
            use_async_streaming: bool

        @dataclasses.dataclass
        class HardwareConfig:
            num_gpus: int = -1

        @dataclasses.dataclass(frozen=True)
        class OptionsWithKwargs(DragonAgentOptions):
            chat_template_kwargs: dict | None = None

        @dataclasses.dataclass
        class AgentSpec:  # Dragon's, of which the start uses none: RHAPSODY's backend makes them
            agent_id: str

        @dataclasses.dataclass
        class AgentSpecWithKwargs(AgentSpec):
            chat_template_kwargs: dict | None = None

        def fail(name: str) -> None:
            if name in cancel_shutdown and fake.shutdowns.count(name) == 1:
                raise asyncio.CancelledError
            if name in fail_shutdown:
                raise RuntimeError(f"{name} did not shut down")

        self.fail = fail
        self.ns = SimpleNamespace(
            DragonExecutionBackend=Batch,
            DragonVllmInferenceBackend=Pipeline,
            DragonAgentBackend=Agents,
            DragonBatchAgentBackend=BatchAgents if batch_backend else None,
            DragonAgentOptions=OptionsWithKwargs if "options" in chat_template_kwargs else DragonAgentOptions,
            DragonAgentSpec=AgentSpecWithKwargs if "spec" in chat_template_kwargs else AgentSpec,
            ModelConfig=ModelConfig,
            HardwareConfig=HardwareConfig,
            BatchingConfig=SimpleNamespace,
        )

"""Two toy applications that conform: the kit's worked examples, and its checks in CI.

Agent `a<i>` doubles `wanted(i)` numbers, from `i` on, as simulations on its population's engine,
and reports their sum. Agents with an even index suspend while a simulation runs.
- `Toy` is scripted: its step asks the model how many simulations to run (the stub answers 3 or 4,
  by agent) and runs them at once (`SimulateAll`, a fan-out with a barrier).
- `ToolToy` is tool-calling: its model looks the agent's numbers up on an MCP server (`lookup`),
  calls `double` once per number, then `report`. Without lookups the agent's input lists the
  numbers, so that a model that follows it reports the sum the checks expect. Each `double`
  writes its value to the population's store, as a tensor, under the key it returns; `report` reads
  the values back by the keys the model passes on. Its stub plays that model from the messages
  alone, so that a fake model server can serve it too.

Two more toys call each other, for campaigns with calls on (`autonmi.calls`):
- `CallingToy` is scripted: agent `a<i>` calls the agents after it, `a<i+1>`, `a<i+2>`, ..., one
  call each, sending `i + k` with its k-th call. A called run doubles the number it is sent, as a
  simulation during which it suspends, and replies with the double.
- `CallingToolToy` is tool-calling: agent `a<i>`'s model asks `a<i+1>` for its number with
  `call_agent`, then reports the reply. A called run's model answers with the called agent's index.

    python -m autonmi.conformance autonmi.conformance.toy:definition --stable result
    python -m autonmi.conformance autonmi.conformance.toy:tool_definition --stable result
    python -m autonmi.conformance autonmi.conformance.toy:calling_definition --stable result
    python -m autonmi.conformance autonmi.conformance.toy:calling_tool_definition --stable result
    python -m autonmi.conformance.toy PORT     # the tool-calling toy's MCP server
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from flowgentic.fleet import Reply, ToolCall, Usage
from flowgentic.host import current_agent
from flowgentic.tools import mcp_tool, task_tool
from pydantic import BaseModel, Field

from autonmi.agent import AgentSpec, Check, PopulationContext, ToolAgent
from autonmi.calls import CallReply, called
from autonmi.mcp import free_ports, stop_servers, wait_port
from autonmi.scripted import Call, Done, Report, ScriptedAgent, Simulate, SimulateAll
from autonmi.store import awaited, open_store

__all__ = [
    "LOOKUP",
    "CallStub",
    "CallingToolToy",
    "CallingToy",
    "DoubleArgs",
    "LookupArgs",
    "ToolStub",
    "ToolToy",
    "Toy",
    "ToyStub",
    "callable_toy_id",
    "called_suspends",
    "calling_definition",
    "calling_tool_definition",
    "definition",
    "double",
    "double_into_store",
    "expected",
    "serve",
    "suspends",
    "tool_definition",
    "tool_definition_without_lookups",
    "tool_results",
    "wanted",
]


class DoubleArgs(BaseModel):  # noqa: D101 - a docstring would join the tool's schema, which the model reads
    x: float


def double(x: float) -> dict:
    """Double `x`: the toys' simulation, slow enough that an agent finds it running and suspends.

    Returns:
        `x`, its double `y`, and the id of the process that ran it.
    """
    time.sleep(0.02)
    return {"x": x, "y": 2 * x, "pid": os.getpid()}


def double_into_store(x: float, store_spec: str, key: str) -> dict:
    """Write `double`'s value to the store as a tensor, under `key`: the tool-calling toy's simulation."""
    value = double(x)
    open_store(store_spec).put_tensor(key, [value["x"], value["y"]])
    return {"key": key}


def suspends(agent_id: str, args: dict) -> bool:
    """Return whether a simulation suspends its agent: those of agents with an even index do."""
    return int(agent_id[1:]) % 2 == 0


def wanted(i: int) -> int:
    """Return how many simulations agent `a<i>` runs."""
    return 3 + i % 2


def expected(i: int) -> dict:
    """Return agent `a<i>`'s result in the scripted toy; the tool-calling toy's is its `total`."""
    k = wanted(i)
    return {"k": k, "total": sum(2 * (i + j) for j in range(k)), "order": [i + j for j in range(k)]}


# --- the scripted toy -------------------------------------------------------------------------------


class ToyStub:
    """A Flowgentic transport: answers how many simulations to run, by the agent it is called for."""

    model = "toy-stub"

    async def complete(self, messages, tools=None, **kwargs):
        """Answer how many simulations the calling agent runs, as `wanted` gives it."""
        agent = current_agent()
        if agent is None:
            raise RuntimeError("the stub was called outside an agent")
        return Reply(content=str(wanted(int(agent[1:]))), usage=Usage(prompt_tokens=8, completion_tokens=1))


class Toy:
    """The scripted toy's agent definition."""

    name = "toy"

    def __init__(self, agents: int) -> None:
        self.knobs = {"agents": agents}

    def agents(self):
        """Yield agent `a<i>`, with the input `{"i": i}`, for each of the knobs' agents."""
        for i in range(self.knobs["agents"]):
            yield AgentSpec(f"a{i}", {"i": i})

    def stub(self, replica: int) -> ToyStub:
        """Return the scripted toy's stub."""
        return ToyStub()

    def services(self, run_dir: Path, servers: int = 1):
        """Start no MCP servers: the scripted toy has none."""
        return [], []

    def build(self, pop: PopulationContext):
        """Return the population's scripted agent; its results and completed tasks go in `pop.state`."""
        results = pop.state.setdefault("results", {})
        completed = pop.state.setdefault("completed", Counter())  # the agents' tasks that completed

        def on_task(record) -> None:
            if record.ok:
                completed[record.info.agent_id] += 1

        tool = task_tool(double, name="double", args_schema=DoubleArgs, suspend=suspends)
        question = [{"role": "user", "content": "How many simulations?"}]

        async def step(s: dict, event, ask):
            if s["phase"] == "start":
                k = int(await ask(question))
                calls = tuple(Simulate({"x": s["i"] + j}, call_id=f"c{j}") for j in range(k))
                return {**s, "phase": "sum", "k": k}, SimulateAll(calls)
            if s["phase"] == "sum":
                result = {"k": s["k"], "total": sum(v["y"] for v in event), "order": [v["x"] for v in event]}
                return {**s, "phase": "done", "result": result}, Report(result)
            return s, Done(s["result"])

        return ScriptedAgent(
            start=lambda agent_id, spec: {"phase": "start", "i": spec["i"]},
            step=step,
            simulate=tool,
            report=lambda agent_id, result: results.__setitem__(agent_id, result),
            model_calls_limit=1,
            on_task=on_task,
        )

    def rows(self, pop: PopulationContext) -> list[dict]:
        """Return a row per agent of the population: `agent_id`, `finished`, `simulations` and `result`."""
        results = pop.state.get("results", {})
        completed = pop.state.get("completed", {})
        return [
            {
                "agent_id": a,
                "finished": a in results,
                "simulations": completed.get(a, 0),
                "result": results.get(a),
            }
            for a in pop.agent_ids
        ]

    def verify(self, rows: list[dict], store) -> list[Check]:
        """Check that every agent's result is the one `expected` gives."""
        wrong = [r["agent_id"] for r in rows if r["result"] != expected(int(r["agent_id"][1:]))]
        return [Check("every_sum_is_right", not wrong, {"wrong": wrong[:10]}, len(wrong))]


# --- the tool-calling toy ---------------------------------------------------------------------------


class LookupArgs(BaseModel):  # noqa: D101 - a docstring would join the tool's schema, which the model reads
    agent: str = Field(description="the agent's id, such as a7")


LOOKUP = mcp_tool("lookup", description="Look up an agent's numbers.", args_schema=LookupArgs, idempotent=True)
_AGENT = re.compile(r"agent (a\d+)")


def tool_results(messages: list[dict]) -> list[tuple[str, dict]]:
    """Return every tool result of a conversation, in order, as (the tool's name, its value).

    A result that is not JSON, such as a tool's error, raises: the stub then fails its agent's call.
    """
    names: dict[str, str] = {}
    out = []
    for m in messages:
        if m.get("role") == "assistant":
            for call in m.get("tool_calls") or ():
                names[call["id"]] = call["function"]["name"]
        elif m.get("role") == "tool":
            out.append((names[m["tool_call_id"]], json.loads(m["content"])))
    return out


class ToolStub:
    """A Flowgentic transport that plays the tool-calling toy's model.

    It calls `lookup` when it is offered, `double` once per number, `report`, then answers with no
    tool call.
    """

    model = "tool-toy-stub"

    def next_call(self, messages: list[dict], tools: list[dict] | None) -> tuple[str, dict] | None:
        """Return the next tool call, as its name and arguments; None once the agent has reported."""
        agent = _AGENT.findall(next(m["content"] for m in messages if m.get("role") == "user"))[0]
        results = tool_results(messages)
        called = [name for name, _ in results]
        if "report" in called:
            return None
        if "lookup" not in called and "lookup" in {t["function"]["name"] for t in tools or ()}:
            return "lookup", {"agent": agent}
        i = int(agent[1:])
        numbers = next((v["numbers"] for name, v in results if name == "lookup"), range(i, i + wanted(i)))
        keys = [v["key"] for name, v in results if name == "double"]
        if len(keys) < len(numbers):
            return "double", {"x": numbers[len(keys)]}
        return "report", {"keys": keys}

    async def complete(self, messages, tools=None, **kwargs) -> Reply:
        """Answer with the next tool call, or with no tool call once the agent has reported."""
        call = self.next_call(list(messages), tools)
        calls = () if call is None else (ToolCall(id=f"call-{len(messages)}", name=call[0], args=call[1]),)
        return Reply(
            content="" if calls else "Reported.",
            tool_calls=calls,
            usage=Usage(prompt_tokens=8 * len(messages), completion_tokens=8),
            finish_reason="tool_calls" if calls else "stop",
            model=self.model,
        )


class ToolToy(Toy):
    """The tool-calling toy's agent definition: the scripted toy's rows, with the model choosing each step.

    `lookups`: whether its agents look their numbers up, on MCP servers that `services` starts.
    """

    name = "tool-toy"

    def __init__(self, agents: int, lookups: bool = True) -> None:
        self.knobs = {"agents": agents, "lookups": lookups}

    def agents(self):
        """Yield agent `a<i>`, whose input asks for the sum of the doubles of its numbers.

        The input lists the `wanted(i)` numbers, or with lookups says that `lookup` gives them.
        """
        for i in range(self.knobs["agents"]):
            numbers = [str(i + j) for j in range(wanted(i))]
            listed = "`lookup` gives them" if self.knobs["lookups"] else f"{', '.join(numbers[:-1])} and {numbers[-1]}"
            yield AgentSpec(f"a{i}", f"You are agent a{i}. Your numbers: {listed}. Report the sum of their doubles.")

    def stub(self, replica: int) -> ToolStub:
        """Return the tool-calling toy's stub."""
        return ToolStub()

    def services(self, run_dir: Path, servers: int = 1) -> tuple[list, list[str]]:
        """Start `servers` MCP servers on 127.0.0.1, with lookups; none without.

        Each logs to `mcp-server-<i>.log` in `run_dir`. Returns their processes and URLs, once all listen.
        """
        if not self.knobs["lookups"]:
            return [], []
        run_dir.mkdir(parents=True, exist_ok=True)
        procs: list[subprocess.Popen] = []
        ports = free_ports(servers)
        try:
            for i, port in enumerate(ports):
                with open(run_dir / f"mcp-server-{i}.log", "w") as log:
                    command = [sys.executable, "-m", "autonmi.conformance.toy", str(port)]
                    procs.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            for port in ports:
                wait_port(port, 60)
        except BaseException:
            stop_servers(procs)
            raise
        return procs, [f"http://127.0.0.1:{port}/mcp" for port in ports]

    def build(self, pop: PopulationContext) -> ToolAgent:
        """Return the population's tool-calling agent: its tools are `double`, `report`, and `lookup` with lookups."""
        results = pop.state.setdefault("results", {})
        completed = pop.state.setdefault("completed", Counter())

        def on_task(record) -> None:
            if record.ok:
                completed[record.info.agent_id] += 1

        def prepare(agent_id: str, call_id: str, args: dict) -> dict:
            return {"x": args["x"], "store_spec": pop.store_spec, "key": f"double/{agent_id}/{call_id}"}

        async def report(keys: list[str]) -> dict:
            """Report the sum of the doubles that `double` wrote under these keys."""
            # an async tool runs on the population's event loop: it awaits the store, off the loop
            agent = current_agent()
            values = await asyncio.gather(*(awaited(pop.store, "get_tensor", k) for k in keys))
            total = sum(float(v[1]) for v in values)
            results[agent] = total
            await awaited(pop.store, "put", f"report/{agent}", total)
            return {"total": total}

        double_tool = task_tool(
            double_into_store,
            name="double",
            description="Double a number.",
            args_schema=DoubleArgs,
            prepare=prepare,
            suspend=suspends,
        )
        tools = [double_tool, report]
        if self.knobs["lookups"]:
            tools.insert(0, LOOKUP)
        return ToolAgent(
            system_prompt="Call `double` once for each of your numbers, all in one reply; each call returns a "
            "key. Then call `report` once, with every key, and stop.",
            tools=tools,
            max_model_calls=10,
            on_task=on_task,
            # a model can end on a reply whose tool calls its server could not parse
            nudge=lambda agent_id: None if agent_id in results else "You have not reported. Go on.",
        )

    def verify(self, rows: list[dict], store) -> list[Check]:
        """Check that every agent put in the store the sum that `expected` gives."""

        def right(agent_id: str) -> bool:
            return store.get(f"report/{agent_id}", None) == expected(int(agent_id[1:]))["total"]

        wrong = [r["agent_id"] for r in rows if not right(r["agent_id"])]
        return [Check("every_sum_is_right", not wrong, {"wrong": wrong[:10]}, len(wrong))]


# --- the toys that call each other -------------------------------------------------------------------


def callable_toy_id(agent_id: str, agents: int) -> bool:
    """Return whether `agent_id` is one of the toys' agents, `a<i>` with i below `agents`."""
    m = re.fullmatch(r"a(\d+)", agent_id)
    return m is not None and int(m.group(1)) < agents


def called_suspends(agent_id: str, args: dict) -> bool:
    """Return whether a simulation suspends its agent: a called run's do."""
    return called(agent_id) is not None


class CallingToy(Toy):
    """The scripted toy whose agents call each other: `a<i>` calls `a<i+1>`, ..., `a<i+calls>`.

    Its k-th call sends `i + k`; the called run doubles it as a simulation and replies with the
    double. An agent's result is its replies' texts, in order. `calls` is the knob.
    """

    name = "calling-toy"

    def __init__(self, agents: int, calls: int = 1) -> None:
        self.knobs = {"agents": agents, "calls": calls}

    def can_be_called(self, agent_id: str) -> bool:
        """Accept the toy's own agents' ids."""
        return callable_toy_id(agent_id, self.knobs["agents"])

    def expected(self, i: int) -> list[str]:
        """Return agent `a<i>`'s result: the replies it should get."""
        return [str(2 * (i + k)) for k in range(self.knobs["calls"])]

    def build(self, pop: PopulationContext):
        """Return the population's scripted agent, which calls, or answers a call."""
        results = pop.state.setdefault("results", {})
        completed = pop.state.setdefault("completed", Counter())
        n, calls = self.knobs["agents"], self.knobs["calls"]

        def on_task(record) -> None:
            if record.ok:
                completed[record.info.agent_id] += 1

        def start(agent_id: str, spec) -> dict:
            if called(agent_id) is not None:  # a called run: the message is the number to double
                return {"phase": "answer", "x": int(spec)}
            return {"phase": "call", "i": spec["i"], "k": 0, "replies": []}

        def step(s: dict, event):
            if s["phase"] == "answer":
                return {**s, "phase": "answered"}, Simulate({"x": s["x"]}, call_id="c0")
            if s["phase"] == "answered":
                return s, Done(str(int(event["y"])))
            if s["phase"] == "reported":
                return s, Done(s["replies"])
            replies = s["replies"] + (
                [event.text or f"{event.outcome}: {event.why}"] if isinstance(event, CallReply) else []
            )
            k = s["k"]
            if k < calls:
                target = f"a{(s['i'] + k + 1) % n}"
                return {**s, "k": k + 1, "replies": replies}, Call(target, str(s["i"] + k), call_id=f"c{k}")
            return {**s, "phase": "reported", "replies": replies}, Report(replies)

        return ScriptedAgent(
            start=start,
            step=step,
            simulate=task_tool(double, name="double", args_schema=DoubleArgs, suspend=called_suspends),
            report=lambda agent_id, result: results.__setitem__(agent_id, result),
            model_calls_limit=0,
            on_task=on_task,
        )

    def verify(self, rows: list[dict], store) -> list[Check]:
        """Check that every agent got the replies `expected` gives."""
        wrong = [r["agent_id"] for r in rows if r["result"] != self.expected(int(r["agent_id"][1:]))]
        return [Check("every_reply_is_right", not wrong, {"wrong": wrong[:10]}, len(wrong))]


class CallStub:
    """A Flowgentic transport that plays `CallingToolToy`'s model, from the agent and its messages alone.

    For agent `a<i>` it calls `call_agent` to ask `a<i+1>` for its number, then `report`s the reply,
    then answers with no tool call. For a called run of `a<j>`, it answers `j`.
    """

    model = "call-toy-stub"

    def __init__(self, agents: int) -> None:
        self.agents = agents

    async def complete(self, messages, tools=None, **kwargs) -> Reply:
        """Answer with the next tool call, or with no tool call once the agent has reported."""
        agent = current_agent()
        if agent is None:
            raise RuntimeError("the stub was called outside an agent")
        usage = Usage(prompt_tokens=8 * len(messages), completion_tokens=8)
        callee = called(agent)
        if callee is not None:
            return Reply(content=callee[1:], usage=usage, finish_reason="stop", model=self.model)
        names = {c["id"]: c["function"]["name"] for m in messages for c in m.get("tool_calls") or ()}
        results = {names[m["tool_call_id"]]: m["content"] for m in messages if m.get("role") == "tool"}
        if "call_agent" not in results:
            target = f"a{(int(agent[1:]) + 1) % self.agents}"
            call = ToolCall(id="c0", name="call_agent", args={"agent_id": target, "message": "Your number?"})
        elif "report" not in results:
            reply = results["call_agent"]
            call = ToolCall(id="c1", name="report", args={"value": int(reply) if reply.isdigit() else -1})
        else:
            return Reply(content="Reported.", usage=usage, finish_reason="stop", model=self.model)
        return Reply(content="", tool_calls=(call,), usage=usage, finish_reason="tool_calls", model=self.model)


class CallingToolToy(Toy):
    """The tool-calling toy whose agents call each other: `a<i>` asks `a<i+1>` for its number."""

    name = "calling-tool-toy"

    def can_be_called(self, agent_id: str) -> bool:
        """Accept the toy's own agents' ids."""
        return callable_toy_id(agent_id, self.knobs["agents"])

    def agents(self):
        """Yield agent `a<i>`, whose input asks it to ask the next agent for its number."""
        for i in range(self.knobs["agents"]):
            yield AgentSpec(f"a{i}", f"You are agent a{i}. Ask the next agent for its number, then report it.")

    def stub(self, replica: int) -> CallStub:
        """Return the stub that plays the toy's model."""
        return CallStub(self.knobs["agents"])

    def build(self, pop: PopulationContext) -> ToolAgent:
        """Return the population's tool-calling agent: its tools are `call_agent` and `report`."""
        results = pop.state.setdefault("results", {})

        async def report(value: int) -> dict:
            """Report the number the next agent replied."""
            results[current_agent()] = value
            return {"reported": value}

        return ToolAgent(
            system_prompt="Ask the next agent for its number with `call_agent`, then report it with `report`.",
            tools=[pop.call_tool(), report],
            max_model_calls=5,
        )

    def rows(self, pop: PopulationContext) -> list[dict]:
        """Return a row per agent of the population: `agent_id`, `finished` and `result`."""
        results = pop.state.get("results", {})
        return [{"agent_id": a, "finished": a in results, "result": results.get(a)} for a in pop.agent_ids]

    def verify(self, rows: list[dict], store) -> list[Check]:
        """Check that every agent reported the next agent's index."""
        n = self.knobs["agents"]
        wrong = [r["agent_id"] for r in rows if r["result"] != (int(r["agent_id"][1:]) + 1) % n]
        return [Check("every_reply_is_right", not wrong, {"wrong": wrong[:10]}, len(wrong))]


def serve(port: int) -> None:
    """Serve the tool-calling toy's `lookup` over MCP's Streamable HTTP, on 127.0.0.1:`port`."""
    import uvicorn
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("autonmi-toy", log_level="WARNING")

    @server.tool()
    async def lookup(agent: str) -> dict:
        """Return an agent's numbers."""
        i = int(agent.removeprefix("a"))
        return {"numbers": list(range(i, i + wanted(i)))}

    # Stateless, with JSON replies: any client of a tool service's pool can send any call. The
    # keep-alive outlasts uvicorn's 5 s, at which the server can close a connection a client reuses.
    app = server.streamable_http_app(stateless_http=True, json_response=True, host="127.0.0.1")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", timeout_keep_alive=600)


# --- the kit's factories ------------------------------------------------------------------------------


def definition(agents: int, run_dir: Path) -> Toy:
    """Return the scripted toy for `agents` agents."""
    return Toy(agents)


def tool_definition(agents: int, run_dir: Path) -> ToolToy:
    """Return the tool-calling toy for `agents` agents, with its MCP servers."""
    return ToolToy(agents)


def tool_definition_without_lookups(agents: int, run_dir: Path) -> ToolToy:
    """Return the tool-calling toy without lookups: no MCP server, so no tool service."""
    return ToolToy(agents, lookups=False)


def calling_definition(agents: int, run_dir: Path) -> CallingToy:
    """Return the scripted toy whose agents call each other, two calls each."""
    return CallingToy(agents, calls=2)


def calling_tool_definition(agents: int, run_dir: Path) -> CallingToolToy:
    """Return the tool-calling toy whose agents call each other."""
    return CallingToolToy(agents)


if __name__ == "__main__":
    serve(int(sys.argv[1]))

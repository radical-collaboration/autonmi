"""Calls between a campaign's agents, over a2a-hpc: an agent sends another a message and waits for its reply.

With `CampaignConfig.calls` set, every population both makes calls and answers them:

- Each population runs an a2a-hpc endpoint, which answers calls on a host of their own: the
  serving host, with `Calls.serving` slots, beside the host that runs the population's agents. A
  called run never waits behind the population's agents.
- A called run is a fresh run of the population's agent, under its own id (`called` reads it), with
  `definition.called_input(agent_id, message)` as its input. a2a-hpc's hash of the id names the
  population that answers it.
- Each population makes its agents' calls through one a2a-hpc client. The caller waits in place
  for the reply: a tool-calling agent through `PopulationContext.call_tool`, a scripted agent with
  `autonmi.scripted.Call`. Every call ends in a reply, a failure or a refusal, and is recorded.
- Calls go one level deep: a called run's own calls are refused.

The campaign meets its populations through the store: each population puts its endpoint under
`calls/ready/p<index>`; the campaign puts the endpoint table under `calls/table` once all are in;
each population puts `calls/done/p<index>` when its agents have ended, and answers calls until the
campaign puts `calls/stop`, once every population is done.

a2a-hpc is not a dependency of AUTONMI's package: install it where calls are on. AUTONMI imports it
only then, from its stable API, `a2a_hpc.api`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shutil
import socket
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from flowgentic.host import Agent, AgentState, activity, current_agent
from pydantic import BaseModel, Field

from autonmi.agent import Check
from autonmi.store import awaited

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from flowgentic.host import AgentHost

__all__ = ["CALL_CHECKS", "CALL_OUTCOMES", "CallReply", "Calls", "called", "checks", "records"]

READY = "calls/ready/p{:03d}"
DONE = "calls/done/p{:03d}"
TABLE = "calls/table"
STOP = "calls/stop"

A2A_HPC = "0.1."
"""The a2a-hpc minor version AUTONMI is tested with: its stable API's version."""

CALL_OUTCOMES: tuple[str, ...] = ("reply", "failed", "refused")
"""How a call ends: a reply (the called run ended done); a failure (it failed or was cancelled, the
deadline passed, the endpoint was lost, or the caller was cancelled); or a refusal (it never ran:
an id that cannot be called, a busy endpoint until the deadline, or a call from a called run)."""

_CALLED = re.compile(r"^(.*)@[0-9a-f]{32}$")

CALL_CHECKS: tuple[str, ...] = ("every_call_ended", "calls_made_match_calls_served", "every_called_run_has_a_row")
"""The campaign's checks of a run's calls (`checks`), beside its other checks when calls are on."""


@dataclass
class Calls:
    """How a campaign's agents call each other (`CampaignConfig.calls`).

    Attributes:
        serving: Called runs live at once in each population: the serving host's `max_live_agents`.
        max_waiting: Called runs waiting for a slot in each population, after which a new call is
            refused as busy and its caller's client tries again until the call's deadline. None:
            `serving`.
        deadline_s: A call's deadline, in seconds, when its tool or action gives none.
        tls: TLS between the populations, with a certificate authority minted for the run.
        token: A token minted for the run, which every call carries.
        ready_timeout_s: Seconds the campaign waits for every population's endpoint, after which
            the run fails as when a population fails.
        a2a: a2a-hpc's own settings, by section (`"endpoint"`, `"client"`), for tuning; a2a-hpc
            checks them. AUTONMI sets the endpoint's name, address and port, and the client's
            address.
    """

    serving: int = 64
    max_waiting: int | None = None
    deadline_s: float = 60.0
    tls: bool = True
    token: bool = True
    ready_timeout_s: float = 300.0
    a2a: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.serving < 1:
            raise ValueError(f"serving is {self.serving}: at least one called run at a time")
        if self.max_waiting is not None and self.max_waiting < 0:
            raise ValueError(f"max_waiting is {self.max_waiting}: None or at least 0")


@dataclass(frozen=True)
class CallReply:
    """How a call ended, as its caller reads it.

    Attributes:
        outcome: `"reply"`, `"failed"` or `"refused"` (`CALL_OUTCOMES`).
        text: The reply's text; empty unless the outcome is a reply.
        why: Why there is no reply; empty for a reply.
    """

    outcome: Literal["reply", "failed", "refused"]
    text: str = ""
    why: str = ""


def called(run_id: str) -> str | None:
    """Return the id that was called, for a called run's id; None for any other run's id."""
    m = _CALLED.match(run_id)
    return m.group(1) if m else None


def require_a2a_hpc() -> None:
    """Raise `ImportError`, saying how to install it, unless a supported a2a-hpc is installed."""
    try:
        found = version("a2a-hpc")
        import a2a_hpc.api  # noqa: F401 - its stable API, from a2a-hpc 0.1 with a2a_hpc.api
    except (PackageNotFoundError, ImportError) as exc:
        raise ImportError(
            f"calls between agents need a2a-hpc {A2A_HPC}x with its stable API (a2a_hpc.api): install it "
            "from its repository, at the commit requirements-calls.txt pins"
        ) from exc
    if not found.startswith(A2A_HPC):
        raise ImportError(f"calls between agents need a2a-hpc {A2A_HPC}x, not {found}")


def material_dir(run_dir: Path) -> Path:
    """Where the run's TLS and token material is, while its populations run."""
    return Path(run_dir) / "calls" / "sec"


def mint(run_dir: Path, calls: Calls) -> None:
    """Make the run's TLS and token material, once, before any population starts."""
    if calls.tls or calls.token:
        from a2a_hpc.api import mint as a2a_mint

        a2a_mint(material_dir(run_dir))


def remove_material(run_dir: Path) -> None:
    """Delete the run's TLS and token material, its certificate authority's key among it, once no population runs."""
    shutil.rmtree(material_dir(run_dir).parent, ignore_errors=True)  # nothing else is under calls/


async def coordinate(store: Any, populations: int, calls: Calls) -> dict:
    """Publish the endpoint table once every population is ready, and stop them once every one is done.

    Runs in the campaign's process, beside the populations, until it puts `calls/stop`.

    Returns:
        The endpoints, in population order; when the table was put; when each population said its
        agents had ended, by its own clock; and when the stop was put.

    Raises:
        TimeoutError: Some populations put no endpoint within `calls.ready_timeout_s`.
    """
    entries = await _gather(store, READY, populations, poll_s=0.1, timeout_s=calls.ready_timeout_s)
    await awaited(store, "put", TABLE, [{"name": e["name"], "http": e["http"]} for e in entries])
    t_table = time.time()
    done = await _gather(store, DONE, populations, poll_s=0.25)
    await awaited(store, "put", STOP, time.time())
    return {"endpoints": entries, "t_table": t_table, "done": done, "t_stop": time.time()}


async def _gather(store: Any, key: str, n: int, *, poll_s: float, timeout_s: float | None = None) -> list:
    """Wait until the store holds `key.format(i)` for every i below n, getting only the keys still missing."""
    got: dict[int, Any] = {}
    end = None if timeout_s is None else time.monotonic() + timeout_s
    while True:
        for i in range(n):
            if i not in got:
                value = await awaited(store, "get", key.format(i), None)
                if value is not None:
                    got[i] = value
        if len(got) == n:
            return [got[i] for i in range(n)]
        if end is not None and time.monotonic() > end:
            missing = [f"p{i:03d}" for i in range(n) if i not in got]
            raise TimeoutError(
                f"{len(missing)} of {n} populations put no {key.format(0)!r} key in {timeout_s} s: {missing[:10]}"
            )
        await asyncio.sleep(poll_s)


async def _wait_for(store: Any, key: str, poll_s: float) -> Any:
    """Wait until the store holds `key`, and return its value."""
    while (value := await awaited(store, "get", key, None)) is None:  # noqa: ASYNC110 - a key another process puts
        await asyncio.sleep(poll_s)
    return value


# --- making calls --------------------------------------------------------------------------------


class _CallArgs(BaseModel):  # a docstring would join the tool's schema, which the model reads
    agent_id: str = Field(description="The id of the agent to call.")
    message: str = Field(description="The message to send it.")


class Caller:
    """A population's calls: its client, once the table is in, and a record of every call made.

    Args:
        definition: The application, whose `can_be_called` says which ids may be called.
        calls: The campaign's settings for calls.
    """

    def __init__(self, definition: Any, calls: Calls) -> None:
        self.can_be_called: Callable[[str], bool] = definition.can_be_called
        self.calls = calls
        self.client: Any = None  # set before any agent starts
        self.placement: Any = None  # the client's: which population answers an id
        self.started = 0
        self.records: list[dict] = []

    async def call(
        self, caller: str, agent_id: str, message: str, call_id: str, deadline_s: float | None = None
    ) -> CallReply:
        """Send `message` to `agent_id` for the run `caller`, wait for the reply, and record the call.

        Its message id is `<caller>#<call_id>`, which the called run's row carries. A call that
        cannot be sent is refused without a round trip: from a called run, or to an id that
        `can_be_called` refuses. A cancelled call is recorded as failed, and the cancellation goes on.
        """
        from a2a.types import TaskState
        from a2a_hpc.api import EndpointBusy, EndpointLost

        self.started += 1
        record = {"caller": caller, "callee": agent_id, "message_id": f"{caller}#{call_id}", "t_sent": time.time()}
        reply = CallReply("failed", why="the caller was cancelled")
        try:
            if called(caller) is not None:
                reply = CallReply("refused", why="a called agent cannot call: calls go one level deep")
            elif not self.can_be_called(agent_id):
                reply = CallReply("refused", why=f"{agent_id!r} cannot be called")
            else:
                try:
                    record["endpoint"] = self.placement.entry_for(agent_id).name
                    with activity(AgentState.TOOL_WAIT):
                        task = await self.client.call(
                            agent_id,
                            message,
                            deadline_s=deadline_s or self.calls.deadline_s,
                            message_id=record["message_id"],
                        )
                except EndpointBusy:
                    reply = CallReply("refused", why="the agent's endpoint stayed busy until the deadline")
                except TimeoutError:
                    reply = CallReply("failed", why="no reply before the deadline")
                except EndpointLost as exc:
                    reply = CallReply("failed", why=f"the agent's endpoint was lost: {exc}"[:500])
                except Exception as exc:  # noqa: BLE001 - a2a-sdk's A2AError (the endpoint refused the message), or other: the caller reads it
                    reply = CallReply("failed", why=f"{type(exc).__name__}: {exc}"[:500])
                else:
                    record["task_id"] = task.id
                    reply = _reply(task, TaskState)
        finally:
            self.records.append({**record, "t_end": time.time(), "outcome": reply.outcome, "why": reply.why})
        return reply

    def tool(
        self, name: str = "call_agent", description: str | None = None, deadline_s: float | None = None
    ) -> _CallTool:
        """Return an inline tool for a tool-calling agent: `name(agent_id, message)`, which returns the reply."""
        return _CallTool(self, name, description, deadline_s)


class _CallTool:
    """A Flowgentic inline tool that calls another agent; its message id is the model's tool call's id."""

    args_schema = _CallArgs
    takes_call_id = True

    def __init__(self, caller: Caller, name: str, description: str | None, deadline_s: float | None) -> None:
        self.caller = caller
        self.name = name
        self.description = description or (
            "Send a message to another agent by its id and return its reply, or why there is none."
        )
        self.deadline_s = deadline_s

    async def __call__(self, agent_id: str, message: str, _call_id: str) -> str:
        reply = await self.caller.call(str(current_agent()), agent_id, message, _call_id, self.deadline_s)
        return reply.text if reply.outcome == "reply" else f"calling {agent_id}: {reply.outcome}: {reply.why}"


def _reply(task: Any, states: Any) -> CallReply:
    """Return a finished A2A task's reply: its text, or why it has none."""
    state = task.status.state
    if state == states.TASK_STATE_COMPLETED:
        return CallReply("reply", text="\n".join(p.text for a in task.artifacts for p in a.parts if p.HasField("text")))
    why = (
        "".join(p.text for p in task.status.message.parts if p.HasField("text"))
        if task.status.HasField("message")
        else ""
    )
    name = states.Name(state).removeprefix("TASK_STATE_").lower()
    return CallReply(
        "refused" if state == states.TASK_STATE_REJECTED else "failed", why=f"{name}: {why}" if why else name
    )


# --- answering calls -----------------------------------------------------------------------------


class CalledAgents:
    """The agents a population's endpoint serves (a2a-hpc's `Agents` and `LocalAgent` seam), on `host`.

    Each call to an id `can_be_called` accepts becomes a run of `host`, a started Flowgentic
    `AgentHost` that the population owns. A call whose deadline has passed never runs; a run still
    going at its caller's deadline is cancelled. Once `max_waiting` runs wait for a slot, its
    `pressure` has the endpoint refuse new calls as busy, which their callers' clients send again
    after a backoff, until their deadlines. `rows` gets one entry per run, however it ended.
    """

    owns_collector = True  # the hosts tune the process's collector: the endpoint leaves it alone

    def __init__(
        self,
        host: AgentHost,
        can_be_called: Callable[[str], bool],
        called_input: Callable[[str, str], Any],
        max_waiting: int,
    ) -> None:
        self.host = host
        self.can_be_called = can_be_called
        self.called_input = called_input
        self.max_waiting = max_waiting
        self.in_flight = 0  # runs submitted and not ended: live, or waiting for a slot
        self.rows: list[dict] = []
        self.counts = {"runs": 0, "expired": 0}

    def pressure(self) -> float:
        """Return the share of new calls the endpoint refuses as busy: all once `max_waiting` runs wait."""
        return 1.0 if self.in_flight - self.host.max_live_agents >= self.max_waiting else 0.0

    def _ended(self, _future: asyncio.Future) -> None:
        self.in_flight -= 1

    def get(self, agent_id: str) -> CalledAgents | None:
        return self if self.can_be_called(agent_id) else None

    async def stop(self) -> dict:
        """Return what the endpoint served, for its summary's `agents`; the population stops the host itself."""
        return dict(self.counts)

    async def handle(self, request: Any, updater: Any) -> None:
        from a2a.helpers.proto_helpers import new_text_message, new_text_part

        loop = asyncio.get_running_loop()

        def say(text: str) -> Any:
            return new_text_message(text, context_id=request.context_id, task_id=request.task_id)

        if request.deadline is not None and request.deadline <= loop.time():
            self.counts["expired"] += 1
            await updater.failed(say("the caller's deadline passed before the call started"))
            return
        run_id = f"{request.agent_id}@{uuid.uuid4().hex}"
        text = "\n".join(p.text for p in request.message.parts if p.HasField("text"))
        future = self.host.submit(Agent(run_id, self.called_input(request.agent_id, text)))
        self.counts["runs"] += 1
        self.in_flight += 1
        future.add_done_callback(self._ended)
        row: dict[str, Any] = {
            "run_id": run_id,
            "agent_id": request.agent_id,
            "message_id": request.message.message_id,
            "task_id": request.task_id,
        }
        expired = False

        def expire() -> None:
            nonlocal expired
            if not future.done():
                expired = True
                self.counts["expired"] += 1
                future.cancel()  # a waiting run never starts; a live one is cancelled

        timer = loop.call_at(request.deadline, expire) if request.deadline is not None else None
        try:
            result, output = await future  # cancelling the handler (A2A's CancelTask) cancels the run
        except asyncio.CancelledError:
            why = "the caller's deadline passed" if expired else "cancelled"
            self.rows.append(
                {**row, "status": "cancelled", "error": why, "t_start": None, "t_end": time.time(), "suspensions": 0}
            )
            task = asyncio.current_task()
            if expired and not (task is not None and task.cancelling()):
                await updater.failed(say("the caller's deadline passed before the agent finished"))
                return
            raise
        finally:
            if timer is not None:
                timer.cancel()
        self.rows.append(
            {
                **row,
                "status": result.status,
                "error": result.error,
                "t_start": result.t_start,
                "t_end": result.t_end,
                "suspensions": result.suspensions,
            }
        )
        if result.status == "done":
            await updater.add_artifact([new_text_part(reply_text(output))], name="reply")
            await updater.complete()
        else:
            await updater.failed(say(f"the agent ended {result.status}: {result.error}"[:2000]))


def reply_text(output: Any) -> str:
    """Return a finished run's reply as text, from what its runner returned.

    For Flowgentic's `LoopRunner`, the structured answer as JSON, or else the last message's
    content; for a scripted agent, `Done`'s output, as text when it is not a string.
    """
    messages = getattr(output, "messages", None)
    if messages is not None:
        answer = getattr(output, "structured_response", None)
        if answer is not None:
            return answer.model_dump_json() if isinstance(answer, BaseModel) else json.dumps(answer, default=str)
        content = messages[-1].get("content") if messages else None
        return content if isinstance(content, str) else json.dumps(content, default=str)
    return output if isinstance(output, str) else json.dumps(output, default=str)


# --- a population's endpoint and client ---------------------------------------------------------


@dataclass
class PopulationCalls:
    """A population's end of the calls, while `serve` runs: what `linger` and the stats read."""

    index: int
    store: Any
    served: CalledAgents
    caller: Caller
    endpoint: dict = field(default_factory=dict)
    times: dict = field(default_factory=dict)
    summary: dict | None = None
    report: Any = None
    client: dict = field(default_factory=dict)

    async def linger(self) -> None:
        """Say that the population's agents have ended, and answer calls until every population's have."""
        self.times["agents_done"] = time.time()
        await awaited(self.store, "put", DONE.format(self.index), time.time())
        await _wait_for(self.store, STOP, poll_s=0.25)
        self.times["stop"] = time.time()

    def stats(self) -> dict:
        """Return the `calls` section of the population's stats."""
        t0 = self.times.get("start", 0.0)
        report = self.report
        return {
            "endpoint": self.endpoint,
            "served": dict(self.served.counts),
            "serving_host": None
            if report is None
            else {
                "outcomes": report.outcomes,
                "errors": report.errors,
                "states": report.states,
                "loop_lag": report.loop_lag,
            },
            "endpoint_summary": self.summary,
            "client": self.client,
            "made": {"started": self.caller.started, "recorded": len(self.caller.records)},
            "times": {k: round(v - t0, 3) for k, v in self.times.items()},
        }


@contextlib.asynccontextmanager
async def serve(
    index: int, run_dir: Path, store: Any, host: AgentHost, definition: Any, caller: Caller
) -> AsyncIterator[PopulationCalls]:
    """Answer calls on `host` behind an a2a-hpc endpoint, and make the population's calls, while in the block.

    In order: start `host`; start the endpoint and put it under `calls/ready/p<index>`; wait for the
    campaign's table; open the client and give it to `caller`. On the way out, whatever happened:
    close the client, stop the endpoint (which cancels the calls still running), then stop `host`.
    The block calls `PopulationCalls.linger` once its agents have ended.
    """
    from a2a_hpc.api import AgentClient, ClientSecurity, Endpoint, Entry, HashPlacement, Table

    calls = caller.calls
    settings = _settings(index, run_dir, calls)
    max_waiting = calls.serving if calls.max_waiting is None else calls.max_waiting
    agents = CalledAgents(host, definition.can_be_called, _called_input(definition), max_waiting)
    serving = PopulationCalls(index, store, agents, caller)
    serving.times["start"] = time.time()
    await host.start()  # before the endpoint: a call can come as soon as it serves
    try:
        endpoint = Endpoint(settings, agents=serving.served)
        await endpoint.start()
        try:
            serving.endpoint = {
                "name": settings.endpoint.name,
                "http": endpoint.http_url,
                "node": socket.gethostname(),
            }
            serving.times["endpoint_up"] = time.time()
            await awaited(store, "put", READY.format(index), serving.endpoint)
            table = await _wait_for(store, TABLE, poll_s=0.1)
            serving.times["table"] = time.time()
            security = ClientSecurity.from_settings(
                settings.security.tls,
                settings.security.jwt,
                settings.security.material_dir,
                subject=settings.endpoint.name,
            )
            entries = Table(Entry(**e) for e in table)
            placement = HashPlacement(entries)  # the client's own default, kept to record each call's endpoint
            client = AgentClient(entries, settings.client, security, placement=placement)
            await client.start()
            try:
                caller.client, caller.placement = client, placement
                yield serving
            finally:
                # not in a2a_hpc.api: counters of the client's own, for the population's stats
                serving.client = {
                    k: getattr(client, k, None)
                    for k in ("sent", "resubmitted", "busy_retries", "busy_ended", "push_rescued", "connect_retries")
                }
                caller.client = caller.placement = None
                await client.close()
        finally:
            serving.summary = await endpoint.stop()
    finally:
        serving.report = await host.stop(drain=True)
        serving.times["stopped"] = time.time()


def _settings(index: int, run_dir: Path, calls: Calls) -> Any:
    from a2a_hpc.api import ClientConfig, EndpointConfig, SecurityConfig, Settings

    node = socket.gethostname()
    endpoint = {"collector": "default", **calls.a2a.get("endpoint", {})}
    client = {"timeout_s": calls.deadline_s, **calls.a2a.get("client", {})}
    return Settings(
        security=SecurityConfig(
            tls=calls.tls,
            jwt=calls.token,
            material_dir=material_dir(run_dir) if calls.tls or calls.token else None,
        ),
        endpoint=EndpointConfig(name=f"p{index:03d}", host="0.0.0.0", public_host=node, port=0, **endpoint),
        client=ClientConfig(receiver_public_host=node, **client),
    )


def _called_input(definition: Any) -> Callable[[str, str], Any]:
    """Return the definition's `called_input`, or one that gives the message itself."""
    return getattr(definition, "called_input", None) or (lambda _agent_id, message: message)


# --- the run's checks ----------------------------------------------------------------------------


def records(run_dir: str | Path) -> tuple[dict[str, list[dict]], dict[str, list[dict]], dict[str, dict]]:
    """Read a run's calls, population by population, by the population's name (`p000`, ...).

    Returns:
        The records of the calls each population's agents made (`populations/p<index>/calls-made.jsonl`),
        the rows of the called runs it answered (`app/calls-p<index>.jsonl`), and the `calls` section of
        its stats (`populations/p<index>/population.json`), empty for a population without one.
    """
    run = Path(run_dir)
    made = {p.parent.name: _jsonl(p) for p in sorted(run.glob("populations/p*/calls-made.jsonl"))}
    served = {p.stem.split("-", 1)[1]: _jsonl(p) for p in sorted(run.glob("app/calls-p*.jsonl"))}
    stats = {
        p.parent.name: json.loads(p.read_text()).get("calls") or {}
        for p in sorted(run.glob("populations/p*/population.json"))
    }
    return made, served, stats


def checks(run_dir: str | Path) -> list[Check]:
    """Check a run's calls from its directory: the checks `CALL_CHECKS` names, in that order.

    - `every_call_ended`: every call made has a record whose outcome is one of `CALL_OUTCOMES`, and
      each population wrote as many records as calls its agents started.
    - `calls_made_match_calls_served`: every reply matches a called run that ended done, by message
      id; every called run matches a call made, and ran in the population the call was sent to. A
      message id with more than one called run fails the check only if no population's client sent
      a call again. (An endpoint that still holds the task answers a call sent again with that
      task; one that no longer does starts a second run.)
    - `every_called_run_has_a_row`: each population wrote one row for every run its endpoint
      started, and the rows' statuses are its serving host's outcomes.
    """
    made, served, stats = records(run_dir)
    return [
        _every_call_ended(made, stats),
        _made_match_served(made, served, stats),
        _every_run_has_a_row(served, stats),
    ]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _every_call_ended(made: dict[str, list[dict]], stats: dict[str, dict]) -> Check:
    calls = [r for rs in made.values() for r in rs]
    odd = [r.get("message_id") for r in calls if r.get("outcome") not in CALL_OUTCOMES]
    unrecorded = {}
    for name, s in stats.items():
        m = s.get("made") or {}
        written = len(made.get(name, []))
        if not s or not m.get("started") == m.get("recorded") == written:
            unrecorded[name] = {"started": m.get("started"), "recorded": m.get("recorded"), "written": written}
    detail = {
        "calls": len(calls),
        "outcomes": dict(Counter(r.get("outcome") for r in calls)),
        "odd_outcomes": odd[:20],
        "unrecorded": unrecorded,  # per population: calls started, recorded, and written to its file
    }
    return Check("every_call_ended", bool(stats) and not odd and not unrecorded, detail)


def _made_match_served(made: dict[str, list[dict]], served: dict[str, list[dict]], stats: dict[str, dict]) -> Check:
    calls = {r["message_id"]: r for rs in made.values() for r in rs}
    runs: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for name, rows in served.items():
        for row in rows:
            runs[row["message_id"]].append((name, row))
    unanswered = sorted(
        m
        for m, r in calls.items()
        if r.get("outcome") == "reply" and not any(x.get("status") == "done" for _, x in runs[m])
    )
    unmade = sorted(m for m in runs if m not in calls)
    elsewhere = sorted(
        f"{m}: sent to {calls[m].get('endpoint')}, ran in {name}"
        for m, ran in runs.items()
        if m in calls
        for name, _ in ran
        if name != calls[m].get("endpoint")
    )
    repeated = sorted(m for m, ran in runs.items() if len(ran) > 1)
    resubmitted = sum((s.get("client") or {}).get("resubmitted") or 0 for s in stats.values())
    ok = not unanswered and not unmade and not elsewhere and (not repeated or resubmitted > 0)
    detail = {
        "calls": len(calls),
        "called_runs": sum(len(ran) for ran in runs.values()),
        "replies_without_a_done_run": unanswered[:20],
        "runs_without_a_call": unmade[:20],
        "runs_elsewhere": elsewhere[:20],
        "repeated": repeated[:20],  # message ids with more than one called run
        "resubmitted": resubmitted,  # calls the clients sent again: a run repeats only where its task was gone
    }
    return Check("calls_made_match_calls_served", ok, detail)


def _every_run_has_a_row(served: dict[str, list[dict]], stats: dict[str, dict]) -> Check:
    problems = {}
    for name, s in stats.items():
        rows = served.get(name, [])
        runs = (s.get("served") or {}).get("runs")
        ids = [r.get("run_id") for r in rows]
        outcomes = (s.get("serving_host") or {}).get("outcomes")
        statuses = Counter(r.get("status") for r in rows)
        found = []
        if runs != len(rows):
            found.append(f"{runs} runs started, {len(rows)} rows")
        if len(set(ids)) != len(ids):
            found.append(f"{len(ids) - len(set(ids))} run ids twice")
        if outcomes is None:
            found.append("no serving host's report")
        elif Counter(outcomes) != statuses:
            found.append(f"the serving host's outcomes {outcomes}, the rows' statuses {dict(statuses)}")
        if found:
            problems[name] = "; ".join(found)
    detail = {"rows": sum(len(r) for r in served.values()), "problems": problems}
    return Check("every_called_run_has_a_row", bool(stats) and not problems, detail)

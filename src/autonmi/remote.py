"""Remote-side agents: a population's agents as agents of one of RHAPSODY's agent backends (experimental).

A local-side agent runs in its population's process, on Flowgentic's loop, and every model call goes
through the population's fleet. A remote-side agent runs in an agent backend of RHAPSODY's, the
engine: the engine makes the agent's model calls, and AUTONMI sends it turns. `PopulationConfig.remote`
(a `RemoteAgents`) makes a campaign's populations remote-side.

Four pieces share the work:

- **The campaign** holds one engine for all its populations, in a RHAPSODY `Session` of its own, in
  the campaign's process (`AgentService`), from `Campaign.start_services` until `stop_services`.
- **Flowgentic's owner of remote agents**, `flowgentic.remote.RemoteRunner`, is the population's
  runner on Flowgentic's agent host: for each agent it builds the agent's spec with AUTONMI's factory,
  starts the agent, sends its turns, and stops it when it ends, however it ends.
- **Flowgentic's tool bridge**, `flowgentic.remote.ToolBridge`, serves the agent's tools to the engine
  over MCP, one URL per agent, from the population's tool runtime: task tools run as tasks of the
  population's engine, MCP tools through the campaign's tool services, and inline tools in the
  population, as a local-side agent's do.
- **AUTONMI** builds each agent's spec from the application's `ToolAgent`, gives each population, or
  each agent, an inference pipeline, nudges an agent once as a local-side one is, and records the turns
  into the rows, the population's stats and the run's checks.

Remote-side populations run in the campaign's process, as AsyncFlow blocks, as local ones do.
RHAPSODY's agent contract and Flowgentic's owner are not in a release of either yet: without them
the campaign raises `ImportError` as it is made. This version runs an engine that a `"module:factory"`
names, such as RHAPSODY's echo engine for tests; Dragon's engine and its inference pipelines come
later. The documentation's page "Remote-side agents" describes it.
"""

from __future__ import annotations

import importlib
import inspect
import ipaddress
import json
import logging
import socket
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

from autonmi.agent import REMOTE_ROW_FIELDS, Check, ToolAgent

if TYPE_CHECKING:
    from collections.abc import Callable

    from autonmi.population import PopulationResult

__all__ = ["REMOTE_CHECKS", "REMOTE_ROW_FIELDS", "AgentService", "Pipeline", "RemoteAgents"]

log = logging.getLogger(__name__)

RETAINED_TURNS = 1000
"""Ended turns the campaign's `Session` keeps. Flowgentic's runner never sends a uid twice, so it needs
none kept, and a long run's kept turns, each with its messages, would fill the campaign's memory."""

DRAGON_SETTINGS: tuple[str, ...] = ("max_history_messages", "start_timeout_s")
"""`RemoteAgents`' settings that only Dragon's engine uses, with a pipeline's `model` and `hardware`:
with another engine, the campaign refuses any value but the default (`check_campaign`)."""

FLEET_SETTINGS: tuple[str, ...] = ("cap_requests", "cap_tokens", "reply_reserve", "stub_replicas")
"""`PopulationConfig`'s settings for the fleet, which remote-side agents' model calls do not go through:
the campaign warns for each one set (`check_campaign`)."""

REMOTE_CHECKS: tuple[str, ...] = (
    "remote_agents_stopped",
    "remote_turns_reported_once",
    "remote_usage_complete",
    "remote_tools_served",
)
"""The checks a campaign with remote-side populations adds (`checks`)."""


@dataclass(frozen=True)
class Pipeline:
    """One inference pipeline that remote-side agents send their model calls to.

    Attributes:
        name: The pipeline's name, as `RemoteAgents.pipeline` and `RemoteAgents.assign` give it.
        model: Under Dragon, the fields of RHAPSODY's `ModelConfig` for the pipeline's vLLM.
        hardware: Under Dragon, the fields of RHAPSODY's `HardwareConfig`: its GPUs and nodes.
    """

    name: str
    model: dict = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)


def _every_address(host: str) -> bool:
    """Return whether `host` names every address of its machine.

    That is an IPv4 or IPv6 unspecified address, however written: `0.0.0.0`, `0`, `[::]`, `0:0:0:0:0:0:0:0`.
    """
    try:
        return ipaddress.ip_address(host.strip("[]")).is_unspecified
    except ValueError:
        pass
    try:
        return socket.inet_aton(host) == bytes(4)  # the short IPv4 forms, as "0" and "0.0"
    except (OSError, ValueError):
        return False  # a name


def _bridge_host_problem(host: Any) -> str | None:
    """Return why `host` cannot be `bridge_host`, or None if it can.

    It must be one address or name, with no spaces. Brackets and colons are for an IPv6 address
    alone, bracketed or not, so that a port or a stray bracket fails here and not once services have
    started. It must not name every address.
    """
    if not isinstance(host, str) or not host or any(c.isspace() for c in host):
        return "give one address or name, with no spaces"
    bracketed = host.startswith("[") and host.endswith("]")
    if bracketed or any(c in host for c in ":[]"):
        try:
            ipv6 = ipaddress.ip_address(host[1:-1] if bracketed else host).version == 6
        except ValueError:
            ipv6 = False
        if not ipv6:
            return (
                "brackets and colons are for an IPv6 address alone, bracketed or not: give no port, and no other "
                "brackets"
            )
    if _every_address(host):
        return "give an address on a network only the engine's workers reach, not every address"
    return None


@dataclass(frozen=True)
class RemoteAgents:
    """How a campaign's populations run their agents on the remote side (`PopulationConfig.remote`).

    Attributes:
        engine: The agent backend, required. `"dragon"`: Dragon's agents, on RHAPSODY's
            `DragonAgentBackend`, not wired in yet. Else `"module:factory"`: a callable of no arguments
            that returns one of RHAPSODY's `AgentBackend`s, or an awaitable of one, such as
            `"rhapsody.testing.echo_agent:EchoAgentBackend"`, the echo engine for tests.
        pipelines: The inference pipelines. Under Dragon, the campaign starts each one. An engine
            that a factory gives ignores them: the names are then labels in the rows, and a
            pipeline's `model` and `hardware` must stay empty (`check_campaign`).
        pipeline: The pipeline of every population's agents, or one per population, in order. Not
            used with `assign`.
        assign: `"module:function"` of an agent's id that returns the name of its pipeline, in place
            of `pipeline`. It runs in the campaign's process, as each agent starts; an agent whose
            function raises, or names no pipeline of `pipelines`, fails.
        turn_timeout_s: Seconds one turn may take in the engine (`AgentSpec.turn_timeout`); None: no
            limit.
        max_history_messages: Under Dragon, the messages an agent keeps in its context, at least 1;
            None: all. Another engine keeps them all: the campaign refuses another value with it.
        start_timeout_s: Under Dragon, seconds an agent's start may take. Another engine has no
            such limit: the campaign refuses another value than the default with it.
        stop_timeout_s: Seconds each agent's stop may take (the engine's `stop_agents`), and seconds
            a population waits, once its agents have all ended, for the stops of those that were
            cancelled.
        bridge_host: The address each population's tool bridge listens on, which the engine's
            workers must reach. The bridge serves plain HTTP with a bearer token: give an address on
            a network only the engine's workers reach, never every address.

    Raises:
        ValueError: `engine` is neither `"dragon"` nor `"module:factory"`; `assign` is not
            `"module:function"`; two pipelines share a name; `pipeline` is empty, or, without
            `assign`, names a pipeline that `pipelines`, when given, does not define;
            `max_history_messages` is below 1; a timeout is not a positive number; or `bridge_host`
            is empty, has spaces, has brackets or colons but is no IPv6 address (a port, say), or
            names every address (`0.0.0.0` or `::`, however written).
    """

    engine: str
    pipelines: tuple[Pipeline, ...] = ()
    pipeline: str | tuple[str, ...] = "default"
    assign: str | None = None
    turn_timeout_s: float | None = 600.0
    max_history_messages: int | None = None
    start_timeout_s: float | None = 300.0
    stop_timeout_s: float = 30.0
    bridge_host: str = "127.0.0.1"

    def __post_init__(self) -> None:
        if self.engine != "dragon":
            _split_ref(self.engine, "engine")
        if self.assign is not None:
            _split_ref(self.assign, "assign")
        names = [p.name for p in self.pipelines]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"pipelines share names: {twice}")
        named = self.pipelines_named()
        if not named or not all(isinstance(n, str) and n for n in named):
            raise ValueError(f"pipeline {self.pipeline!r}: give a pipeline's name, or one per population")
        unknown = sorted(set(named) - set(names))
        if names and unknown and self.assign is None:
            raise ValueError(f"pipeline names {unknown}, which no Pipeline defines (pipelines: {names})")
        for name in ("turn_timeout_s", "start_timeout_s"):
            value = getattr(self, name)
            if value is not None and not (_number(value) and value > 0):
                raise ValueError(f"{name} is {value!r}: give a positive number of seconds, or None")
        if not (_number(self.stop_timeout_s) and self.stop_timeout_s >= 0):
            raise ValueError(f"stop_timeout_s is {self.stop_timeout_s!r}: give zero or more seconds")
        if self.max_history_messages is not None and not (
            isinstance(self.max_history_messages, int) and self.max_history_messages >= 1
        ):
            raise ValueError(f"max_history_messages is {self.max_history_messages!r}: give at least 1, or None")
        problem = _bridge_host_problem(self.bridge_host)
        if problem is not None:
            raise ValueError(f"bridge_host is {self.bridge_host!r}: {problem} (the bridge serves plain HTTP)")

    def pipelines_named(self) -> tuple[str, ...]:
        """Return the pipeline names `pipeline` gives: one, or one per population."""
        return (self.pipeline,) if isinstance(self.pipeline, str) else tuple(self.pipeline)

    def pipeline_of(self, index: int) -> str:
        """Return the pipeline of population `index`'s agents, unless `assign` picks another."""
        named = self.pipelines_named()
        if isinstance(self.pipeline, str):
            return named[0]
        if index >= len(named):
            raise ValueError(f"population p{index:03d} has no pipeline: pipeline names {len(named)}")
        return named[index]


def require(remote: RemoteAgents | None = None) -> None:
    """Raise `ImportError`, saying what to install, unless RHAPSODY's and Flowgentic's pieces are there.

    Remote-side agents need RHAPSODY's agent contract (`rhapsody.backends.agents`) and Flowgentic's
    owner of remote agents (`flowgentic.remote`). Neither is in a release yet. With `remote`, also
    import what its `engine` and `assign` name, so that a name that is wrong fails here, before
    anything starts.

    Raises:
        ImportError: A piece is missing, or `engine` or `assign` names a module that is.
        AttributeError: `engine` or `assign` names nothing in its module.
        ValueError: `engine` or `assign` names something that is not callable.
    """
    try:
        import rhapsody.backends.agents  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "remote-side agents need RHAPSODY's agent contract (rhapsody.backends.agents), which no RHAPSODY "
            "release has yet: install RHAPSODY at the commit requirements-remote.txt pins"
        ) from exc
    try:
        import flowgentic.remote  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "remote-side agents need Flowgentic's owner of remote agents (flowgentic.remote), which no "
            "Flowgentic release has yet: install Flowgentic at the commit requirements-remote.txt pins"
        ) from exc
    if remote is not None:
        if remote.engine != "dragon":
            _load(remote.engine, "engine")
        if remote.assign is not None:
            _load(remote.assign, "assign")


def check_campaign(remote: RemoteAgents, config: Any) -> None:
    """Refuse a campaign's settings that remote-side populations cannot run with, before anything starts.

    It also warns once for each of the fleet's settings that differs from its default
    (`FLEET_SETTINGS`): no fleet makes remote-side agents' model calls, so none of them is used.

    Args:
        remote: The populations' `RemoteAgents`.
        config: The campaign's `CampaignConfig`.

    Raises:
        NotImplementedError: Dragon's engine, or the runtime `"dragon"`, which are not wired in yet;
            or, with another engine, a value for one of Dragon's settings (`DRAGON_SETTINGS`), which
            no other engine uses.
        ValueError: A population `backend` other than `"concurrent"`, calls between agents,
            `simulation_gpus`, a pipeline per population whose count is not the populations', or a
            `bridge_host` name that does not resolve, or resolves to every address.
    """
    if remote.engine == "dragon":
        raise NotImplementedError(
            "remote-side agents on Dragon are not wired in yet: give engine 'module:factory' of another agent backend"
        )
    defaults = {f.name: f.default for f in fields(RemoteAgents)}
    given = [n for n in DRAGON_SETTINGS if getattr(remote, n) != defaults[n]]
    given += [f"pipeline {p.name!r}'s {w}" for p in remote.pipelines for w in ("model", "hardware") if getattr(p, w)]
    if given:
        raise NotImplementedError(
            f"engine {remote.engine!r} does not use {', '.join(given)}: they are Dragon's settings, and Dragon's "
            "engine is not wired in yet; leave them at their defaults"
        )
    _resolve_bridge_host(remote.bridge_host)
    population = config.population
    if population.backend != "concurrent":
        raise ValueError(
            "remote-side populations run in the campaign's process: "
            f"give backend 'concurrent', not {population.backend!r}"
        )
    population_defaults = {f.name: f.default for f in fields(type(population))}
    for name in FLEET_SETTINGS:
        if getattr(population, name) != population_defaults[name]:
            log.warning("remote-side agents' model calls are the engine's: %s is the fleet's, and not used", name)
    if config.runtime != "local":
        raise NotImplementedError(
            f"remote-side populations run in the campaign's process; runtime {config.runtime!r} is not wired in yet"
        )
    if config.calls is not None:
        # a turn runs to its end: an agent whose turn waits on a call to an agent whose turn waits on
        # it would wait until a timeout
        raise ValueError("remote-side agents do not call each other yet: give no calls")
    if config.simulation_gpus is not None:
        raise ValueError("remote-side populations take no simulation_gpus yet")
    if not isinstance(remote.pipeline, str) and len(remote.pipeline) != config.populations:
        raise ValueError(
            f"pipeline names {len(remote.pipeline)} pipelines for {config.populations} populations: "
            "give one name, or one per population"
        )


def _resolve_bridge_host(host: str) -> None:
    """Refuse a `bridge_host` name that does not resolve, or that resolves to every address.

    An address needs no lookup: `RemoteAgents` has checked it.
    """
    try:
        ipaddress.ip_address(host[1:-1] if host.startswith("[") else host)
        return
    except ValueError:
        pass
    try:
        found = sorted({str(info[4][0]) for info in socket.getaddrinfo(host, None)})
    except (OSError, UnicodeError) as exc:  # UnicodeError: a name that IDNA refuses, as "a..b"
        raise ValueError(f"bridge_host {host!r} does not resolve: {exc}") from exc
    every = [a for a in found if _every_address(a.partition("%")[0])]
    if every:
        raise ValueError(
            f"bridge_host {host!r} resolves to every address ({', '.join(every)}): give an address on a "
            "network only the engine's workers reach (the bridge serves plain HTTP)"
        )


# --- the campaign's engine ---------------------------------------------------------------------------


class AgentService:
    """The campaign's agent backend, in a RHAPSODY `Session` of its own, in the campaign's process.

    `Campaign.start_services` starts it, and `stop_services` stops it, before the tool services.
    Every remote-side population sends its agents' turns through `session`, to the backend named
    `name`.

    Args:
        remote: The populations' `RemoteAgents`.
        work_dir: Where the `Session` and its backend write: the run's `remote/`.

    Attributes:
        session: The `Session`, once started.
        backend: The agent backend, once started.
    """

    def __init__(self, remote: RemoteAgents, work_dir: Path) -> None:
        self.remote = remote
        self.work_dir = Path(work_dir)
        self.session: Any = None
        self.backend: Any = None

    @property
    def name(self) -> str:
        """The backend's name in the session, which every turn names."""
        return self.backend.name

    async def start(self) -> None:
        """Make the engine with its factory, and a `Session` that holds it.

        If the `Session` cannot be made, shut the backend down before raising: no session holds it.

        Raises:
            TypeError: The factory gave no `AgentBackend`.
            ImportError, AttributeError, ValueError: `engine` names no callable (`require`).
        """
        from rhapsody.api.session import Session
        from rhapsody.backends.agents import AgentBackend

        made = _load(self.remote.engine, "engine")()
        backend = await made if inspect.isawaitable(made) else made
        if not isinstance(backend, AgentBackend):
            raise TypeError(f"engine {self.remote.engine!r} gave a {type(backend).__name__}, not an AgentBackend")
        self.backend = backend
        try:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            # retained_tasks: only RHAPSODY's agent contract has it (requirements-remote.txt), not 0.8.0
            self.session = Session(
                [backend],
                work_dir=str(self.work_dir),
                retained_tasks=RETAINED_TURNS,  # pyright: ignore[reportCallIssue]
            )
        except BaseException:
            # no session holds the backend, so `stop` would not shut it down: do it here
            try:
                await backend.shutdown()
            except Exception:  # the session's error is the one to raise
                log.exception("the agent backend's shutdown failed, after its session could not be made")
            raise

    async def stop(self) -> None:
        """Close the session, which shuts the backend down and stops every agent still live.

        Write into `work_dir/service.json` the agents' states as the backend reported them just
        before the stop began, and what the stop raised. A second call does nothing.
        """
        session, self.session = self.session, None
        if session is None:
            return
        record: dict = {"engine": self.remote.engine, "backend": self.backend.name}
        try:
            record["agents"] = dict(Counter(s.value for s in self.backend.agents.values()))
        except Exception as exc:  # noqa: BLE001 - only the record misses them
            record["agents"] = f"{type(exc).__name__}: {exc}"
        try:
            await session.close()
        except BaseException as exc:
            record["stop_error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            (self.work_dir / "service.json").write_text(json.dumps(record, indent=1) + "\n")


# --- one population's agents -------------------------------------------------------------------------


class RemoteSide:
    """One remote-side population: Flowgentic's runner and tool bridge, AUTONMI's spec factory, the records.

    The population makes it in place of its fleet and its loop runner, and drives `runner` on its
    agent host, inside `bridge` when the agent has tools. Each turn that ends, or is refused, is
    recorded by agent, for the rows (`row`) and the population's stats (`stats`).

    An agent with tools reaches them through `bridge`, Flowgentic's `ToolBridge` over the
    population's tool runtime: its spec names the bridge's URL for it, with the bridge's token, as
    its MCP server, alias `"app"`. A task tool's call holds until its task ends, inside the turn, so
    `turn_timeout_s` must cover the longest task. A task tool's `suspend` does not apply: in today's
    agent contract a turn runs to its end (RHAPSODY's D3 reserves a suspended turn). The engine
    bounds an agent's model calls per turn (`max_tool_call_iterations`, the agent's
    `max_model_calls`): a nudged agent, with two turns, may make up to twice as many as its
    `max_model_calls`, where a local-side one makes at most that many over its whole run.

    Args:
        service: The campaign's `AgentService`, started.
        remote: The populations' `RemoteAgents`.
        agent: The population's `ToolAgent` (`definition.build`).
        index: The population's index.
        store: The campaign's store, where the runner keeps each live agent's state.
        runtime: The population's `ToolRuntime`, which runs the agent's tools; None will do when it
            has none.

    Attributes:
        bridge: The population's `ToolBridge`, when the agent has tools; else None.

    Raises:
        TypeError: `agent` is not a `ToolAgent`.
        ImportError: The agent has tools, and Flowgentic has no tool bridge.
        ValueError: The agent has tools, and no runtime was given; or the tool bridge refuses one of
            them: an agent tool, an MCP tool without the campaign's tool services, or a task tool the
            runtime cannot run.
    """

    def __init__(
        self, service: AgentService, remote: RemoteAgents, agent: Any, index: int, store: Any, runtime: Any
    ) -> None:
        if not isinstance(agent, ToolAgent):
            raise TypeError(
                f"remote-side agents are tool-calling agents (ToolAgent), not {type(agent).__name__}: "
                "run scripted agents on the local side"
            )
        if agent.tools and runtime is None:
            raise ValueError("a remote-side agent with tools needs the population's tool runtime")
        unused = [n for n, v in (("model_kwargs", agent.model_kwargs), ("on_call", agent.on_call)) if v]
        if unused:  # the engine makes the model calls: neither reaches them
            log.warning(
                "population p%03d: remote-side agents' model calls are the engine's; %s not used",
                index,
                " and ".join(unused),
            )
        from flowgentic.remote import RemoteRunner

        self.remote = remote
        self.agent = agent
        self.index = index
        self.pipeline = remote.pipeline_of(index)
        self._assign: Callable[[str], str] | None = _load(remote.assign, "assign") if remote.assign else None
        self._defined = {p.name for p in remote.pipelines}
        self._picked: dict[str, str] = {}  # agent -> its pipeline, once its spec was built
        self.pipelines: dict[str, str] = {}  # agent -> its pipeline, once it started (sent a turn)
        self.turns: dict[str, Counter] = {}  # agent -> its turns by end, its usage sums and its partial ones
        self.ended: set[str] = set()  # agents whose session ended
        self._keys: Counter = Counter()  # turn keys that ended DONE
        self._uids: Counter = Counter()  # sends reported
        self._nudged: set[str] = set()
        self._closed = False
        self.runner = RemoteRunner(
            service.session,
            self.spec,
            backend=service.name,
            store=store,
            key_prefix=f"remote/p{index:03d}/",
            then=self.then if agent.nudge is not None else None,
            on_turn=self.on_turn,
            max_turns=2,  # the agent's input, and one nudge
            max_restarts=0,  # nothing starts an AUTONMI agent again from its conversation yet
            stop_timeout=remote.stop_timeout_s,
            keep_failed=False,
        )
        self.bridge: Any = None
        if agent.tools:
            try:
                from flowgentic.remote import ToolBridge
            except ImportError as exc:
                raise ImportError(
                    "remote-side agents with tools need Flowgentic's tool bridge (flowgentic.remote.ToolBridge): "
                    "install Flowgentic at the commit requirements-remote.txt pins"
                ) from exc
            self.bridge = ToolBridge(
                runtime, agent.tools, runner=self.runner, host=remote.bridge_host, name=f"autonmi-p{index:03d}"
            )

    def spec(self, agent: Any) -> Any:
        """Return the `AgentSpec` that starts `agent`, a Flowgentic `Agent`, on the engine.

        Raises:
            ValueError: `assign` named a pipeline that `pipelines` does not define.
        """
        from rhapsody.backends.agents import AgentSpec

        name = self._assign(agent.id) if self._assign is not None else self.pipeline
        if self._defined and name not in self._defined:
            raise ValueError(f"agent {agent.id}: pipeline {name!r} is not one of {sorted(self._defined)}")
        self._picked[agent.id] = name
        servers = [] if self.bridge is None else [self.bridge.server(agent.id, alias="app")]
        return AgentSpec(
            agent_id=agent.id,
            role=self.agent.system_prompt,
            mcp_servers=servers,
            max_tool_call_iterations=self.agent.max_model_calls,
            turn_timeout=self.remote.turn_timeout_s,
        )

    def then(self, agent_id: str, record: Any) -> str | None:
        """Return the turn after `record`: the application's nudge, once, and then none.

        An agent whose session ended with its turn gets none: no turn can follow.
        """
        if agent_id in self._nudged or agent_id in self.ended or self.agent.nudge is None:
            return None
        text = self.agent.nudge(agent_id)
        if not text:
            return None
        self._nudged.add(agent_id)
        return text

    def on_turn(self, event: Any) -> None:
        """Record one send of a turn, as Flowgentic's runner reports it: once, whatever its end."""
        c = self.turns.setdefault(event.agent_id, Counter())
        if event.agent_id in self._picked:  # the agent started: a turn was sent
            self.pipelines.setdefault(event.agent_id, self._picked[event.agent_id])
        self._uids[event.uid] += 1
        if event.state == "DONE":
            c["turns"] += 1
            self._keys[event.key] += 1
        else:
            c["turns_failed"] += 1
        usage = event.usage if isinstance(event.usage, dict) else None
        if usage is not None:
            for k in ("prompt_tokens", "output_tokens", "cached_prompt_tokens", "model_calls"):
                c[k] += usage.get(k) or 0
        if event.result is not None and (usage is None or usage.get("partial")):  # a turn the engine ran
            c["usage_partial"] += 1
        # the runner's flag, or the engine's own report: a DONE turn may end its session too
        if event.session_ended or getattr(event.result, "session_ended", False):
            self.ended.add(event.agent_id)

    async def aclose(self) -> None:
        """Wait for the agents' stops, `stop_timeout_s` at most; once it has returned, a call does nothing."""
        if not self._closed:
            await self.runner.aclose(timeout=self.remote.stop_timeout_s)
            self._closed = True

    def row(self, agent_id: str) -> dict:
        """Return what AUTONMI adds to an agent's row for its model calls and turns, task counts aside."""
        c = self.turns.get(agent_id, Counter())
        return {
            "model_calls": c["model_calls"],
            "model_wait_s": None,  # the engine reports no times per model call
            "model_service_s": None,
            "turns": c["turns"],
            "turns_failed": c["turns_failed"],
            "prompt_tokens": c["prompt_tokens"],
            "output_tokens": c["output_tokens"],
            "cached_prompt_tokens": c["cached_prompt_tokens"],
            "usage_partial": c["usage_partial"],
            "session_ended": agent_id in self.ended,
            "pipeline": self.pipelines.get(agent_id),
        }

    def stats(self) -> dict:
        """Return the population's `remote` section of `population.json`."""
        total = sum(self.turns.values(), Counter())
        twice_keys = sorted(k for k, n in self._keys.items() if n > 1)
        twice_uids = sorted(u for u, n in self._uids.items() if n > 1)
        return {
            "engine": self.remote.engine,
            "pipelines": dict(Counter(self.pipelines.values())),
            "turns": {"done": total["turns"], "failed": total["turns_failed"]},
            "sends": sum(self._uids.values()),
            "sessions_ended": len(self.ended),
            "usage": {k: total[k] for k in ("prompt_tokens", "output_tokens", "cached_prompt_tokens", "model_calls")},
            "usage_partial": total["usage_partial"],
            "keys_done_twice": twice_keys[:20],
            "keys_done_twice_count": len(twice_keys),
            "sends_reported_twice": twice_uids[:20],
            "sends_reported_twice_count": len(twice_uids),
            "bridge": None if self.bridge is None else self.bridge.stats(),
        }


# --- the run's checks --------------------------------------------------------------------------------


def checks(results: list[PopulationResult]) -> list[Check]:
    """Return the checks of a campaign whose populations are remote-side (`REMOTE_CHECKS`).

    - `remote_agents_stopped`: each population's runner counted its agents' starts and stops, and
      stopped every agent it started, without an error, and none was left running.
    - `remote_turns_reported_once`: no turn ended DONE twice, by its key; no send was reported
      twice, by its uid; the runner's counts of the turns that ended and that failed are those
      AUTONMI recorded; and the runner sent at least the turns AUTONMI recorded. A send whose agent
      was cancelled during its turn is never reported, so the runner may count more.
    - `remote_usage_complete`: every turn the engine ran reported its usage, none of it partial.
    - `remote_tools_served`: each population's tool bridge, where it had one, had no set-up errors,
      refused no request for want of its token, and had no call still in flight once its agents
      had stopped. A tool's own error is the model's to read, not a failure; nor are the calls the
      bridge refused or dropped because their turn or agent had ended, which a turn timeout makes.
      A request without the token fails it, even a port scan's: on a network that only the engine's
      workers reach, none should come, so one is worth a look.

    A count the runner does not report fails its check.
    """
    runners = {f"p{r.index:03d}": r.stats.get("runner") or {} for r in results}
    sides = {f"p{r.index:03d}": r.stats.get("remote") or {} for r in results}
    stopped = {
        p: {k: s.get(k) for k in ("agents_started", "start_failures", "agents_stopped", "stop_failures", "unstopped")}
        for p, s in runners.items()
    }
    stop_ok = all(
        all(_count(s[k]) for k in ("agents_started", "start_failures", "agents_stopped", "stop_failures"))
        and isinstance(s["unstopped"], dict)  # by agent id, with why
        and s["agents_stopped"] == s["agents_started"]
        and not s["stop_failures"]
        and not s["unstopped"]
        for s in stopped.values()
    )
    wrong: dict[str, dict] = {}
    for p, side in sides.items():
        runner, turns = runners[p], side.get("turns") or {}
        ours = {"turns_sent": side.get("sends"), "turns_done": turns.get("done"), "turns_failed": turns.get("failed")}
        counts = {k: runner.get(k) for k in ours}
        sent, done, failed = counts.values()
        agree = (
            _count(sent)
            and _count(done)
            and _count(failed)
            and (done, failed) == (ours["turns_done"], ours["turns_failed"])
            and sent >= (ours["turns_sent"] or 0)
        )
        if not agree:
            wrong.setdefault(p, {})["counts"] = {"runner": counts, "recorded": ours}
        if side.get("keys_done_twice_count") or side.get("sends_reported_twice_count"):
            wrong.setdefault(p, {}).update({k: side.get(k) for k in ("keys_done_twice", "sends_reported_twice")})
    partial = {p: s.get("usage_partial", 0) for p, s in sides.items()}
    bridges = {p: s["bridge"] for p, s in sides.items() if s.get("bridge") is not None}
    served = {
        p: {k: b.get(k) for k in ("setup_errors", "unauthorized", "active")}
        for p, b in bridges.items()
        if not all(b.get(k) == 0 for k in ("setup_errors", "unauthorized", "active"))
    }
    return [
        Check("remote_agents_stopped", stop_ok, stopped),
        Check("remote_turns_reported_once", not wrong, wrong or None),
        Check("remote_usage_complete", not any(partial.values()), {"usage_partial": partial}),
        Check("remote_tools_served", not served, served or None),
    ]


# --- helpers -----------------------------------------------------------------------------------------


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _count(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _split_ref(ref: Any, what: str) -> tuple[str, str]:
    module, _, name = ref.partition(":") if isinstance(ref, str) else ("", "", "")
    if not module or not name:
        raise ValueError(f"{what} {ref!r} is not 'module:name'")
    return module, name


def _load(ref: str, what: str) -> Any:
    """Return what `"module:name"` names."""
    module, name = _split_ref(ref, what)
    obj = getattr(importlib.import_module(module), name)
    if not callable(obj):
        raise ValueError(f"{what} {ref!r} names no callable")
    return obj

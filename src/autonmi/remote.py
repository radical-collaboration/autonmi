"""Remote-side agents: a population's agents as agents of one of RHAPSODY's agent backends (experimental).

A local-side agent runs in its population's process, on Flowgentic's loop, and every model call goes
through the population's fleet. A remote-side agent runs in an agent backend of RHAPSODY's, the
engine: the engine makes the agent's model calls, and AUTONMI sends it turns. `PopulationConfig.remote`
(a `RemoteAgents`) makes a campaign's populations remote-side.

Four pieces share the work:

- **The campaign** holds one engine for all its populations, in a RHAPSODY `Session` of its own, in
  the campaign's process (`AgentService`), from `Campaign.start_services` until `stop_services`.
- **Flowgentic's runner for remote agents**, `flowgentic.remote.RemoteRunner`, is the population's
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
RHAPSODY's agent contract and Flowgentic's runner for remote agents are not in a release of either yet: without them
the campaign raises `ImportError` as it is made. The engine is Dragon's agents
(`dragon.ai.agent.batch`, through RHAPSODY's `DragonAgentBackend`, or its `DragonBatchAgentBackend`,
which runs them through Dragon's own agent batch API), with a Batch runtime and one vLLM
inference pipeline per `Pipeline`, in a campaign that the Dragon launcher runs, on one node; or one
that a `"module:factory"` names, such as RHAPSODY's echo engine for tests. The documentation's page
"Remote-side agents" describes it.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import ipaddress
import json
import logging
import math
import os
import socket
from collections import Counter
from dataclasses import MISSING, dataclass, field, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, TypeGuard

from autonmi.agent import REMOTE_ROW_FIELDS, Check, ToolAgent

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from autonmi.population import PopulationResult

__all__ = ["REMOTE_CHECKS", "REMOTE_ROW_FIELDS", "AgentService", "Pipeline", "RemoteAgents"]

log = logging.getLogger(__name__)

RETAINED_TURNS = 1000
"""Ended turns the campaign's `Session` keeps. Flowgentic's runner never sends a uid twice, so it needs
none kept, and a long run's kept turns, each with its messages, would fill the campaign's memory."""

DRAGON_ENGINES: tuple[str, ...] = ("dragon", "dragon-batch")
"""The engines on Dragon's agents: `"dragon"`, RHAPSODY's `DragonAgentBackend`, with a model client of
RHAPSODY's and token counts; `"dragon-batch"`, RHAPSODY's `DragonBatchAgentBackend`, through Dragon's own
agent batch API and model client, with no token counts. Both take the same settings."""

USAGE_OPTIONAL_ENGINES: tuple[str, ...] = ("dragon-batch",)
"""The engines whose turns report no usage: `"dragon-batch"`, whose Dragon agents give no token counts. On
these only, a turn without usage counts in `usage_missing`, its model calls from its assistant messages, and
passes `remote_usage_complete`; on any other engine, which reports usage, it counts as partial and fails it."""

DRAGON_SETTINGS: tuple[str, ...] = ("max_history_messages", "start_timeout_s", "batch")
"""`RemoteAgents`' settings that only Dragon's engine uses, with a pipeline's `model`, `hardware` and
`chat_template_kwargs`: with another engine, the campaign refuses any value but the default
(`check_campaign`)."""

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

    Under Dragon, the campaign starts each pipeline as RHAPSODY's `DragonVllmInferenceBackend`, in
    async streaming unless `model` says `"use_async_streaming": False` (then Dragon's dynamic
    batching, which cannot cancel a call a turn's timeout ends). `model` must name `model_name`;
    `tp_size` is 1 unless it says otherwise, and the Hugging Face token comes from the environment's
    `HF_TOKEN`, never from `model`, which the run's `campaign.json` records. Dragon places every
    pipeline on the first GPUs of its nodes, so pipelines on one node share GPUs: give each a
    `gpu_memory_utilization` that leaves room for the others.

    Attributes:
        name: The pipeline's name, as `RemoteAgents.pipeline` and `RemoteAgents.assign` give it.
        model: Under Dragon, the fields of Dragon's `ModelConfig` (which RHAPSODY re-exports) for the
            pipeline's vLLM, such as `{"model_name": "Qwen/Qwen3-8B"}`.
        hardware: Under Dragon, the fields of Dragon's `HardwareConfig`: its GPUs and nodes.
        chat_template_kwargs: Under Dragon, the arguments of the model's chat template that every
            model call of the pipeline's agents carries, such as `{"enable_thinking": False}`, which
            turns Qwen3's thinking off. Empty: none, so a model whose template thinks by default, as
            Qwen3's does, thinks (on the local side, `ModelSettings.thinking_off` turns it off by
            default). They need a Dragon whose agents take them and a RHAPSODY whose
            `DragonAgentOptions` has `chat_template_kwargs`, as the commit `requirements-remote.txt`
            pins has; without either, the campaign refuses them (`require`).

    Raises:
        ValueError: `name` is empty, `model`, `hardware` or `chat_template_kwargs` is not a dict, or
            `model` holds `hf_token`.
    """

    name: str
    model: dict = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)
    chat_template_kwargs: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"pipeline name {self.name!r}: give a non-empty name")
        for what in ("model", "hardware", "chat_template_kwargs"):
            if not isinstance(getattr(self, what), dict):
                raise ValueError(f"pipeline {self.name!r}: give {what} as a dict")
        if "hf_token" in self.model:
            raise ValueError(
                f"pipeline {self.name!r}: give the Hugging Face token in HF_TOKEN, not in model, "
                "which campaign.json records"
            )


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
            `DragonAgentBackend`, over a Dragon Batch runtime and `pipelines`, in a campaign that the
            Dragon launcher runs (`dragon -s` on one node). `"dragon-batch"`: the same, on RHAPSODY's
            `DragonBatchAgentBackend`, which starts, runs and stops the agents through Dragon's own
            agent batch API, with Dragon's own model client; its turns give no token counts, so the
            rows count each turn's model calls from its messages (`DRAGON_ENGINES`). Else
            `"module:factory"`: a callable of no arguments that returns one of RHAPSODY's
            `AgentBackend`s, or an awaitable of one, such as
            `"rhapsody.testing.echo_agent:EchoAgentBackend"`, the echo engine for tests.
        pipelines: The inference pipelines. Under Dragon, the campaign starts each one, and needs at
            least one. An engine that a factory gives ignores them: the names are then labels in
            the rows, and a pipeline's `model`, `hardware` and `chat_template_kwargs` must stay empty
            (`check_campaign`).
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
            such setting: the campaign refuses another value than the default with it.
        stop_timeout_s: Seconds each agent's stop may take (the engine's `stop_agents`), and seconds
            a population waits, once its agents have all ended, for the stops of those that were
            cancelled.
        node_local_inference: Route every agent's model calls by its execution host and place each
            pipeline's input queue on that host. Requires one single-node pipeline per allocation
            node, contiguous node offsets, identical models/template settings, and matching Batch
            nodes. Off by default. Needs RHAPSODY's input_queue_host/allocation_hosts API.
        native_tools: Optional importable Dragon tool registry, `module:registry`. Bypasses the
            ToolBridge. Requires a Dragon engine and a ToolAgent with no local tools or on_task
            callback. The application owns native tool state, task execution and result accounting.
            The reference is resolved on workers, where the module must be importable.
        native_tool_context: Picklable dictionary passed to native tools as Dragon's tool_context.
            Not a live ToolRuntime. Defaults to empty. Requires native_tools when non-empty.
        bridge_host: The address each population's tool bridge listens on, which the engine's
            workers must reach. The bridge serves plain HTTP with a bearer token: give an address on
            a network only the engine's workers reach, never every address.
        batch: Under Dragon, the arguments of Dragon's Batch runtime, which runs the agents
            (RHAPSODY's `DragonExecutionBackend(batch_kwargs=...)`), such as
            `{"num_nodes": 1, "workers_per_node": 8}`; empty: Dragon's defaults. Another engine
            has no Batch runtime: the campaign refuses a non-empty one with it.

    Raises:
        ValueError: `engine` is neither one of `DRAGON_ENGINES` nor `"module:factory"`; `assign` is not
            `"module:function"`; two pipelines share a name; `pipeline` is empty, or, without
            `assign`, names a pipeline that `pipelines`, when given, does not define; under Dragon,
            no pipelines, one whose `model` names no `model_name`, or a `stop_timeout_s` of zero;
            `max_history_messages` is below 1; a timeout is not a finite positive number (zero
            seconds for `stop_timeout_s`, but for Dragon); or `bridge_host` is empty, has spaces,
            has brackets or colons but is no IPv6 address (a port, say), or names every address
            (`0.0.0.0` or `::`, however written).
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
    batch: dict = field(default_factory=dict)
    node_local_inference: bool = False
    native_tools: str | None = None
    native_tool_context: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.engine not in DRAGON_ENGINES:
            _split_ref(self.engine, "engine")
        elif not self.pipelines:
            raise ValueError("Dragon's engine sends the agents' model calls to its pipelines: give pipelines")
        else:
            nameless = [p.name for p in self.pipelines if not p.model.get("model_name")]
            if nameless:
                raise ValueError(f"pipelines {nameless}: under Dragon each pipeline's model needs its model_name")
            if not (_seconds(self.stop_timeout_s) and self.stop_timeout_s > 0):
                raise ValueError(f"stop_timeout_s is {self.stop_timeout_s!r}: under Dragon give more than zero seconds")
        if self.native_tools is not None:
            _split_ref(self.native_tools, "native_tools")
            if self.engine not in DRAGON_ENGINES:
                raise ValueError("native_tools requires a Dragon engine")
        if not isinstance(self.native_tool_context, dict):
            raise ValueError("native_tool_context must be a dictionary")
        if self.native_tool_context and self.native_tools is None:
            raise ValueError("native_tool_context requires native_tools")
        if not isinstance(self.node_local_inference, bool):
            raise ValueError("node_local_inference must be a boolean")
        if self.node_local_inference:
            if self.engine not in DRAGON_ENGINES:
                raise ValueError("node_local_inference requires a Dragon engine")
            offsets = [p.hardware.get("node_offset") for p in self.pipelines]
            if (
                any(p.hardware.get("num_nodes") != 1 for p in self.pipelines)
                or any(not isinstance(i, int) or isinstance(i, bool) for i in offsets)
                or sorted(offsets) != list(range(len(self.pipelines)))
            ):
                raise ValueError(
                    "node_local_inference requires single-node pipelines with unique contiguous node_offset values"
                )
            if self.batch.get("num_nodes") != len(self.pipelines):
                raise ValueError("node_local_inference requires Batch to span all pipeline nodes")
            first = self.pipelines[0]
            if any(
                p.model != first.model or p.chat_template_kwargs != first.chat_template_kwargs for p in self.pipelines
            ):
                raise ValueError("node_local_inference requires the same model and template settings on every node")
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
            if value is not None and not (_seconds(value) and value > 0):
                raise ValueError(f"{name} is {value!r}: give a positive, finite number of seconds, or None")
        if not (_seconds(self.stop_timeout_s) and self.stop_timeout_s >= 0):
            raise ValueError(f"stop_timeout_s is {self.stop_timeout_s!r}: give zero or more seconds, a finite number")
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
    runner for remote agents (`flowgentic.remote`). Neither is in a release yet. With `remote`, also
    import what its `engine` and `assign` name, so that a name that is wrong fails here, before
    anything starts; Dragon's engine needs RHAPSODY's Dragon backends, with `aiohttp`, which they
    import (not RHAPSODY's `ai` or `dragon` extras, which install Dragon from PyPI over the site's
    own), and Dragon's agent package (`dragon.ai.agent.batch`).

    Raises:
        ImportError: A piece is missing, or `engine` or `assign` names a module that is; or, under
            Dragon, a pipeline gives `chat_template_kwargs`, which RHAPSODY's Dragon agent options
            or Dragon's `AgentSpec` do not take.
        AttributeError: `engine` or `assign` names nothing in its module.
        ValueError: `engine` or `assign` names something that is not callable; or, under Dragon, a
            pipeline's `model` or `hardware` names a field that Dragon's configs do not have.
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
            "remote-side agents need Flowgentic's runner for remote agents (flowgentic.remote), which no "
            "Flowgentic release has yet: install Flowgentic at the commit requirements-remote.txt pins"
        ) from exc
    if remote is not None:
        if remote.engine not in DRAGON_ENGINES:
            _load(remote.engine, "engine")
        else:
            _require_dragon(remote)
        if remote.assign is not None:
            _load(remote.assign, "assign")


def _require_dragon(remote: RemoteAgents) -> None:
    """Raise unless Dragon's engine can start with `remote`'s pipelines (`require`).

    RHAPSODY's Dragon backends, Dragon's agent package and its inference package must be there, and
    Dragon's configs must take each pipeline's fields. When a pipeline gives `chat_template_kwargs`,
    RHAPSODY's `DragonAgentOptions` and Dragon's `AgentSpec` must take them: else every agent of that
    pipeline would fail as it starts, once the pipelines had loaded their models.
    """
    try:
        d = _dragon()
    except ImportError as exc:
        raise ImportError(
            "remote-side agents on Dragon need RHAPSODY's Dragon backends, which import aiohttp: install "
            "aiohttp, not RHAPSODY's ai or dragon extras, which install Dragon (and the ai extra vLLM) from "
            f"PyPI over the site's own: {exc}"
        ) from exc
    if remote.node_local_inference and (
        "input_queue_host" not in inspect.signature(d.DragonVllmInferenceBackend).parameters
        or not callable(getattr(d.DragonVllmInferenceBackend, "allocation_hosts", None))
    ):
        raise ImportError("node_local_inference needs RHAPSODY's input_queue_host/allocation_hosts API")
    agent_backend = _agent_backend(d, remote.engine)
    if agent_backend is None:
        why = getattr(d, "DragonBatchAgentBackendError", None)
        raise ImportError(
            "engine 'dragon-batch' needs RHAPSODY's DragonBatchAgentBackend "
            "(rhapsody.backends.agents.dragon_batch): install RHAPSODY at the commit requirements-remote.txt pins"
            + (f" ({why})" if why else "")
        )
    if not agent_backend.is_available():
        raise ImportError(
            "remote-side agents on Dragon need Dragon's agent package (dragon.ai.agent.batch), which no "
            "Dragon release has yet"
        )
    if d.ModelConfig is None:  # RHAPSODY's re-export, None without Dragon's inference package
        raise ImportError(
            "remote-side agents on Dragon need Dragon's inference package (dragon.ai.inference), which "
            "runs the pipelines"
        )
    asked = [p.name for p in remote.pipelines if p.chat_template_kwargs]
    if asked:
        parts = (("RHAPSODY's DragonAgentOptions", d.DragonAgentOptions), ("Dragon's AgentSpec", d.DragonAgentSpec))
        lacking = [
            n for n, cls in parts if cls is None or "chat_template_kwargs" not in inspect.signature(cls).parameters
        ]
        if lacking:
            raise ImportError(
                f"pipelines {asked} give chat_template_kwargs, which {' and '.join(lacking)} do not take: install "
                "a Dragon whose agents take chat template arguments and a RHAPSODY whose DragonAgentOptions has "
                "chat_template_kwargs (the commit requirements-remote.txt pins)"
            )
    for p in remote.pipelines:  # Dragon's configs check their values only as a pipeline starts
        try:
            d.ModelConfig(**_model_fields(p))
            d.HardwareConfig(**p.hardware)
        except TypeError as exc:
            raise ValueError(f"pipeline {p.name!r}: {exc}") from exc


def check_campaign(remote: RemoteAgents, config: Any) -> None:
    """Refuse a campaign's settings that remote-side populations cannot run with, before anything starts.

    It also warns once for each of the fleet's settings that differs from its default
    (`FLEET_SETTINGS`): no fleet makes remote-side agents' model calls, so none of them is used.

    Args:
        remote: The populations' `RemoteAgents`.
        config: The campaign's `CampaignConfig`.

    Raises:
        NotImplementedError: The runtime `"dragon"`, which is not wired in yet: Dragon's engine runs in a
            campaign with the runtime `"local"`, which the Dragon launcher runs.
        ValueError: With an engine other than Dragon's, a value for one of Dragon's settings
            (`DRAGON_SETTINGS`), which that engine would not use; a population `backend` other than
            `"concurrent"`, calls between agents, `simulation_gpus`, a pipeline per population whose
            count is not the populations', or a `bridge_host` name that does not resolve, or resolves
            to every address.
    """
    if remote.engine not in DRAGON_ENGINES:
        given = [n for n in DRAGON_SETTINGS if getattr(remote, n) != _default(RemoteAgents, n)]
        given += [
            f"pipeline {p.name!r}'s {w}"
            for p in remote.pipelines
            for w in ("model", "hardware", "chat_template_kwargs")
            if getattr(p, w)
        ]
        if given:
            raise ValueError(
                f"engine {remote.engine!r} does not use {', '.join(given)}: they are Dragon's settings; "
                "leave them at their defaults, or give engine 'dragon' or 'dragon-batch'"
            )
    _resolve_bridge_host(remote.bridge_host)
    population = config.population
    if population.backend != "concurrent":
        raise ValueError(
            "remote-side populations run in the campaign's process: "
            f"give backend 'concurrent', not {population.backend!r}"
        )
    for name in FLEET_SETTINGS:
        if getattr(population, name) != _default(type(population), name):
            log.warning("remote-side agents' model calls are the engine's: %s is the fleet's, and not used", name)
    if config.runtime != "local":
        hint = ""
        if remote.engine in DRAGON_ENGINES:
            hint = " (Dragon's engine then runs in the process the Dragon launcher starts)"
        raise NotImplementedError(
            f"remote-side populations run in the campaign's process; runtime {config.runtime!r} is not wired in "
            f"yet: give runtime 'local'{hint}"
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


def _dragon() -> SimpleNamespace:
    """RHAPSODY's Dragon backends and Dragon's configs and `AgentSpec`, imported on use (the tests replace this).

    Dragon's `AgentSpec` is None without Dragon's agent package.

    Raises:
        ImportError: RHAPSODY has no Dragon agent backend (`rhapsody.backends.agents.dragon`).
    """
    from rhapsody.backends.agents.dragon import DragonAgentBackend, DragonAgentOptions

    batch_error = None
    try:  # RHAPSODY's second Dragon engine, on the commit requirements-remote.txt pins
        from rhapsody.backends.agents.dragon_batch import DragonBatchAgentBackend
    except ImportError as exc:  # `_require_dragon` refuses engine "dragon-batch" then, with why
        DragonBatchAgentBackend = None  # noqa: N806
        batch_error = f"{type(exc).__name__}: {exc}"
    from rhapsody.backends.ai.config import (  # Dragon's own, None without dragon.ai.inference
        BatchingConfig,  # pyright: ignore[reportAttributeAccessIssue]
        HardwareConfig,  # pyright: ignore[reportAttributeAccessIssue]
        ModelConfig,  # pyright: ignore[reportAttributeAccessIssue]
    )
    from rhapsody.backends.ai.vllm import DragonVllmInferenceBackend
    from rhapsody.backends.execution.dragon import DragonExecutionBackend

    try:
        from dragon.ai.agent import batch

        agent_spec = batch.AgentSpec
    except ImportError:  # `_require_dragon` names the missing package
        agent_spec = None

    return SimpleNamespace(
        DragonExecutionBackend=DragonExecutionBackend,
        DragonVllmInferenceBackend=DragonVllmInferenceBackend,
        DragonAgentBackend=DragonAgentBackend,
        DragonBatchAgentBackend=DragonBatchAgentBackend,
        DragonBatchAgentBackendError=batch_error,
        DragonAgentOptions=DragonAgentOptions,
        DragonAgentSpec=agent_spec,
        ModelConfig=ModelConfig,
        HardwareConfig=HardwareConfig,
        BatchingConfig=BatchingConfig,
    )


def _agent_backend(d: SimpleNamespace, engine: str) -> Any:
    """Return RHAPSODY's agent backend class for `engine`, one of `DRAGON_ENGINES`, from `d` (`_dragon`).

    None for `"dragon-batch"` with a RHAPSODY that has no `DragonBatchAgentBackend`.
    """
    if engine == "dragon-batch":
        return getattr(d, "DragonBatchAgentBackend", None)
    return d.DragonAgentBackend


def _model_fields(pipeline: Pipeline, hf_token: str = "") -> dict:
    """Return the fields of Dragon's `ModelConfig` for `pipeline`, with `hf_token`.

    The pipeline runs in async streaming, on one GPU a worker, unless its `model` says otherwise.
    """
    return {"use_async_streaming": True, "tp_size": 1, **pipeline.model, "hf_token": hf_token}


def _first(errors: list[BaseException]) -> BaseException:
    """Return the one of `errors` to raise: a cancellation (a `BaseException`, not an `Exception`), else the first."""
    return next((e for e in errors if not isinstance(e, Exception)), errors[0])


def _raise_after(exc: BaseException, errors: list[BaseException]) -> NoReturn:
    """Raise `exc`, what a start raised, or a cancellation of the shutdowns after it (`errors`), from `exc`."""
    raised = _first([exc, *errors])
    if raised is exc:
        raise exc
    raise raised from exc


async def _shut_down(backends: Iterable[Any], when: str) -> list[BaseException]:
    """Shut each of `backends` down, in order, even past one that fails or is cancelled.

    A `shutdown` that returns no awaitable, as one of something that is no backend may, is not awaited.
    Return what the shutdowns raised, for the caller to raise.
    """
    errors: list[BaseException] = []
    for backend in backends:
        name = getattr(backend, "name", None) or type(backend).__name__
        try:
            done = backend.shutdown()
            if inspect.isawaitable(done):
                await done
        except BaseException as exc:  # the next ones still stop; the caller raises
            if isinstance(exc, Exception):
                log.exception("remote-side agents: %s did not shut down %s", name, when)
            else:
                log.warning("remote-side agents: %s's shutdown %s ended with %r", name, when, exc)
            errors.append(exc)
    return errors


class AgentService:
    """The campaign's agent backend, in a RHAPSODY `Session` of its own, in the campaign's process.

    `Campaign.start_services` starts it, and `stop_services` stops it, before the tool services.
    Every remote-side population sends its agents' turns through `session`, to the backend named
    `name`.

    Under Dragon (`engine="dragon"` or `"dragon-batch"`) the session holds, in the order they stop:
    RHAPSODY's `DragonAgentBackend` (or `DragonBatchAgentBackend`), named `"agents"`; one
    `DragonVllmInferenceBackend` per pipeline, named
    `"pipeline-<name>"`; and the `DragonExecutionBackend` whose Batch runtime runs the agents, named
    `"batch"`. The agents send each pipeline's model calls to that pipeline's input queue, on every
    host of the Batch runtime (`options`).

    Args:
        remote: The populations' `RemoteAgents`.
        work_dir: Where the `Session` and its backend write: the run's `remote/`.

    Attributes:
        session: The `Session`, once started.
        backend: The agent backend, once started.
        backends: Every backend of the session, in the order `stop` stops them: the agent backend
            first.
        hosts: Under Dragon, the Batch runtime's hosts; else empty.
        pipeline_hosts: Physical pipeline-to-host placement in node-local mode; otherwise empty.
    """

    def __init__(self, remote: RemoteAgents, work_dir: Path) -> None:
        self.remote = remote
        self.work_dir = Path(work_dir)
        self.session: Any = None
        self.backend: Any = None
        self.backends: list = []
        self.hosts: tuple[str, ...] = ()
        self._options: dict[str, Any] = {}  # pipeline -> its DragonAgentOptions, under Dragon
        self.pipeline_hosts: dict[str, str] = {}  # physical pipeline placement in node-local mode

    @property
    def name(self) -> str:
        """The backend's name in the session, which every turn names."""
        return self.backend.name

    def options(self, pipeline: str) -> Any:
        """Return the `AgentSpec.options` of an agent of `pipeline`: Dragon's options, or None.

        Under Dragon, the agents of one pipeline share one `DragonAgentOptions`, which names the
        pipeline, maps each host to its input queue, and sets `max_history_messages` and the
        pipeline's `chat_template_kwargs`, when it gives them. In node-local mode all options
        share a host-to-local-queue map and a common per-host model-client cache key.
        """
        return self._options.get(pipeline)

    async def start(self) -> None:
        """Start the engine, and a `Session` that holds it.

        Under Dragon, start the Batch runtime, then the pipelines concurrently, then the agent
        backend. When one fails, cancel and await the other starts before shutting down those
        that started, the latest first. Else make the engine with its
        factory; when it gives no `AgentBackend`, shut down what it gave, if that has a `shutdown`,
        and refuse it. When the session cannot be made, shut down every backend, in stop order.

        Raises:
            TypeError: The factory gave no `AgentBackend`.
            ImportError, AttributeError, ValueError: `engine` names no callable (`require`).
            Exception: What starting a Dragon backend, or making the session, raised, such as
                RHAPSODY's `BackendError`.
        """
        from rhapsody.api.session import Session
        from rhapsody.backends.agents import AgentBackend

        backends: list[Any]
        if self.remote.engine in DRAGON_ENGINES:
            backends = await self._start_dragon()
        else:
            made = _load(self.remote.engine, "engine")()
            backend = await made if inspect.isawaitable(made) else made
            if not isinstance(backend, AgentBackend):
                given = type(backend).__name__
                refused = TypeError(f"engine {self.remote.engine!r} gave a {given}, not an AgentBackend")
                # the factory may have started it, and nothing else would stop it
                shut = callable(getattr(backend, "shutdown", None))
                _raise_after(refused, await _shut_down([backend], "once refused") if shut else [])
            backends = [backend]
        try:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            # retained_tasks: only RHAPSODY's agent contract has it (requirements-remote.txt), not 0.8.0.
            # The session closes its backends in this order: the agent backend first.
            session = Session(
                backends,
                work_dir=str(self.work_dir),
                retained_tasks=RETAINED_TURNS,  # pyright: ignore[reportCallIssue]
            )
        except BaseException as exc:  # noqa: BLE001 - raised again, once the backends are shut down
            _raise_after(exc, await _shut_down(backends, "after a failed start"))
        self.backend, self.backends, self.session = backends[0], backends, session

    async def _start_dragon(self) -> list:
        """Start Batch, start pipelines concurrently, then start agents; return them in stop order.

        Wait for every pipeline before starting agents. On failure or cancellation, cancel and
        await sibling starts so all completed backends can be shut down before Batch.
        """
        d = _dragon()
        remote = self.remote
        started: list = []
        options: dict[str, Any] = {}
        try:
            batch = await d.DragonExecutionBackend(batch_kwargs=dict(remote.batch), name="batch")
            started.append(batch)
            pipeline_hosts: dict[str, str] = {}
            if remote.node_local_inference:
                if "input_queue_host" not in inspect.signature(d.DragonVllmInferenceBackend).parameters or not callable(
                    getattr(d.DragonVllmInferenceBackend, "allocation_hosts", None)
                ):
                    raise ImportError("node_local_inference needs RHAPSODY's input_queue_host/allocation_hosts API")
                allocation_hosts = d.DragonVllmInferenceBackend.allocation_hosts()
                if len(allocation_hosts) != len(remote.pipelines):
                    raise ValueError("node_local_inference requires one pipeline for every allocation node")
                pipeline_hosts = {p.name: allocation_hosts[p.hardware["node_offset"]] for p in remote.pipelines}

            async def start_pipeline(p: Pipeline) -> Any:
                """Start one pipeline and register it for cleanup before returning it."""
                model = _model_fields(p, hf_token=os.environ.get("HF_TOKEN", ""))
                if model["use_async_streaming"]:  # Dragon's async streaming runs without its batching
                    batching = d.BatchingConfig(enabled=False)
                else:  # one request per call, as the agents send them
                    batching = d.BatchingConfig(enabled=True, batch_type="dynamic")
                llm = await d.DragonVllmInferenceBackend(
                    model=d.ModelConfig(**model),
                    hardware=d.HardwareConfig(**p.hardware) if p.hardware else None,
                    batching=batching,
                    use_service=False,
                    name=f"pipeline-{p.name}",
                    **({"input_queue_host": pipeline_hosts[p.name]} if remote.node_local_inference else {}),
                )
                started.append(llm)
                return llm

            starts = [asyncio.create_task(start_pipeline(p)) for p in remote.pipelines]
            try:
                ready = await asyncio.gather(*starts)
            except BaseException:  # Settle sibling starts before the outer cleanup.
                for task in starts:
                    task.cancel()
                await asyncio.gather(*starts, return_exceptions=True)
                raise
            # Keep configured order even when pipelines finish in another order.
            pipelines = {p.name: backend for p, backend in zip(remote.pipelines, ready, strict=True)}
            agent_backend = _agent_backend(d, remote.engine)
            if agent_backend is None:  # `require` refuses it first, in a campaign
                raise ImportError(f"engine {remote.engine!r}: RHAPSODY has no DragonBatchAgentBackend")
            agents = await agent_backend(
                "agents",
                execution_backend=batch,
                inference_backend=next(iter(pipelines.values())),  # each spec names its own pipeline's queues
                io_bound=True,  # a running turn holds an I/O slot of the Batch runtime, not a core
                start_timeout=remote.start_timeout_s,
                stop_timeout=remote.stop_timeout_s,
            )
            started.append(agents)
            hosts = tuple(agents.hosts)
            local_queues = None
            if remote.node_local_inference:
                if set(hosts) != set(pipeline_hosts.values()):
                    raise ValueError("Batch agent hosts do not match the node-local inference hosts")
                local_queues = {pipeline_hosts[p.name]: pipelines[p.name].input_queue() for p in remote.pipelines}
            for p in remote.pipelines:  # one set of options per pipeline, shared by its agents
                # passed only when given: a RHAPSODY without the field still runs the others
                kwargs = {"chat_template_kwargs": dict(p.chat_template_kwargs)} if p.chat_template_kwargs else {}
                # A shared host->queue map lets Dragon select the physical pipeline on the agent's
                # current host. The common cache key shares one model client per host. Otherwise,
                # preserve the selected logical pipeline's single queue on every host.
                options[p.name] = d.DragonAgentOptions(
                    inference_queues=(
                        local_queues
                        if local_queues is not None
                        else dict.fromkeys(hosts, pipelines[p.name].input_queue())
                    ),
                    pipeline="autonmi-node-local" if remote.node_local_inference else p.name,
                    max_history_messages=remote.max_history_messages,
                    **kwargs,
                )
        except BaseException as exc:  # noqa: BLE001 - raised again, once the backends are shut down
            # A backend whose start was cancelled is not in `started`: RHAPSODY's cannot be shut down then.
            _raise_after(exc, await _shut_down(reversed(started), "after a failed start"))
        self.hosts, self._options, self.pipeline_hosts = hosts, options, pipeline_hosts
        return [agents, *pipelines.values(), batch]

    async def stop(self) -> None:
        """Stop every backend, the agent backend first, even past one that fails or is cancelled.

        Write into `work_dir/service.json` the agents' states as the backend reported them just
        before the stop began, and what the stop raised. A second call does nothing.

        Raises:
            BaseException: A cancellation that reached a backend's shutdown or the session's close,
                else the first error one of them raised.
        """
        session, self.session = self.session, None
        if session is None:
            return
        record: dict = {"engine": self.remote.engine, "backend": self.backend.name}
        if self.remote.engine in DRAGON_ENGINES:
            record["hosts"] = list(self.hosts)
            record["pipelines"] = [p.name for p in self.remote.pipelines]
            if self.remote.node_local_inference:
                record["node_local_inference"] = True
                record["pipeline_hosts"] = dict(self.pipeline_hosts)
        try:
            record["agents"] = dict(Counter(s.value for s in self.backend.agents.values()))
        except Exception as exc:  # noqa: BLE001 - only the record misses them
            record["agents"] = f"{type(exc).__name__}: {exc}"
        errors: list[BaseException] = []
        if self.remote.engine in DRAGON_ENGINES:  # the session's close would stop at the first that fails
            errors += await _shut_down(self.backends, "at the stop")
        try:
            await session.close()  # what is left; a backend's second shutdown does nothing
        except BaseException as exc:  # noqa: BLE001 - raised below, once service.json is written
            errors.append(exc)
        if errors:
            record["stop_error"] = "; ".join(f"{type(e).__name__}: {e}" for e in errors)
        (self.work_dir / "service.json").write_text(json.dumps(record, indent=1) + "\n")
        if errors:
            raise _first(errors)


# --- one population's agents -------------------------------------------------------------------------


class RemoteSide:
    """One remote-side population: Flowgentic's runner and tool bridge, AUTONMI's spec factory, the records.

    The population makes it in place of its fleet and its loop runner, and drives `runner` on its
    agent host, inside `bridge` when the agent has tools. Each turn that ends, or is refused, is
    recorded by agent, for the rows (`row`) and the population's stats (`stats`).

    With `native_tools`, the application instead provides an importable registry and owns
    native tool execution and records; no bridge is made. Local tool declarations and on_task
    callbacks are refused in that mode. Otherwise an agent with tools reaches them through
    `bridge`, Flowgentic's `ToolBridge` over the
    population's tool runtime: its spec names the bridge's URL for it, with the bridge's token, as
    its MCP server, alias `"app"`, with `turn_timeout_s` as the server's `timeout`: Dragon's MCP
    client waits that long for each request, a tool call included, and a shorter timeout would end
    a longer call. Without a turn timeout, the server gets the bridge's default, 600 s,
    so no tool call may take longer. A task tool's call holds until its task ends, inside the
    turn, so `turn_timeout_s` must cover the longest task. A task tool's `suspend` does not apply:
    in today's agent contract a turn runs to its end (RHAPSODY's D3 reserves a suspended turn). The
    engine bounds an agent's model calls per turn (`max_tool_call_iterations`, the agent's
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
        ValueError: The agent has tools, and no runtime was given; or the agents run on more than
            one host and `bridge_host` is a loopback address, which the other hosts cannot reach; or
            the tool bridge refuses one of them: an agent tool, an MCP tool without the campaign's
            tool services, or a task tool the runtime cannot run.
    """

    def __init__(
        self, service: AgentService, remote: RemoteAgents, agent: Any, index: int, store: Any, runtime: Any
    ) -> None:
        if not isinstance(agent, ToolAgent):
            raise TypeError(
                f"remote-side agents are tool-calling agents (ToolAgent), not {type(agent).__name__}: "
                "run scripted agents on the local side"
            )
        if remote.native_tools is not None and (agent.tools or agent.on_task is not None):
            raise ValueError(
                "native_tools cannot combine with ToolAgent.tools or on_task; native accounting is application-owned"
            )
        if agent.tools and runtime is None:
            raise ValueError("a remote-side agent with tools needs the population's tool runtime")
        if agent.tools and len(service.hosts) > 1 and _loopback(remote.bridge_host):
            raise ValueError(
                f"the agents run on {len(service.hosts)} hosts, which cannot reach bridge_host "
                f"{remote.bridge_host!r}: give this node's address on a network only they reach"
            )
        unused = [n for n, v in (("model_kwargs", agent.model_kwargs), ("on_call", agent.on_call)) if v]
        if unused:  # the engine makes the model calls: neither reaches them
            log.warning(
                "population p%03d: remote-side agents' model calls are the engine's; %s not used%s",
                index,
                " and ".join(unused),
                "; under Dragon, a pipeline's chat_template_kwargs reach the model's chat template (to turn "
                "thinking off, say)"
                if agent.model_kwargs
                else "",
            )
        from flowgentic.remote import RemoteRunner

        self.service = service
        self.remote = remote
        self.agent = agent
        self.index = index
        self.pipeline = remote.pipeline_of(index)
        self._assign: Callable[[str], str] | None = _load(remote.assign, "assign") if remote.assign else None
        self._defined = {p.name for p in remote.pipelines}
        self._picked: dict[str, str] = {}  # agent -> its pipeline, once its spec was built
        self.pipelines: dict[str, str] = {}  # agent -> its pipeline, once it started (sent a turn)
        # agent -> its turns by end, its usage sums, and its turns with partial usage and with none
        self.turns: dict[str, Counter] = {}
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
        servers = []
        if self.bridge is not None:
            # None: the bridge's server_timeout, 600 s, for a turn without a limit
            servers = [self.bridge.server(agent.id, alias="app", timeout=self.remote.turn_timeout_s)]
        return AgentSpec(
            agent_id=agent.id,
            role=self.agent.system_prompt,
            mcp_servers=servers,
            max_tool_call_iterations=self.agent.max_model_calls,
            turn_timeout=self.remote.turn_timeout_s,
            tools=self.remote.native_tools,
            options=(
                replace(self.service.options(name), tool_context=dict(self.remote.native_tool_context))
                if self.remote.native_tools is not None
                else self.service.options(name)
            ),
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
            if usage.get("partial") and event.result is not None:  # a turn the engine ran
                c["usage_partial"] += 1
        elif event.result is not None:  # a turn the engine ran and gave no usage for
            if self.remote.engine in USAGE_OPTIONAL_ENGINES:  # as Dragon's own agents never do
                c["usage_missing"] += 1
                c["model_calls"] += _model_calls(event.result)
            else:  # an engine that reports usage left it out: the turn's usage is incomplete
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
            "usage_missing": total["usage_missing"],
            "keys_done_twice": twice_keys[:20],
            "keys_done_twice_count": len(twice_keys),
            "sends_reported_twice": twice_uids[:20],
            "sends_reported_twice_count": len(twice_uids),
            "bridge": None if self.bridge is None else self.bridge.stats(),
            "native_tools": self.remote.native_tools,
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
    - `remote_usage_complete`: every turn the engine ran reported its usage, none of it partial; on
      an engine whose turns report none (`USAGE_OPTIONAL_ENGINES`, `"dragon-batch"`), no turn reported
      partial usage. A turn there without usage passes: its model calls are its assistant messages
      (none for a failed turn, so a lower bound), and its tokens count none. The detail gives those
      turns by population, in `usage_missing`.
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
    missing = {p: s.get("usage_missing", 0) for p, s in sides.items()}
    bridges = {p: s["bridge"] for p, s in sides.items() if s.get("bridge") is not None}
    served = {
        p: {k: b.get(k) for k in ("setup_errors", "unauthorized", "active")}
        for p, b in bridges.items()
        if not all(b.get(k) == 0 for k in ("setup_errors", "unauthorized", "active"))
    }
    return [
        Check("remote_agents_stopped", stop_ok, stopped),
        Check("remote_turns_reported_once", not wrong, wrong or None),
        Check("remote_usage_complete", not any(partial.values()), {"usage_partial": partial, "usage_missing": missing}),
        Check("remote_tools_served", not served, served or None),
    ]


# --- helpers -----------------------------------------------------------------------------------------


def _model_calls(result: Any) -> int:
    """Return the model calls of a turn the engine gave no usage for: its assistant messages.

    Dragon's agents add one assistant message for each model call of a turn that ends, a tool request
    or the final answer, to the turn's `new_messages`. A turn that failed (a model error, its timeout,
    its limit of model calls) returns no messages, so its calls count none; a final answer that Dragon
    asks the model again for, as it was cut short, adds one message for two calls. The count is a
    lower bound.
    """
    messages = getattr(result, "new_messages", None) or ()
    return sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "assistant")


def _loopback(host: str) -> bool:
    """Whether `host` names this machine only: a loopback address however written, or `localhost`."""
    if host.lower().rstrip(".") in ("localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        pass
    try:
        return socket.inet_aton(host)[0] == 127  # the short IPv4 forms, as "127.1" and "2130706433"
    except (OSError, ValueError):
        return False  # a name


def _seconds(value: Any) -> bool:
    """Whether `value` is a finite number (of seconds), not a bool."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _count(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _default(cls: type, name: str) -> Any:
    """Return the default of dataclass `cls`'s field `name`, from its factory if it has one."""
    f = next(f for f in fields(cls) if f.name == name)
    return f.default_factory() if f.default_factory is not MISSING else f.default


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

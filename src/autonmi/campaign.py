"""A campaign: an application's agents, in populations, as nodes of a mini-app's AsyncFlow graph.

`Campaign` splits an application's agents (`autonmi.agent.AgentDefinition`) into populations and
adds each one to the mini-app's engine as one node; `CampaignConfig` holds its settings. The
mini-app's script owns the engine, its telemetry and its wfMiniAPI `MiniApp`, as workflow-mini-apps
requires: the campaign adds nodes to the engine, and registers with the `MiniApp` what the run must
check (`autonmi.assemble`).

Each population runs its agents on an AsyncFlow engine of its own (`autonmi.population`): locally in
the mini-app's process, under Dragon in a Dragon process of its own, placed on one of the runtime's
nodes. The documentation's pages "The mini-app", "Services", "Placement" and "Failures" describe a
run as a whole.
"""

from __future__ import annotations

import asyncio
import faulthandler
import json
import logging
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from autonmi import _placement
from autonmi import calls as _calls
from autonmi import remote as _remote
from autonmi._runtime import STORE_TIMEOUT_S
from autonmi.agent import AgentDefinition, AgentSpec, Check
from autonmi.calls import Calls
from autonmi.population import PopulationConfig, PopulationResult, run_population
from autonmi.telemetry import Telemetry

if TYPE_CHECKING:
    from radical.asyncflow import WorkflowEngine
    from wfMiniAPI.api import MiniApp

__all__ = ["Campaign", "CampaignConfig"]

log = logging.getLogger(__name__)


@dataclass
class CampaignConfig:
    """A campaign's settings, recorded in the run's `campaign.json`.

    Attributes:
        run_dir: The run directory. It must not hold a run. Under Dragon across nodes, it must be on a
            filesystem every node shares.
        populations: How many populations the agents are split into.
        population: How each population runs. The campaign sets `share` and `host` for each
            population, `gpus` when `simulation_gpus` is set, and under Dragon `backend` and `otel`.
        mcp_clients: MCP clients per tool service; a service has at least one per MCP server.
        mcp_per_client: Calls in flight on each MCP client.
        service_timeout_s: Seconds the tool services get to report that they are ready
            (`Campaign.start_services`), and again that they are done (`Campaign.stop_services`).
        runtime: Where the store, the tool services and the populations run. `"local"`: the store in
            memory, the tool services as threads on `queue.Queue`s, the populations as AsyncFlow blocks
            in the mini-app's process. `"dragon"`: the store on RaDEX, the tool services as Dragon
            processes on Dragon queues, and each population as an AsyncFlow function task that
            RHAPSODY's native backend starts as a Dragon process of its own; the mini-app's engine
            must then run on RHAPSODY's native backend.
        mcp_servers: How many MCP servers the application starts (`AgentDefinition.services`).
        toolservices: The most tool services: one per population, up to this many. Population `i`
            uses service `i mod min(toolservices, populations)`.
        telemetry: Flowgentic's OpenTelemetry export, configured in every process that runs agents.
            The default keeps a tenth of the agents' spans; `Telemetry.every_span()` keeps every
            span, for runs that compare spans with calls. None: the campaign configures none. Locally
            the script may then configure OpenTelemetry itself; under Dragon the populations export
            nothing, and the run checks neither the export nor what reads it (the fleets' calls, the
            tokens).
        timeout_s: Seconds the populations get, all together. Past them they are cancelled and
            `Campaign.run` raises `TimeoutError`. None: no limit.
        cancel_grace_s: Seconds cancelled populations get to end, after which the campaign stops
            waiting for them.
        store_managers: Under Dragon, RaDEX's managers on every node.
        store_manager_gib: Under Dragon, each RaDEX manager's memory in GiB, at most 2.
        store_timeout_s: Under Dragon, the store's timeout, Dragon's DDict `timeout`, in seconds. Each
            of a RaDEX manager's sends and receives waits at most this long: a manager whose reply
            waits on a client that stopped reading, as on a slow node, gives up on it and serves its
            other clients. Keep it below the clients' own timeout, 30 s in Flowgentic's
            `RadexStore`, which it does not change, so that a stuck manager frees itself before its
            other clients give up. Dragon bounds the store's start with it too: give a larger
            allocation more if its start fails (`start_services` raises `TimeoutError`). None: no
            limit, Dragon's default.
        simulation_gpus: The simulations' GPUs on each node, as the job numbers them on that node,
            shared among the populations on the node. None: CPUs. `"all"`: every GPU the job has on
            each node, when the model servers run in a job of their own. A list: the same GPUs on
            every node, those the model servers leave in this job. A dict, from node to `"all"` or a
            list: per node, naming every node that runs populations.
        calls: How the agents call each other (`autonmi.calls`): each population then answers calls
            through an a2a-hpc endpoint and makes its agents' calls through an a2a-hpc client, and
            the definition must have `can_be_called`. None: the agents do not call each other.
        agents_may_miss: The share of the agents, from 0 to 1, that a check of the agents one by one
            may find at fault and still pass (`Check.missed`): `every_done_agent_has_its_result`,
            and those of the application's checks that count their agents. 0: every agent must
            pass. With a model server, some agents end without their result or with a wrong one.
    """

    run_dir: str
    populations: int = 1
    population: PopulationConfig = field(default_factory=PopulationConfig)
    mcp_clients: int = 8
    mcp_per_client: int = 16
    service_timeout_s: float = 120.0
    runtime: str = "local"
    mcp_servers: int = 4
    toolservices: int = 8
    telemetry: Telemetry | None = field(default_factory=Telemetry)
    timeout_s: float | None = None
    cancel_grace_s: float = 60.0
    store_managers: int = 4
    store_manager_gib: float = 2.0
    store_timeout_s: float | None = STORE_TIMEOUT_S
    simulation_gpus: list[int] | str | dict[str, list[int] | str] | None = None
    calls: Calls | None = None
    agents_may_miss: float = 0.0


class Campaign:
    """An application's agents, run as populations on a mini-app's AsyncFlow engine.

    A campaign's life is five calls, in this order: `start_services`, `run`, `stop_services`, `check`
    and `close`. Call `close` whatever happened before, in a `finally`. A run directory holds one
    campaign.

    Constructing a campaign starts no service and no population, but it has side effects. It
    creates `run_dir`, writes `campaign.json` (the application's name, its knobs, the configuration,
    and the engine's `uid` as `session`), and gives `app` the run's parameters. Locally, with
    `config.telemetry` set, it configures this process's OpenTelemetry SDK
    (`autonmi.telemetry.configure`) to export into `run_dir/otel/`, until `close` shuts the export
    down. A process's SDK is configured once: when it already is, by the script or by an earlier
    campaign, the campaign warns and leaves it, and the run checks an export only if `run_dir/otel/`
    holds one. Under Dragon each population configures its own export, in its own process, into
    `run_dir/otel/<population>/`.

    Examples:
        In a mini-app's script, which owns `flow` and `app`, and shuts them down:

        ```python
        campaign = Campaign(flow, definition, CampaignConfig(run_dir="runs/a"), app=app)
        try:
            await campaign.start_services()
            await campaign.run()
            await campaign.stop_services()
            ok = campaign.check()
        finally:
            await campaign.close()
        ```

    Args:
        flow: The mini-app's engine. The campaign adds one node per population to its graph, and
            neither starts it nor shuts it down.
        definition: The application.
        config: The campaign's settings.
        app: The run's wfMiniAPI `MiniApp`. None: each population verifies its own telemetry, `check`
            adds the check `population_telemetry_complete`, and nothing assembles the run.

    Raises:
        ValueError: `run_dir` already holds a run (`campaign.json`, `app/`, `populations/` or
            `otel/`); `runtime` is neither `"local"` nor `"dragon"`; with `calls`, the definition
            has no `can_be_called`; under Dragon, `store_manager_gib` is over 2, or
            `store_timeout_s` is neither None nor a positive number; or, with remote-side
            populations (`population.remote`), a setting they cannot run with
            (`autonmi.remote.check_campaign`).
        NotImplementedError: Remote-side populations with the runtime `"dragon"`, which is not wired in
            yet (Dragon's engine runs with the runtime `"local"`, under the Dragon launcher).
        ImportError: With `calls`, a2a-hpc is missing, or not a version AUTONMI supports; with
            remote-side populations, RHAPSODY's agent contract or Flowgentic's runner for remote
            agents is missing.

    Attributes:
        flow: The mini-app's engine.
        app: The run's `MiniApp`, or None.
        definition: The application.
        config: The campaign's settings.
        run_dir: `config.run_dir`, as a `Path`.
        runtime: The runtime `config.runtime` names. Its `nodes` are the runtime's nodes by
            hostname, the mini-app's first.
        store: The campaign's store in this process, a Flowgentic `KeyValueStore`: in memory, and
            under Dragon on RaDEX once `start_services` has started it.
        results: The populations' results, in order; empty until `run` returns.
        checks: The checks `check` made; empty until it runs.
        failure: Why the populations did not all end, as `run` wrote it into `app/failure.json`
            before it raised; None until then.
    """

    def __init__(
        self,
        flow: WorkflowEngine,
        definition: AgentDefinition,
        config: CampaignConfig,
        *,
        app: MiniApp | None = None,
    ) -> None:
        self.flow = flow
        self.app = app
        self.definition = definition
        self.config = config
        self.run_dir = Path(config.run_dir)
        held = [n for n in ("campaign.json", "app", "populations", "otel") if (self.run_dir / n).exists()]
        if held:
            raise ValueError(f"{self.run_dir} already holds a run ({', '.join(held)}): give a new run directory")
        if config.runtime not in ("local", "dragon"):
            raise ValueError(f"unknown runtime {config.runtime!r}")
        if not 0 <= config.agents_may_miss <= 1:
            raise ValueError(f"agents_may_miss is a share, from 0 to 1, not {config.agents_may_miss!r}")
        if config.population.remote is not None:
            _remote.check_campaign(config.population.remote, config)
        if config.calls is not None:
            if not callable(getattr(definition, "can_be_called", None)):
                raise ValueError(
                    "with calls, the definition needs can_be_called(agent_id): which ids other agents may call"
                )
            _calls.require_a2a_hpc()
        if config.population.remote is not None:
            _remote.require(config.population.remote)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.results: list[PopulationResult] = []
        self.checks: list[Check] = []
        self.failure: dict | None = None
        self._hosts: list[str | None] | None = None  # each population's node, once asked (placement)
        self._mcp_procs: list = []
        self._services: tuple | None = None  # (request queues, reply queues, control, count)
        self._agents: _remote.AgentService | None = None  # remote-side populations' agent backend
        self._otel_shutdown = None
        from autonmi._runtime import DragonRuntime, LocalRuntime

        if config.runtime == "dragon":
            self.runtime = DragonRuntime(
                managers=config.store_managers,
                manager_gib=config.store_manager_gib,
                timeout_s=config.store_timeout_s,
            )
        else:
            self.runtime = LocalRuntime()
        # the framework's store (`autonmi.store`): in memory locally; under Dragon, RaDEX, started
        # by start_services()
        self._store_spec = f"memory:{uuid.uuid4().hex}"
        from autonmi.store import open_store

        self.store = open_store(self._store_spec)
        (self.run_dir / "campaign.json").write_text(
            json.dumps(
                {
                    "application": definition.name,
                    "knobs": _plain(definition.knobs),
                    "config": asdict(config),
                    "session": getattr(flow, "uid", None),
                },
                indent=1,
                default=str,
            )
            + "\n"
        )
        if app is not None:
            app.parameters(
                {"application": definition.name, "knobs": _plain(definition.knobs), "config": asdict(config)}
            )
        if config.runtime == "local" and config.telemetry is not None:  # the populations run in this process
            from autonmi.telemetry import configure

            self._otel_shutdown = configure(self.run_dir, run_id=self.run_dir.name, settings=config.telemetry)

    # --- services --------------------------------------------------------------------------------

    async def start_services(self) -> None:
        """Start the store under Dragon, the agent backend, the application's MCP servers and the tool services.

        First refuse the node and GPU settings that cannot run, so that nothing has started when
        that raises. Then, under Dragon, start RaDEX, which becomes `store` and `store_spec`. With
        remote-side populations, start their agent backend in this process
        (`autonmi.remote.AgentService`, which writes into `run_dir/remote/`). Start the
        application's MCP servers (`definition.services(run_dir / "services", mcp_servers)`)
        and, when they have URLs, the tool services: one per population, up to `toolservices`. Wait
        for each tool service to report that it is ready. An application without MCP servers gets no
        tool service. What `definition.services` raises, this raises. Once it has returned, a failure
        leaves what has started running, for `close` to stop.

        Raises:
            RuntimeError: Under Dragon on several nodes, the populations have CPU workers and
                RHAPSODY's native backend has no `hosts=`; or a tool service failed as it started.
            ValueError: The GPU settings (`simulation_gpus`, `population.gpus`) do not hold on the
                runtime's nodes.
            TimeoutError: The tool services did not all report ready within `service_timeout_s`; or,
                under Dragon, the store failed to start within `store_timeout_s`.
        """
        dragon = self.config.runtime == "dragon"
        if dragon:
            _placement.check_nodes(self.runtime.nodes, self.config.population.workers)
        _placement.check_gpus(
            self.config.simulation_gpus, self.config.population.gpus, self._population_hosts(), dragon
        )
        if self.config.runtime == "dragon":
            from autonmi.store import open_store

            self._store_spec = await self.runtime.start_store()
            self.store = open_store(self._store_spec)
        if self.config.population.remote is not None:
            self._agents = _remote.AgentService(self.config.population.remote, self.run_dir / "remote")
            await self._agents.start()
        sdir = self.run_dir / "services"
        procs, urls = await asyncio.to_thread(self.definition.services, sdir, self.config.mcp_servers)
        self._mcp_procs = procs
        if not urls:
            return
        sdir.mkdir(parents=True, exist_ok=True)  # for the tool services' records, whatever the servers wrote
        from autonmi._toolservice import service_main

        n = self.config.populations
        services = max(1, min(self.config.toolservices, n))
        rt = self.runtime
        hosts = self._population_hosts()
        head = None if hosts[0] is None else rt.head  # on one node nothing is placed
        req_qs = [rt.queue(8192, host=head) for _ in range(services)]
        # every queue on the services' node: replies on the populations' own nodes, written there by
        # the services, wedged Dragon's TCP transport on those nodes once their populations ended
        reply_qs = [rt.queue(4096, host=head) for i in range(n)]
        control = _Control(rt.queue(256, host=head))
        self._services = (req_qs, reply_qs, control, services)  # before any starts: close stops them all
        for k in range(services):
            turn = k % len(urls)
            svc_cfg = {
                "index": k,
                "mcp_urls": urls[turn:] + urls[:turn],  # so that the services' first clients differ
                "clients": max(self.config.mcp_clients, len(urls)),
                "per_client": self.config.mcp_per_client,
                "times_path": str(sdir / f"toolservice-{k}-times.npy"),
            }
            rt.start(service_main, (svc_cfg, req_qs[k], reply_qs, control.q), f"toolservice-{k}", host=head)
        await control.expect("service-ready", services, self.config.service_timeout_s)

    async def stop_services(self) -> None:
        """Stop the agent backend, the tool services, then the application's MCP servers.

        The tool services stop even when the agent backend's stop fails, and the MCP servers even
        when what comes before fails. With remote-side populations, the agent backend stops first,
        with every agent still live. Call it once `run` has returned or raised. Each tool service
        reports its stats as it stops, and writes its calls' times into
        `run_dir/services/toolservice-<k>-times.npy`. Once every one has reported, write each one's
        stats into `run_dir/services/toolservice-<k>.json`; on a timeout or a failure, none is
        written. A second call does nothing: what did not stop is left to `close`.

        Raises:
            TimeoutError: The tool services did not all report done within `service_timeout_s`.
            RuntimeError: A tool service failed.
            BaseException: What stopping the agent backend's session raised (`AgentService.stop`): a
                cancellation, else the first error of a backend's shutdown or of the session's close.
        """
        try:
            try:
                if self._agents is not None:
                    agents, self._agents = self._agents, None
                    await agents.stop()
            finally:
                if self._services is not None:
                    from autonmi._toolservice import pack

                    req_qs, _, control, services = self._services
                    self._services = None
                    for q in req_qs:
                        q.put(pack(None))
                    done = await control.expect("service-done", services, self.config.service_timeout_s)
                    for msg in done:
                        k = msg[1].get("index", done.index(msg)) if isinstance(msg[1], dict) else done.index(msg)
                        (self.run_dir / "services" / f"toolservice-{k}.json").write_text(
                            json.dumps(msg[1], indent=1, default=str) + "\n"
                        )
        finally:
            if self._mcp_procs:
                from autonmi.mcp import stop_servers

                procs, self._mcp_procs = self._mcp_procs, []
                await asyncio.to_thread(stop_servers, procs)

    async def close(self) -> None:
        """Stop what still runs, and release what the campaign holds, whatever failed before.

        Stop the services if they still run (after a `start_services` or a `run` that raised), with
        a warning if they do not stop cleanly. Stop the runtime: join its threads or its Dragon
        processes, and under Dragon shut RaDEX down. Shut down the threads that ran store calls
        (`autonmi.store.awaited`), drop the in-memory store, and flush and shut down the
        OpenTelemetry export that construction configured. What stopping the runtime
        raises, `close` raises, once the store and the export are released.
        """
        try:
            if self._agents is not None or self._services is not None or self._mcp_procs:
                try:
                    await self.stop_services()
                except Exception:  # the runtime's stop below ends what is left
                    log.warning("the services did not stop cleanly", exc_info=True)
            await self.runtime.stop()
        finally:
            from autonmi.store import _close_threads, forget_store

            _close_threads()
            if self._store_spec.startswith("memory:"):
                forget_store(self._store_spec)
            if self._otel_shutdown is not None:
                self._otel_shutdown()
                self._otel_shutdown = None

    @property
    def store_spec(self) -> str:
        """The spec another process opens the campaign's store with (`autonmi.store.open_store`).

        `memory:<name>` locally, and under Dragon until `start_services` starts RaDEX; then
        `radex:<descriptor>`. A task of the mini-app's that reads what the agents stored opens it.
        """
        return self._store_spec

    def _service_of(self, index: int):
        """Return population `index`'s tool-service client, or what makes it; None without services.

        A population in this process gets the client; one in a process of its own gets its queues,
        `(requests, replies, index)`, and makes the client there.
        """
        if self._services is None:
            return None
        req_qs, reply_qs, _, services = self._services
        queues = (req_qs[index % services], reply_qs[index], index)
        if self.config.runtime == "dragon":
            return queues
        from flowgentic.tools.service import ToolServiceClient

        return ToolServiceClient(*queues)

    # --- the populations -------------------------------------------------------------------------

    async def run(self) -> list[PopulationResult]:
        """Run every agent to its end, one AsyncFlow node per population on the mini-app's engine.

        Split `definition.agents()` in order into `populations` contiguous parts, the first ones
        larger by one when the split is uneven, and run each part as a population: an AsyncFlow
        block in this process locally, an AsyncFlow function task in a Dragon process of its own
        under Dragon. With `app`, each population that keeps RHAPSODY's telemetry reports into its
        part of the run (`p000`, `p001`, ...). The populations write their rows and records into the run
        directory. Once every agent has ended, flush this process's OpenTelemetry export.

        The populations run as one. When one fails, or they outlast `timeout_s`, cancel the others,
        wait for them to end for at most `cancel_grace_s`, write why into `app/failure.json` (and
        every thread's stack into `campaign-stacks.txt` on a timeout), fail the run's check
        `every_population_ran` with `app`, and raise. Locally a cancelled population still waits for
        the simulations it has running, which a thread cannot stop: one still running after
        `cancel_grace_s` is listed as `abandoned` in `app/failure.json`, and runs on until they end.
        Under Dragon, RHAPSODY's native backend ends a cancelled population's process.

        With `calls`, mint the run's TLS and token material first, into `run_dir/calls/sec`, and
        meet the populations through the store (`autonmi.calls.coordinate`): publish the endpoint
        table once every population is ready, and tell them to stop once every one's agents have
        ended; record the endpoints, and when each step was taken, in `app/calls.json`. A
        population that puts no endpoint within `Calls.ready_timeout_s` fails the run as a failed
        population does. Delete the material once the populations have ended, whatever happened.

        Returns:
            The populations' results, in order; also kept in `results`.

        Raises:
            RuntimeError: A population failed. Its exception is the cause: the lowest-numbered
                population's, when several failed.
            TimeoutError: The populations outlasted `timeout_s`.
        """
        n = self.config.populations
        parts = _split(list(self.definition.agents()), n)
        pcfg = replace(self.config.population, share=1.0 / n)
        hosts = self._population_hosts()
        gpus = self._population_gpus(hosts)
        pcfgs = [replace(pcfg, host=hosts[i], gpus=gpus[i] if gpus is not None else pcfg.gpus) for i in range(n)]
        refs = [  # no part for a population without RHAPSODY's telemetry: the run then expects none
            self.app.part(f"p{i:03d}") if self.app is not None and pcfgs[i].rhapsody_telemetry else None
            for i in range(n)
        ]
        calls = self.config.calls
        if calls is not None:
            _calls.mint(self.run_dir, calls)
        try:
            if self.config.runtime == "dragon":
                results = await self._run_in_processes(parts, pcfgs, refs)
            else:
                results = await self._run_in_blocks(parts, pcfgs, refs)
        finally:
            if calls is not None:
                _calls.remove_material(self.run_dir)
        self.results = sorted(results, key=lambda r: r.index)
        from autonmi.telemetry import flush

        flush()  # every agent has ended: the OpenTelemetry export now holds the run's final counts
        return self.results

    # --- placement -------------------------------------------------------------------------------

    def _population_hosts(self) -> list[str | None]:
        """Each population's node (`autonmi._placement.population_hosts`), asked of the runtime once."""
        if self._hosts is None:
            nodes = self.runtime.nodes if self.config.runtime == "dragon" else []
            self._hosts = _placement.population_hosts(self.config.populations, nodes)
        return self._hosts

    def _population_gpus(self, hosts: list[str | None]) -> list[list[int]] | None:
        """Each population's GPUs (`autonmi._placement.population_gpus`); None on CPUs."""
        return _placement.population_gpus(
            self.config.simulation_gpus, self.config.population.gpus, hosts, self.config.runtime == "dragon"
        )

    async def _all_or_none(self, runs: list, ended: list | None = None) -> list:
        """Run every population to its end, or cancel them all when one fails or time runs out.

        When one fails, or `timeout_s` passes, cancel the others, wait for them to end (at most
        `cancel_grace_s`), record why in the run's report and raise: the services stop only once no
        population uses them. With `calls`, the calls' coordinator runs beside them, and its failure
        counts as a population's, under the name `calls`.

        `ended`, for populations in this process: per population, whether its block started, and
        a future set once its run has unwound. AsyncFlow's future for a block is done as soon as it
        is cancelled, before the block's own task has ended, so the wait is on these.
        """
        tasks = [asyncio.ensure_future(r) for r in runs]
        calls = self.config.calls
        coordinator = (
            asyncio.ensure_future(_calls.coordinate(self.store, len(runs), calls)) if calls is not None else None
        )
        watched = tasks if coordinator is None else [*tasks, coordinator]
        try:
            done, pending = await asyncio.wait(
                watched, timeout=self.config.timeout_s, return_when=asyncio.FIRST_EXCEPTION
            )
        except asyncio.CancelledError:
            for t in watched:
                t.cancel()
            raise
        failed = {
            i: (asyncio.CancelledError() if t.cancelled() else t.exception())
            for i, t in enumerate(tasks)
            if t in done and (t.cancelled() or t.exception() is not None)
        }
        lost_calls = (  # the coordinator failed: no table, so no population can go on
            coordinator.exception() if coordinator is not None and coordinator in done else None
        )
        if not failed and lost_calls is None and not pending:
            if coordinator is not None:  # the endpoints, and when each step was taken
                (self.run_dir / "app").mkdir(parents=True, exist_ok=True)
                record = json.dumps(coordinator.result(), indent=1, default=str)
                (self.run_dir / "app" / "calls.json").write_text(record + "\n")
            return [t.result() for t in tasks]
        if coordinator is not None and not coordinator.done():
            coordinator.cancel()
        pending = {t for t in pending if t is not coordinator}
        if pending and not failed and lost_calls is None:  # the run outlasted its time: where each thread is
            _dump_stacks(self.run_dir / "campaign-stacks.txt")
        for t in pending:
            t.cancel()
        waiting = [i for i, t in enumerate(tasks) if t in pending]
        if ended is not None:
            for _ in range(3):  # AsyncFlow cancels a block's own task from its future's callback
                await asyncio.sleep(0)
            waiting = [i for i in waiting if ended[i].started and not ended[i].future.done()]
            gone = [ended[i].future for i in waiting]
        else:
            gone = [tasks[i] for i in waiting]
        if gone:
            await asyncio.wait(gone, timeout=self.config.cancel_grace_s)
        unfinished = [f"p{i:03d}" for i, t in enumerate(tasks) if t in pending]
        abandoned = [f"p{i:03d}" for i in waiting if ended is not None and not ended[i].future.done()]
        reasons = {f"p{i:03d}": f"{type(e).__name__}: {e}"[:2000] for i, e in failed.items()}
        if lost_calls is not None:
            reasons["calls"] = f"{type(lost_calls).__name__}: {lost_calls}"[:2000]
        self.failure = {
            "failed": reasons,
            "cancelled": unfinished if reasons else [],
            "timed_out": [] if reasons else unfinished,
            "abandoned": abandoned,  # still running `cancel_grace_s` after they were cancelled
            "timeout_s": self.config.timeout_s,
        }
        (self.run_dir / "app").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "app" / "failure.json").write_text(json.dumps(self.failure, indent=1) + "\n")
        if self.app is not None:
            self.app.check("every_population_ran", ok=False, detail=self.failure)
        if failed:
            i, exc = next(iter(failed.items()))
            raise RuntimeError(f"population p{i:03d} failed: {type(exc).__name__}: {exc}") from exc
        if lost_calls is not None:
            raise RuntimeError(
                f"the calls' coordinator failed: {type(lost_calls).__name__}: {lost_calls}"
            ) from lost_calls
        raise TimeoutError(f"the populations ran past timeout_s={self.config.timeout_s}: {unfinished} cancelled")

    async def _run_in_blocks(
        self, parts: list[list[AgentSpec]], pcfgs: list[PopulationConfig], refs: list
    ) -> list[PopulationResult]:
        results: list[PopulationResult] = []
        loop = asyncio.get_running_loop()
        ended = [_Unwound(loop.create_future()) for _ in parts]

        @self.flow.block
        async def population(index: int) -> dict:
            ended[index].started = True
            try:
                return await one(index)
            finally:
                if not ended[index].future.done():
                    ended[index].future.set_result(None)

        async def one(index: int) -> dict:
            client = self._service_of(index)
            if client is not None:
                client.start()
            try:
                result = await run_population(
                    self.definition,
                    index,
                    parts[index],
                    self.run_dir,
                    pcfgs[index],
                    self.store,
                    self._store_spec,
                    client,
                    part=refs[index],
                    calls=self.config.calls,
                    agents=self._agents,
                )
            finally:
                if client is not None:
                    client.stop()
            results.append(result)
            return {"index": index, "agents": result.agents, "telemetry_complete": _complete(result)}

        # AsyncFlow types a decorated block as its decorator, so pyright misreads the call
        await self._all_or_none([population(i) for i in range(len(parts))], ended)  # pyright: ignore[reportArgumentType]
        return results

    async def _run_in_processes(
        self, parts: list[list[AgentSpec]], pcfgs: list[PopulationConfig], refs: list
    ) -> list[PopulationResult]:
        """Run each population as a function task, in a Dragon process of its own.

        RHAPSODY's native backend starts the process. Only plain values cross: the definition, the
        agents' specs, the population's settings, the store's spec, the tool service's queues and the
        part's ref.
        """
        definition, run_dir, store_spec, calls = self.definition, str(self.run_dir), self._store_spec, self.config.calls
        pcfg = pcfgs[0]
        if pcfg.executor is not None or pcfg.reuse_event_loop:
            log.warning(
                "under Dragon a population's simulations run on RHAPSODY's native backend: "
                "executor=%r and reuse_event_loop=%r are not used",
                pcfg.executor,
                pcfg.reuse_event_loop,
            )
        pcfgs = [replace(c, backend="dragon", otel=self.config.telemetry) for c in pcfgs]

        @self.flow.function_task
        async def population(
            index: int,
            specs: list[AgentSpec],
            service: tuple | None,
            ref: Any,
            task_description: dict = {"process_template": {}},  # noqa: B006 - AsyncFlow reads the default
        ) -> PopulationResult:
            cfg = pcfgs[index]
            return await run_population(
                definition, index, specs, run_dir, cfg, None, store_spec, service, part=ref, calls=calls
            )

        return await self._all_or_none(
            [
                # AsyncFlow types a decorated task as its decorator, so pyright misreads the call
                population(
                    i,
                    parts[i],  # pyright: ignore[reportCallIssue]
                    self._service_of(i),
                    refs[i],
                    task_description=_placement.on_node(pcfgs[i].host),
                )
                for i in range(len(parts))
            ]
        )

    def rows(self) -> list[dict]:
        """Return every agent's row, population by population; none unless `run` returned."""
        return [row for r in self.results for row in r.rows]

    # --- checks ----------------------------------------------------------------------------------

    def check(self) -> bool:
        """Check the run: the application's checks, then the campaign's own.

        The application's are `definition.verify(rows, store)`. The campaign's are
        `every_agent_has_a_row`, `every_done_agent_has_its_result`, without `app`
        `population_telemetry_complete`, with `calls` the checks of the calls
        (`autonmi.calls.checks`), and with remote-side populations their checks
        (`autonmi.remote.checks`). A check that counts the agents it found at fault (`Check.missed`)
        passes when it found at least one and `config.agents_may_miss` allows that many; its detail
        then gives the count, the allowance and what it found. Write them all into
        `app/checks.json`, with `missed` and `allowed` for the checks that count their agents,
        passed or failed, keep them in `checks`, and emit each as an `autonmi.Check` event on the
        engine's telemetry, when it has one. With `app`, register the run's components and checks
        with it, so that the run's `app.verify()` checks the whole run.

        Returns:
            Whether every check passed.
        """
        rows = self.rows()
        checks = list(self.definition.verify(rows, self.store))
        expected = [a.id for a in self.definition.agents()]
        got = [r.get("agent_id") for r in rows]
        missing, extra = sorted(set(expected) - set(got)), sorted(set(got) - set(expected))
        checks.append(
            Check(
                "every_agent_has_a_row",
                len(got) == len(expected) and not missing and not extra,
                {"rows": len(got), "agents": len(expected), "missing": missing[:20], "not_agents": extra[:20]},
            )
        )
        checks.append(_every_done_agent_has_its_result(rows))
        if self.config.calls is not None:
            checks += _calls.checks(self.run_dir)
        if self.config.population.remote is not None:
            checks += _remote.checks(self.results)
        if self.app is None:  # with a MiniApp, the run's verify() checks every population's part
            checks.append(
                Check(  # a population without RHAPSODY's telemetry has no checkpoint to check
                    "population_telemetry_complete",
                    all(_complete(r) for r in self.results if r.telemetry.get("rhapsody_telemetry") is not False),
                    {r.index: r.telemetry.get("reasons", []) for r in self.results},
                )
            )
        allowed = int(self.config.agents_may_miss * len(expected))
        self.checks = checks = [_within(c, allowed) for c in checks]
        out = [
            {"name": c.name, "ok": c.ok, "detail": c.detail}
            | ({} if c.missed is None else {"missed": c.missed, "allowed": allowed})
            for c in checks
        ]
        (self.run_dir / "app").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "app" / "checks.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        _emit_checks(self.flow, checks)
        if self.app is not None:
            self._register_with_the_run(checks)
        return all(c.ok for c in checks)

    def _register_with_the_run(self, checks: list[Check]) -> None:
        """Register the run's components and checks with `app`, for its `verify()` (`autonmi.assemble`)."""
        app = self.app
        telemetry = self.config.telemetry
        # Flowgentic's export: locally, whatever this run's directory holds (the campaign's, or the
        # script's own; none when another campaign of this process configured OpenTelemetry first);
        # under Dragon the populations', unless `telemetry=None`
        if self.config.runtime == "local":
            exported = any((self.run_dir / "otel").rglob("metrics.jsonl"))
        else:
            exported = telemetry is not None
        app.component("application", self.run_dir / "app", verify="autonmi.assemble:verify_rows")
        app.check("simulation_tasks_match_the_application", verify="autonmi.assemble:simulations_match")
        # remote-side agents' model calls are the engine's: no fleet counts them, and the rows' come
        # from the engine's usage, or from the turns' messages under "dragon-batch", which gives none, so neither the
        # fleets' calls nor the servers' tokens are compared
        fleets = self.config.population.remote is None
        if exported:
            verifier = "verify_sampled_export" if telemetry is not None and telemetry.sampled else "verify_export"
            app.component("flowgentic", self.run_dir / "otel", verify=f"autonmi.telemetry:{verifier}")
            if fleets:
                app.check("fleet_calls_match_the_rows", verify="autonmi.assemble:fleet_calls_match")
        if exported and fleets and (self.run_dir / "vllm" / "vllm.json").exists():  # the mini-app sampled the servers
            app.component("vllm", self.run_dir / "vllm", verify="autonmi.assemble:verify_vllm")
            app.check("tokens_match_the_servers", verify="autonmi.assemble:tokens_match_the_servers")
        for c in checks:  # the application's own, computed in the run
            app.check(c.name, ok=c.ok, detail=c.detail)


@dataclass
class _Unwound:
    """A population in this process: whether its block started, and a future set once it has unwound."""

    future: asyncio.Future
    started: bool = False


class _Control:
    """Reads the control queue the tool services report on: `(kind, ...)` messages."""

    def __init__(self, q: Any) -> None:
        self.q = q

    async def expect(self, kind: str, count: int, wait_s: float) -> list[tuple]:
        """Return the first `count` messages of `kind`, waiting at most `wait_s` for them all.

        Raises:
            TimeoutError: Fewer than `count` arrived within `wait_s`.
            RuntimeError: A service reported that it failed.
        """
        import queue as _queue
        import time

        got: list[tuple] = []
        end = time.monotonic() + wait_s
        while len(got) < count:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"waited {wait_s:.0f} s for {count} {kind!r}, got {len(got)}")
            try:
                msg = await asyncio.to_thread(self.q.get, True, min(left, 5.0))
            except _queue.Empty:
                continue
            except Exception as exc:  # Dragon's queues raise their own Empty
                if "Empty" in type(exc).__name__:
                    continue
                raise
            if msg[0].endswith("-failed"):
                raise RuntimeError(f"{msg[0]} {msg[1:]}"[:5000])
            if msg[0] == kind:
                got.append(msg)
        return got


def _dump_stacks(path: Path) -> None:
    """Write every thread's stack in this process into `path`.

    A population in a process of its own dumps its own, with `AUTONMI_STACKS`.
    """
    with open(path, "w") as f:
        faulthandler.dump_traceback(f, all_threads=True)


def _every_done_agent_has_its_result(rows: list[dict]) -> Check:
    """Check that no agent ended `done` without delivering its result (its row's `finished`).

    Such an agent stopped without reporting. An agent that failed, was cancelled or interrupted is
    not one of them; the detail names those too.
    """
    done_without = sorted(r["agent_id"] for r in rows if r.get("status") == "done" and not r.get("finished"))

    def ended(status: str) -> list[str]:
        return sorted(r["agent_id"] for r in rows if r.get("status") == status)

    detail = {
        "done_without_result": done_without[:20],
        "count": len(done_without),
        "failed": ended("failed")[:20],
        "cancelled": ended("cancelled")[:20],
        "interrupted": ended("interrupted")[:20],
    }
    return Check("every_done_agent_has_its_result", not done_without, detail, len(done_without))


def _within(check: Check, allowed: int) -> Check:
    """Return `check`, passed when it failed on at least one agent and at most `allowed` (`Check.missed`).

    A failed check that found no agent at fault (`missed` 0 or None) failed for another reason, and
    stays failed whatever the share.
    """
    if check.ok or check.missed is None or not 0 < check.missed <= allowed:
        return check
    return Check(check.name, True, {"missed": check.missed, "allowed": allowed, "found": check.detail}, check.missed)


def _split(items: list, populations: int) -> list[list]:
    """Split `items` into `populations` contiguous parts, in order, the first ones larger by one."""
    share, extra = divmod(len(items), populations)
    parts, first = [], 0
    for i in range(populations):
        count = share + (i < extra)
        parts.append(items[first : first + count])
        first += count
    return parts


def _complete(result: PopulationResult) -> bool:
    t = result.telemetry
    return bool(t.get("checked")) and bool(t.get("telemetry_complete"))


def _plain(obj: Any) -> Any:
    try:
        return asdict(obj)
    except TypeError:
        return obj


_CHECK = None


def _emit_checks(flow: WorkflowEngine, checks: list[Check]) -> None:
    """Emit each check as an `autonmi.Check` event on the engine's telemetry, while it still runs."""
    global _CHECK
    telemetry = getattr(flow, "telemetry", None)
    if telemetry is None:
        return
    from rhapsody.telemetry.events import define_event, make_event

    if _CHECK is None:
        _CHECK = define_event("autonmi.Check", check=str, ok=bool, detail=str)
    for c in checks:
        telemetry.emit(
            make_event(
                _CHECK,
                session_id=telemetry.session_id,
                backend="autonmi",
                check=c.name,
                ok=c.ok,
                detail=json.dumps(c.detail, default=str)[:2000],
            )
        )

"""A campaign: an application's agents, in populations, as nodes of the mini-app's AsyncFlow graph.

    campaign = Campaign(flow, definition, CampaignConfig(run_dir=...), app=app)
    await campaign.start_services()     # the store, the application's MCP servers, the tool services
    results = await campaign.run()      # one AsyncFlow node per population on the mini-app's engine
    await campaign.stop_services()
    ok = campaign.check()               # the application's checks, into the run's record
    await campaign.close()              # the store, the runtime's processes, the OpenTelemetry export

The mini-app's script owns the engine, its telemetry and its `MiniApp` (`app`), as workflow-mini-apps
requires; the campaign only adds nodes to that engine. Each population has its own engine for its
agents' tasks (`autonmi.population`), a part of the run: the campaign hands it a `PartRef` from the
run's `MiniApp`, and the population's own `MiniApp` reports into the run. The campaign also gives the
run's `MiniApp` its parameters, its components (Flowgentic's OpenTelemetry export, the application's
rows, and the model servers' counters when the mini-app sampled them) with their verifiers, and its
checks (`autonmi.assemble`), so the run's `app.verify()` assembles and checks the whole run.

The services and the store run as the demo runs them, through the runtimes it shares with the demo
(`autonmi.runtime`, `autonmi.store`, `autonmi.toolservice`):
- `"local"`: the store in memory, the tool services as threads on `queue.Queue`s, the populations as
  AsyncFlow blocks in the mini-app's process;
- `"dragon"`: RaDEX through RHAPSODY's `DragonDataBackend`, the tool services as Dragon processes
  on Dragon queues, and each population an AsyncFlow function task that RHAPSODY's native backend
  starts as a Dragon process of its own (`process_template={}`), with its engine on a native
  backend of its own. The mini-app's engine must then run on RHAPSODY's native backend too.
In both, the MCP servers are processes on 127.0.0.1 (`mcp_servers`, 4 as in the demo), and there is
one tool service per population, up to `toolservices` (population i uses service i mod S), each with
clients on every MCP server, the first one different for each, as in the demo. The services become
AsyncFlow services of the mini-app's graph once a backend implements service readiness.

Flowgentic's OpenTelemetry export (`autonmi.telemetry`, with `CampaignConfig.telemetry`) is configured
by the campaign: in the mini-app's process locally, and in each population's process under Dragon.

Under Dragon the campaign runs on every node of the runtime:
- the populations are placed on the nodes in contiguous blocks (`autonmi.runtime.assign_hosts`):
  each one's process runs on its node, and its engine's native backend keeps its workers there
  (RHAPSODY's `hosts=`);
- RaDEX's dictionary has `store_managers` managers on every node;
- the MCP servers and the tool services run on the mini-app's node (the services reach the servers
  on 127.0.0.1), and so do all their queues, the populations' replies included: populations put
  their requests and get their replies across the nodes. Replies on the populations' own nodes,
  written there by the services, wedged Dragon 0.15's TCP transport on those nodes as their
  populations ended (every 2-node run of 3,000 agents on rust);
- `simulation_gpus` names each node's GPUs (the job's numbering on that node), shared among the
  populations on that node, and each simulation is pinned to its node and GPU.
A population is placed through its task's `process_template` (a host policy, and `cwd` so that
RHAPSODY starts it as a process of its own, not in the mini-app's pool) until AsyncFlow's placement
keys can carry it. On one node nothing is placed, as before. Several nodes need RHAPSODY's native
backend with `hosts=`, unless every population is GPU-only (`workers=0`): without it each
population's backend would start its CPU workers on every node.

The populations run as one: when one fails, or the run outlasts `timeout_s`, the campaign cancels
the others, waits for them to end (at most `cancel_grace_s`), records why in the run's report, and
raises. Locally a cancelled population still waits for the simulations it has running, which a
thread cannot stop, so `timeout_s` bounds the run up to the longest of them. Under Dragon,
RHAPSODY's native backend ends a cancelled population's process.
"""

from __future__ import annotations

import asyncio
import faulthandler
import json
import logging
import os
import socket
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from autonmi import pools
from autonmi.agent import AgentDefinition, Check
from autonmi.population import PopulationConfig, PopulationResult, run_population
from autonmi.telemetry import Telemetry

log = logging.getLogger(__name__)


@dataclass
class CampaignConfig:
    run_dir: str
    populations: int = 1
    population: PopulationConfig = field(default_factory=PopulationConfig)
    mcp_clients: int = 8
    mcp_per_client: int = 16
    service_timeout_s: float = 120.0
    runtime: str = "local"  # or "dragon"
    mcp_servers: int = 4
    toolservices: int = 8
    # Flowgentic's OpenTelemetry export in every process that runs agents; the default samples a
    # tenth of the agents' spans, as at scale: Telemetry.every_span() for parity runs. None: locally,
    # the script configures OpenTelemetry itself; under Dragon the populations export nothing, and
    # the run then checks neither the export nor what reads it (the fleets' calls, the tokens)
    telemetry: Telemetry | None = field(default_factory=Telemetry)
    # the populations' time, all together; past it they are cancelled and the run fails. None: no limit
    timeout_s: float | None = None
    cancel_grace_s: float = 60.0  # how long cancelled populations get to end
    # the store under Dragon: RaDEX's managers, and each one's memory (at most 2 GiB)
    store_managers: int = 4
    store_manager_gib: float = 2.0
    # the simulations' GPUs on each node, as the job numbers them on that node, shared among the
    # populations on the node (autonmi.pools.split_gpus): None, CPUs; "all", every GPU the job has
    # on each node, when the model servers run in a job of their own; a list, the same GPUs on
    # every node, those the model servers leave in this job; or {node: "all" or a list}, per node,
    # naming every node that runs populations
    simulation_gpus: list[int] | str | dict[str, list[int] | str] | None = None


class Campaign:
    def __init__(self, flow, definition: AgentDefinition, config: CampaignConfig, *, app=None) -> None:
        self.flow = flow
        self.app = app  # the run's wfMiniAPI MiniApp; None: populations verify alone
        self.definition = definition
        self.config = config
        self.run_dir = Path(config.run_dir)
        held = [n for n in ("campaign.json", "app", "populations", "otel") if (self.run_dir / n).exists()]
        if held:
            raise ValueError(f"{self.run_dir} already holds a run ({', '.join(held)}): give a new run directory")
        if (config.population.model or {}).get("api_key"):
            raise ValueError("give the model servers' key as api_key_file: the settings go into the run's records")
        if config.runtime not in ("local", "dragon"):
            raise ValueError(f"unknown runtime {config.runtime!r}")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.results: list[PopulationResult] = []
        self.checks: list[Check] = []
        self.failure: dict | None = None  # why the populations did not all end, if they did not
        self._hosts: list[str | None] | None = None  # each population's node, once asked (placement)
        self._mcp_procs: list = []
        self._services: tuple | None = None  # (request queues, reply queues, control, count)
        self._otel_shutdown = None
        from autonmi.runtime import DragonRuntime, LocalRuntime

        if config.runtime == "dragon":
            self.runtime = DragonRuntime(managers=config.store_managers, manager_gib=config.store_manager_gib)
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
        """Start the store (under Dragon), the application's MCP servers and the tool services. First
        refuse what cannot run (`_check_nodes`, `_check_gpus`), so that nothing has started then."""
        if self.config.runtime == "dragon":
            self._check_nodes()
        self._check_gpus()
        if self.config.runtime == "dragon":
            from autonmi.store import open_store

            self._store_spec = await self.runtime.start_store()
            self.store = open_store(self._store_spec)
        sdir = self.run_dir / "services"
        procs, urls = await asyncio.to_thread(self.definition.services, sdir, self.config.mcp_servers)
        self._mcp_procs = procs
        if not urls:
            return
        from autonmi.toolservice import service_main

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
        self._services = (req_qs, reply_qs, control, services)
        await control.expect("service-ready", services, self.config.service_timeout_s)

    async def stop_services(self) -> None:
        """Stop the tool services, then the application's MCP servers, whatever fails before."""
        try:
            if self._services is not None:
                from autonmi.toolservice import pack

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
                from autonmi.toolservice import stop_servers

                procs, self._mcp_procs = self._mcp_procs, []
                await asyncio.to_thread(stop_servers, procs)

    async def close(self) -> None:
        """Stop the services if they still run (a script whose `start_services` failed half way),
        stop the runtime (join its processes, shut the store down: RaDEX under Dragon), and shut down
        the OpenTelemetry export the campaign configured."""
        try:
            if self._services is not None or self._mcp_procs:
                try:
                    await self.stop_services()
                except Exception:  # the runtime's stop below ends what is left
                    log.warning("the services did not stop cleanly", exc_info=True)
            await self.runtime.stop()
        finally:
            if self._store_spec.startswith("memory:"):
                from autonmi.store import forget_store

                forget_store(self._store_spec)
            if self._otel_shutdown is not None:
                self._otel_shutdown()
                self._otel_shutdown = None

    @property
    def store_spec(self) -> str:
        """How another process opens the campaign's store (`autonmi.store.open_store`): a task that
        reads the agents' reports, for example."""
        return self._store_spec

    def _service_of(self, index: int):
        """Population `index`'s tool-service client: made here for a population in this process,
        or as `(requests, replies, index)` for one in a process of its own, which makes it there."""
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
        """One AsyncFlow node per population, on the mini-app's engine; every agent to its end."""
        specs = list(self.definition.agents())
        n = self.config.populations
        share, extra = divmod(len(specs), n)
        parts, first = [], 0
        for i in range(n):
            count = share + (i < extra)
            parts.append(specs[first : first + count])
            first += count
        pcfg = replace(self.config.population, share=1.0 / n)
        hosts = self._population_hosts()
        gpus = self._population_gpus(hosts)
        pcfgs = [replace(pcfg, host=hosts[i], gpus=gpus[i] if gpus is not None else pcfg.gpus) for i in range(n)]
        refs = [  # no part for a population without RHAPSODY's telemetry: the run then expects none
            self.app.part(f"p{i:03d}") if self.app is not None and pcfgs[i].rhapsody_telemetry else None
            for i in range(n)
        ]
        if self.config.runtime == "dragon":
            results = await self._run_in_processes(parts, pcfgs, refs)
        else:
            results = await self._run_in_blocks(parts, pcfgs, refs)
        self.results = sorted(results, key=lambda r: r.index)
        from autonmi.telemetry import flush

        flush()  # every agent has ended: the OpenTelemetry export now holds the run's final counts
        return self.results

    # --- placement -------------------------------------------------------------------------------

    def _population_hosts(self) -> list[str | None]:
        """Each population's node: contiguous blocks over the Dragon runtime's nodes, the mini-app's
        first. None for every population locally and on one node, where nothing is placed."""
        if self._hosts is None:
            n = self.config.populations
            nodes = self.runtime.nodes if self.config.runtime == "dragon" else []
            if len(nodes) > 1:
                from autonmi.runtime import assign_hosts

                self._hosts = assign_hosts(n, nodes)
            else:
                self._hosts = [None] * n
        return self._hosts

    def _check_nodes(self) -> None:
        """Refuse a runtime of several nodes where the populations' backends cannot stay on their
        nodes: RHAPSODY's native backend without `hosts=` starts its CPU workers on every node."""
        nodes = self.runtime.nodes
        if len(nodes) < 2 or self.config.population.workers == 0 or pools.native_backend_takes_hosts():
            return
        raise RuntimeError(
            f"Dragon has {len(nodes)} nodes, and this RHAPSODY's DragonNativeExecutionBackend has no hosts=: "
            "each population's backend would start its CPU workers on every node. Install RHAPSODY with "
            "hosts= (rhapsody#169), or run GPU-only populations (population.workers=0)"
        )

    def _node_gpus(self, host: str | None) -> list[int] | None:
        """`simulation_gpus` on `host` (None: this node, locally or on one Dragon node), as GPU ids
        in the job's numbering on that node; None for CPUs."""
        want = self.config.simulation_gpus
        if want is None:
            return None
        dragon = self.config.runtime == "dragon"
        if isinstance(want, dict):
            node = host if host is not None else (pools.dragon_host() if dragon else socket.gethostname())
            if node not in want:
                raise ValueError(f"simulation_gpus names no GPUs for node {node!r}: it names {sorted(want)}")
            want = want[node]
        else:
            node = host
        where = f"node {node!r}" if node is not None else "this node"
        if want == "all":
            if dragon:
                found = pools.dragon_gpus(node if node is not None else pools.dragon_host())
            else:
                found = pools.local_gpus()
            if not found:
                raise ValueError(f"simulation_gpus='all', but the job has no GPU that can be found on {where}")
            return found
        if isinstance(want, str) or not want:
            raise ValueError(f"simulation_gpus for {where} is {want!r}: None, 'all', a list of GPU ids, or a dict")
        return [int(g) for g in want]

    def _population_gpus(self, hosts: list[str | None]) -> list[list[int]] | None:
        """Each population's GPUs: its node's simulation GPUs, shared among that node's populations
        (`pools.split_gpus`). None when the simulations run on CPUs."""
        if self.config.simulation_gpus is None:
            return None
        if self.config.population.gpus is not None:
            raise ValueError("give simulation_gpus or population.gpus, not both")
        on_node: dict[str | None, list[int]] = defaultdict(list)  # node -> its populations, in order
        for i, h in enumerate(hosts):
            on_node[h].append(i)
        out: list[list[int]] = [[] for _ in hosts]
        for h, members in on_node.items():
            node_gpus = self._node_gpus(h)
            for k, i in enumerate(members):
                out[i] = pools.split_gpus(node_gpus, k, len(members))
        return out

    def _check_gpus(self) -> None:
        """Refuse GPU settings that do not hold, before anything starts: what `_population_gpus`
        refuses (a node `simulation_gpus` does not name, `"all"` finding none on a node, both
        `simulation_gpus` and `population.gpus`) and, under Dragon, a GPU id that Dragon does not list
        on its population's node. Each population would refuse the last in its own process, once the
        store, the MCP servers, the tool services and every other population had started."""
        hosts = self._population_hosts()
        gpus = self._population_gpus(hosts)
        if gpus is None:
            gpus = [list(self.config.population.gpus or [])] * len(hosts)
        if self.config.runtime != "dragon":
            return
        on_node: dict[str | None, set[int]] = defaultdict(set)  # node -> its populations' GPUs
        for h, ids in zip(hosts, gpus):
            on_node[h].update(ids)
        for h, ids in on_node.items():
            if not ids:
                continue
            node = h if h is not None else pools.dragon_host()
            listed = pools.dragon_gpus(node)
            if wrong := sorted(ids - set(listed)):
                raise ValueError(f"node {node!r} has no GPU {wrong}: Dragon lists {listed} there")

    async def _all_or_none(self, runs: list, ended: list | None = None) -> list:
        """Every population's run to its end. When one fails, or `timeout_s` passes, cancel the
        others, wait for them to end (at most `cancel_grace_s`), record why in the run's report and
        raise: the services stop only once no population uses them.

        `ended`, for populations in this process: per population, whether its block started, and
        a future set once its run has unwound. AsyncFlow's future for a block is done as soon as it
        is cancelled, before the block's own task has ended, so the wait is on these."""
        tasks = [asyncio.ensure_future(r) for r in runs]
        try:
            done, pending = await asyncio.wait(
                tasks, timeout=self.config.timeout_s, return_when=asyncio.FIRST_EXCEPTION
            )
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
            raise
        failed = {
            i: (asyncio.CancelledError() if t.cancelled() else t.exception())
            for i, t in enumerate(tasks)
            if t in done and (t.cancelled() or t.exception() is not None)
        }
        if not failed and not pending:
            return [t.result() for t in tasks]
        if pending and not failed:  # the run outlasted its time: where each thread of this process is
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
        self.failure = {
            "failed": {f"p{i:03d}": f"{type(e).__name__}: {e}"[:2000] for i, e in failed.items()},
            "cancelled": unfinished if failed else [],
            "timed_out": [] if failed else unfinished,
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
        raise TimeoutError(f"the populations ran past timeout_s={self.config.timeout_s}: {unfinished} cancelled")

    async def _run_in_blocks(self, parts, pcfgs, refs) -> list[PopulationResult]:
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
                )
            finally:
                if client is not None:
                    client.stop()
            results.append(result)
            return {"index": index, "agents": result.agents, "telemetry_complete": _complete(result)}

        await self._all_or_none([population(i) for i in range(len(parts))], ended)
        return results

    async def _run_in_processes(self, parts, pcfgs, refs) -> list[PopulationResult]:
        """Each population as a function task that RHAPSODY's native backend starts as a Dragon
        process of its own. Only plain values cross: the definition, the agents' specs, the
        population's settings, the store's spec, the tool service's queues and the part's ref."""
        definition, run_dir, store_spec = self.definition, str(self.run_dir), self._store_spec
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
        async def population(index, specs, service, ref, task_description={"process_template": {}}):  # noqa: B006
            cfg = pcfgs[index]
            return await run_population(definition, index, specs, run_dir, cfg, None, store_spec, service, part=ref)

        return await self._all_or_none(
            [
                population(i, parts[i], self._service_of(i), refs[i], task_description=on_node(pcfgs[i].host))
                for i in range(len(parts))
            ]
        )

    def rows(self) -> list[dict]:
        return [row for r in self.results for row in r.rows]

    # --- checks ----------------------------------------------------------------------------------

    def check(self) -> bool:
        """The application's checks, and the campaign's own; written to the run and its telemetry."""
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
        if self.app is None:  # with a MiniApp, the run's verify() checks every population's part
            checks.append(
                Check(  # a population without RHAPSODY's telemetry has no checkpoint to check
                    "population_telemetry_complete",
                    all(_complete(r) for r in self.results if r.telemetry.get("rhapsody_telemetry") is not False),
                    {r.index: r.telemetry.get("reasons", []) for r in self.results},
                )
            )
        self.checks = checks
        out = [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in checks]
        (self.run_dir / "app").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "app" / "checks.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        _emit_checks(self.flow, checks)
        if self.app is not None:
            self._register_with_the_run(checks)
        return all(c.ok for c in checks)

    def _register_with_the_run(self, checks: list[Check]) -> None:
        """The run's components and checks, for the run's `app.verify()` (see `autonmi.assemble`)."""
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
        if exported:
            verifier = "verify_sampled_export" if telemetry is not None and telemetry.sampled else "verify_export"
            app.component("flowgentic", self.run_dir / "otel", verify=f"autonmi.telemetry:{verifier}")
            app.check("fleet_calls_match_the_rows", verify="autonmi.assemble:fleet_calls_match")
        if exported and (self.run_dir / "vllm" / "vllm.json").exists():  # the mini-app sampled the servers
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
    """Reads the control queue the tool services report on: `(kind, ...)` messages (the demo's
    `autonmi.demo.launch.campaign.Control`, kept here so that the framework does not import the demo's
    launcher)."""

    def __init__(self, q) -> None:
        self.q = q

    async def expect(self, kind: str, count: int, timeout: float) -> list[tuple]:
        import queue as _queue
        import time

        got: list[tuple] = []
        end = time.monotonic() + timeout
        while len(got) < count:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"waited {timeout:.0f} s for {count} {kind!r}, got {len(got)}")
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
    """Every thread's stack in this process into `path` (a population in a process of its own dumps
    its own with AUTONMI_STACKS)."""
    with open(path, "w") as f:
        faulthandler.dump_traceback(f, all_threads=True)


def _every_done_agent_has_its_result(rows: list[dict]) -> Check:
    """No agent ended `done` without delivering its result (its row's `finished`): it stopped
    without reporting. An agent that failed, was cancelled or interrupted is not one of them; the
    detail names those too."""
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
    return Check("every_done_agent_has_its_result", not done_without, detail)


def on_node(host: str | None) -> dict:
    """The AsyncFlow task description that starts a population as a Dragon process of its own on
    `host` (anywhere with None), on RHAPSODY's native backend.

    The process template holds the host's policy and `cwd`: a template that holds only a policy
    would send the task to the mini-app's pool of workers, not to a process of its own. This stands
    in for AsyncFlow's placement keys (radical.asyncflow#134): once a task can carry
    `placement={"host": host}`, the population's task can say it there, with `process_template={}`."""
    if host is None:
        return {"process_template": {}}
    from dragon.infrastructure.policy import Policy

    policy = Policy(placement=Policy.Placement.HOST_NAME, host_name=host)
    return {"process_template": {"policy": policy, "cwd": os.getcwd()}}


def _complete(result: PopulationResult) -> bool:
    t = result.telemetry
    return bool(t.get("checked")) and bool(t.get("telemetry_complete"))


def _plain(obj: Any) -> Any:
    try:
        return asdict(obj)
    except TypeError:
        return obj


_CHECK = None


def _emit_checks(flow, checks: list[Check]) -> None:
    """Each check as an `autonmi.Check` event in the mini-app's telemetry, while it still runs."""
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

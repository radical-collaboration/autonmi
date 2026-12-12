"""One population: a share of a campaign's agents, run together on an AsyncFlow engine of its own.

`run_population` runs a population's agents to their end with a `PopulationConfig`'s settings, and
returns a `PopulationResult`. The campaign calls it once per population.

Every task tool of the agents runs as a task of the population's engine, every model call goes
through the population's fleet (the application's stub, or model servers), and every MCP call
through a tool service. Locally a population runs in the mini-app's process, on RHAPSODY's Concurrent
backend. Under Dragon it runs in a Dragon process of its own, on RHAPSODY's native backend. A
remote-side population (`PopulationConfig.remote`) runs its agents on the campaign's agent backend
instead, which makes their model calls (`autonmi.remote`).
"""

from __future__ import annotations

import contextlib
import json
import logging
import socket
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from flowgentic.fleet import Fleet, RequestAdmission, TokenAdmission
from flowgentic.host import Agent, AgentHost, Collector, Finished, Stagger
from flowgentic.loop import LoopRunner
from flowgentic.tools import ToolRuntime

from autonmi import _placement, pools
from autonmi.agent import CALL_COUNTS, TASK_COUNTS, AgentDefinition, AgentSpec, PopulationContext
from autonmi.calls import Caller, Calls, serve
from autonmi.models import ModelSettings, _model_recovery, _model_transports
from autonmi.remote import RemoteAgents
from autonmi.scripted import ScriptedAgent, _ScriptRunner
from autonmi.store import awaited
from autonmi.telemetry import Telemetry

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from concurrent.futures import Executor

    from flowgentic.fleet import CallRecord, Reply
    from flowgentic.host import AgentResult, Step
    from flowgentic.tools import TaskRecord

__all__ = ["PopulationConfig", "PopulationResult", "run_population"]

log = logging.getLogger(__name__)


@dataclass
class PopulationConfig:
    """How each population of a campaign runs (`CampaignConfig.population`).

    The campaign gives each population a copy with `share`, `host` and `gpus` set for it, and under
    Dragon `backend` and `otel`. A setting applies to both backends and to both kinds of agent unless
    it says otherwise. "Locally" is the Concurrent backend, in the mini-app's process; "under Dragon"
    is RHAPSODY's native backend, in a Dragon process of the population's own.

    Attributes:
        workers: Simulation workers. Locally, the threads of the default pool, or the argument of
            `executor`'s factory; not used with `gpus`. Under Dragon, the native backend's CPU workers
            on each of its nodes; 0 starts none, for a population whose simulations all run on GPUs.
        stagger_batch: Agents the host starts at once in its first wave, which is up to `max_live`
            agents. Later agents start as places free up.
        stagger_interval_s: Seconds between the first wave's batches.
        gc_threshold: The cyclic garbage collector's first threshold while the agents run
            (Flowgentic's `Collector`).
        cap_requests: Requests in flight per model replica, split among the populations by `share`.
        cap_tokens: Tokens of live context in flight per model replica, split among the populations
            by `share`. 0: the fleet admits by `cap_requests` only.
        reply_reserve: Tokens the fleet adds to each call's estimate for its reply, when it admits by
            tokens.
        stub_replicas: Replicas of the application's stub, `definition.stub(r)` for each `r`; without
            `model` only.
        share: This population's share of each replica's caps, in (0, 1]. The campaign sets it to
            1/n for n populations.
        resource_poll_interval: Seconds between the resource samples of RHAPSODY's telemetry.
        reuse_event_loop: Locally, one event loop per worker thread for the simulations, instead of
            one `asyncio.run` per task. It needs a RHAPSODY whose `ConcurrentExecutionBackend` takes
            `reuse_event_loop`; with another, the population raises `TypeError` as it starts. Not
            used under Dragon.
        backend: `"concurrent"`, RHAPSODY's Concurrent backend in this process, or `"dragon"`,
            RHAPSODY's native backend, for a population in a Dragon process of its own.
        executor: Locally, `"module:function"`: a function of `workers` that returns the simulations'
            executor, such as `"autonmi.pools:spawn_pool"` for spawned processes that see no GPU.
            None: a thread pool. Not with `gpus`; not used under Dragon.
        gpus: The population's GPUs, as the job numbers them on its node; each simulation's task runs
            on one of them. Locally, any number: one pool of `gpu_slots` spawned workers per GPU
            (`autonmi.pools.GpuPools`). Under Dragon, GPUs that Dragon lists on the population's
            node; a population of tool-calling agents takes one. None: no GPU; where the simulations
            run in processes of their own (under Dragon, or locally on a process pool), each task
            hides the GPUs from its worker. The campaign's `simulation_gpus` splits GPUs among the
            populations instead.
        gpu_slots: Simulations at once on each GPU; at least 1.
        host: Under Dragon on several nodes, the node the population runs on, set by the campaign:
            its process, its backend's workers and its GPUs are that node's. None: nothing is placed.
        retries: Scripted agents only. Runs again, at most, of a simulation whose worker died
            (`autonmi.pools.lost`), with the same call and arguments. A simulation's own errors
            never run again.
        max_retries: Scripted agents only. Runs again, at most, over all the population's agents;
            past it, a lost simulation gives no value: it fails its agent, or with
            `task_errors="value"` its step gets a `TaskFailed`. None: no cap. A population of
            tool-calling agents warns and does not use it.
        rhapsody_telemetry: RHAPSODY's telemetry for the population's engine, its checkpoint
            (`populations/p<index>/rhapsody/`) and the population's part of the run's `MiniApp`.
            False: none of them, and the run's checks leave the population's checkpoint out.
        node_samplers: Under Dragon, with `rhapsody_telemetry`: whether RHAPSODY's telemetry samples
            the nodes' resources, with one sampler process per node of the runtime. False: the
            checkpoint keeps its tasks' events and no node resources. None: yes without a `host`,
            no with one, where the mini-app's own engine samples every node.
        max_live: Agents live at once, suspended ones included. None: all of them.
        conversations: Tool-calling agents only. Whether the population writes the conversation of
            every agent that did not end `done` with its result (its row's `finished`) to
            `app/conversations-p<index>.jsonl`. It keeps every agent's messages until its agents
            have ended; not those of the runs it serves for calls (`calls`). Not with `remote`.
        model: The model servers (`autonmi.models.wait_for_servers`). None: the application's stub.
        otel: OpenTelemetry settings: the population configures an export with them in its process,
            into `otel/p<index>/`. The campaign sets them under Dragon, where that process is the
            population's own. None: the population configures none; locally the campaign configures
            one for its process.
        remote: Experimental. The agents run on the remote side, on the campaign's agent backend,
            which makes their model calls (`autonmi.remote.RemoteAgents`): not with `model`, `gpus`,
            `conversations` or scripted agents. None: on the local side, on Flowgentic's loop and
            the population's fleet.

    Raises:
        ValueError: `gpu_slots` is below 1; or `remote` with `model`, `gpus` or `conversations`.
    """

    workers: int = 8
    stagger_batch: int = 100
    stagger_interval_s: float = 0.5
    gc_threshold: int = 100_000
    cap_requests: int = 96
    cap_tokens: int = 235_000
    reply_reserve: int = 64
    stub_replicas: int = 1
    share: float = 1.0
    resource_poll_interval: float = 1.0
    reuse_event_loop: bool = False
    backend: Literal["concurrent", "dragon"] = "concurrent"
    executor: str | None = None
    gpus: list[int] | None = None
    gpu_slots: int = 1
    host: str | None = None
    retries: int = 2
    max_retries: int | None = None
    rhapsody_telemetry: bool = True
    node_samplers: bool | None = None
    max_live: int | None = None
    conversations: bool = False
    model: ModelSettings | None = None
    otel: Telemetry | None = None
    remote: RemoteAgents | None = None

    def __post_init__(self) -> None:
        if self.gpu_slots < 1:
            raise ValueError(f"gpu_slots is {self.gpu_slots}: at least one simulation at a time on each GPU")
        if self.remote is not None and self.model is not None:
            raise ValueError("remote-side agents' model calls go to the engine's pipelines: give no model")
        if self.remote is not None and self.gpus:
            raise ValueError("remote-side populations take no gpus yet")
        if self.remote is not None and self.conversations:
            raise ValueError(
                "remote-side agents' conversations are the engine's, and no runner here records them: "
                "give conversations=False"
            )


@dataclass
class PopulationResult:
    """One population's rows and stats, as `run_population` wrote them.

    Attributes:
        index: The population's index, as its files' names carry it.
        agents: How many agents it ran, whatever their end.
        rows: One row per agent, the application's fields and AUTONMI's (`autonmi.agent.ROW_FIELDS`),
            as in `app/agents-p<index>.jsonl`.
        stats: What `populations/p<index>/population.json` holds: the agents by how they ended, the
            host's states and loop lag, the runner's counts, the tasks, the fleet's calls, model
            outages, tasks lost to dead workers, the node the population ran on, its wall time and
            its process's CPU time, and with calls its `calls` section.
        telemetry: The check of the population's RHAPSODY telemetry, as in `stats["telemetry"]`:
            `checked`, and the report of its `MiniApp` part or of its checkpoint, or why it was not
            checked.
    """

    index: int
    agents: int
    rows: list[dict]
    stats: dict = field(default_factory=dict)
    telemetry: dict = field(default_factory=dict)


async def run_population(
    definition: AgentDefinition,
    index: int,
    specs: list[AgentSpec],
    run_dir: Path,
    cfg: PopulationConfig,
    store: Any,
    store_spec: str,
    service: Any = None,
    part: Any = None,
    calls: Calls | None = None,
    agents: Any = None,
) -> PopulationResult:
    """Run one population's agents to their end; write its rows and stats; return them.

    It builds the population's engine, its agent (`definition.build`, once), its fleet and its runner
    (Flowgentic's `LoopRunner` for a `ToolAgent`, AUTONMI's own for a `ScriptedAgent`), and runs
    every agent on Flowgentic's agent host. An agent's own failure ends that agent only: its row says
    so, and nothing raises. Once every agent has ended, it writes `app/agents-p<index>.jsonl` (the rows)
    and `populations/p<index>/population.json` (the stats) under `run_dir`, where `<index>` has three
    digits. With RHAPSODY's telemetry its engine's checkpoint is in `populations/p<index>/rhapsody/`.

    With `calls`, its agents call other agents of the campaign, and it answers their calls
    (`autonmi.calls`): runs that answer calls run on a host of their own beside the agents', behind
    an a2a-hpc endpoint, until every population's agents have ended. It writes their rows into
    `app/calls-p<index>.jsonl`, a record of each call its agents made into
    `populations/p<index>/calls-made.jsonl`, and adds `CALL_COUNTS` to its agents' rows.

    With `cfg.remote`, its agents run on the remote side (`autonmi.remote`): Flowgentic's runner for
    remote agents runs each one on the campaign's agent backend, `agents`, in place of the fleet and
    the loop. It adds `REMOTE_ROW_FIELDS` to its agents' rows, and a `remote` section to its stats.

    Whatever fails, it shuts down what it started, in order: the calls' client, endpoint and serving
    host, the fleet's transports, the engine (with its telemetry and its `MiniApp`), the
    OpenTelemetry export, the tool-service client, and last the Dragon queues it was handed, so that
    its process can exit.

    Args:
        definition: The application's agent definition: its `build` runs once, its `stub` once per
            stub replica, and its `rows` once every agent has ended, in this process.
        index: The population's index, which names its files and its agents' keys in the store.
        specs: The population's agents, started in this order.
        run_dir: The run's directory, under which the population writes.
        cfg: How the population runs: the campaign's copy for this population.
        store: The campaign's store. None: the population opens it from `store_spec`, as one in a
            process of its own does.
        store_spec: The store's spec (`autonmi.store.open_store`), which the agents' context carries.
        service: The tool-service client for the agents' MCP calls: a
            `flowgentic.tools.service.ToolServiceClient`, or the Dragon queues of one as
            `(requests, replies, index)`, which the population starts and stops itself. None: no
            tool service.
        part: The `PartRef` the run's `MiniApp` handed this population: the engine's own `MiniApp`
            reports into the run's. None: the population checks its checkpoint alone, with
            workflow-mini-apps' `verify_checkpoint` when it is installed.
        calls: How the campaign's agents call each other, set by the campaign from
            `CampaignConfig.calls`, which meets the populations through the store. None: they don't.
        agents: With `cfg.remote`, the campaign's agent backend, an `autonmi.remote.AgentService`
            that has started.

    Raises:
        ValueError: A setting the population cannot run with, among them: an unknown `backend`;
            locally, an `executor` with `gpus`, or one that is not `"module:function"`; a `part`
            without `rhapsody_telemetry`; for scripted agents, a negative `retries` or
            `max_retries`, or an unknown `task_errors`; under Dragon, a GPU that is not on the
            population's node, or several GPUs for tool-calling agents; with `cfg.remote`, no
            `agents`, a `backend` other than `"concurrent"`, `calls`, or tools Flowgentic's tool bridge
            refuses (an agent tool, an MCP tool without tool services). Flowgentic's fleet and host
            check `share`, the caps, `stub_replicas`, `reply_reserve`, `stagger_batch` and
            `gc_threshold` too.
        TypeError: `reuse_event_loop` on a RHAPSODY whose Concurrent backend does not take it; with
            `cfg.remote`, scripted agents.
        ImportError: With `cfg.remote`, agents with tools, and a Flowgentic without its tool bridge.
        OSError: With `cfg.remote` and agents with tools, the tool bridge cannot listen on
            `bridge_host`.
        RuntimeError: Under Dragon, the population runs on another node than its `host`, or with
            CPU workers on a RHAPSODY whose native backend cannot keep them to one node; with
            `cfg.remote` and agents with tools, the tool bridge's server ended as it started.
    """
    run_dir = Path(run_dir)
    if cfg.remote is not None:
        if agents is None:
            raise ValueError("a remote-side population needs the campaign's agent backend (agents)")
        if cfg.backend != "concurrent" or calls is not None:
            raise ValueError("a remote-side population runs in the campaign's process, and makes no calls")
    pdir = run_dir / "populations" / f"p{index:03d}"
    pdir.mkdir(parents=True, exist_ok=True)
    async with contextlib.AsyncExitStack() as stack:
        if isinstance(service, tuple):  # (requests, replies, index): Dragon queues, for a client made here
            stack.callback(_close_queues, service[:2])  # first in, so it runs last, whatever fails
            from flowgentic.tools.service import ToolServiceClient

            service = ToolServiceClient(*service)
            service.start()
            stack.callback(service.stop)
        if cfg.otel is not None:
            from autonmi.telemetry import configure

            # every agent has ended when it runs: the export holds the population's final counts
            stack.callback(configure(run_dir, run_id=run_dir.name, settings=cfg.otel, name=f"p{index:03d}"))
        if store is None:  # a population in its own process opens the store by its spec
            from autonmi.store import _close_threads, open_store

            store = open_store(store_spec)
            stack.callback(_close_threads)  # the store calls' threads, once every agent has ended
        engine = await _start_engine(stack, cfg, pdir, part)
        t0, cpu0 = time.time(), time.process_time()
        caller = Caller(definition, calls) if calls is not None else None
        pop = PopulationContext(
            index=index,
            agent_ids=[s.id for s in specs],
            store=store,
            store_spec=store_spec,
            run_dir=run_dir,
            knobs=definition.knobs,
            caller=caller,
        )
        async with engine.miniapp if engine.miniapp is not None else contextlib.nullcontext():
            agent = definition.build(pop)
            variants = None  # a scripted agent's simulation tool on each of the population's GPUs
            if cfg.gpus and cfg.backend == "dragon":
                agent, variants = _placement.on_dragon_gpus(agent, cfg.gpus, cfg.host)
            elif not cfg.gpus and (cfg.backend == "dragon" or isinstance(engine.executor, ProcessPoolExecutor)):
                agent = pools._without_gpus(agent)  # CPU simulations in processes of their own see no GPU
                if not isinstance(engine.executor, pools.SpawnPool | type(None)):
                    log.warning(
                        "population p%03d: the simulations on %s see no GPU (the GPU variables are emptied in "
                        "its workers); to run them on GPUs, give the population gpus (or the campaign "
                        "simulation_gpus)",
                        index,
                        type(engine.executor).__name__,
                    )
            runtime = ToolRuntime(service=service, engine=engine.flow, telemetry=engine.telemetry, order=agent.order)
            tasks: dict[str, Counter] = defaultdict(Counter)  # agent -> its tasks, by how each ended
            runtime.add_listener(lambda record: tasks[record.info.agent_id].update((record.outcome,)))
            lost_tasks: dict[str, int] = {}  # agent -> its tasks whose worker died

            def on_task(record: TaskRecord) -> None:
                if record.outcome == "error" and pools.lost(record.error):
                    lost_tasks[record.info.agent_id] = lost_tasks.get(record.info.agent_id, 0) + 1

            runtime.add_listener(on_task)
            if agent.on_task is not None:
                runtime.add_listener(agent.on_task)
            calls_of: dict[str, list] = {}  # agent -> [model calls, admission wait s, service s]
            fleet = recovery = side = conversations = None
            if cfg.remote is not None:  # the engine makes the model calls: no fleet
                from autonmi.remote import RemoteSide

                side = RemoteSide(agents, cfg.remote, agent, index, store, runtime)
                if side.bridge is not None:  # serves the agents' tools until they have stopped
                    await stack.enter_async_context(side.bridge)
                stack.push_async_callback(side.aclose)  # before the bridge closes and the engine stops
                runner = side.runner
            else:
                if cfg.model:  # the model job's servers, waited out when one goes away
                    replicas = _model_transports(cfg.model)
                    recovery = _model_recovery(cfg.model, replicas)
                else:
                    replicas, recovery = [definition.stub(r) for r in range(cfg.stub_replicas)], None
                stack.push_async_callback(_close_transports, replicas, recovery)
                fleet = Fleet(
                    replicas,
                    admission=TokenAdmission(cfg.cap_tokens, cfg.cap_requests)
                    if cfg.cap_tokens
                    else RequestAdmission(cfg.cap_requests),
                    share=cfg.share,
                    reply_reserve=cfg.reply_reserve,
                    recovery=recovery,
                    name=f"p{index:03d}",
                )

                def on_call(rec: CallRecord, reply: Reply) -> None:
                    c = calls_of.setdefault(rec.agent_id, [0, 0.0, 0.0])
                    c[0] += 1
                    c[1] += rec.wait_s
                    c[2] += rec.service_s
                    if agent.on_call is not None:
                        agent.on_call(rec, reply)

                fleet.add_listener(on_call)
                if isinstance(agent, ScriptedAgent):
                    runner = _ScriptRunner(
                        fleet,
                        agent,
                        runtime,
                        store,
                        key_prefix=f"script/p{index:03d}/",
                        retries=cfg.retries,
                        max_retries=cfg.max_retries,
                        variants=variants,
                        caller=caller,
                    )
                else:
                    if cfg.max_retries is not None:
                        log.warning(
                            "population p%03d: max_retries=%s is for scripted agents; a tool-calling agent's "
                            "model reads a lost simulation's failure, and may call again",
                            index,
                            cfg.max_retries,
                        )
                    if cfg.conversations:
                        conversations = _Conversations(agent.model_kwargs, pop.agent_ids)
                    runner = LoopRunner(
                        fleet,
                        agent.tools,
                        runtime=runtime,
                        store=store,
                        system_prompt=agent.system_prompt,
                        max_model_calls=agent.max_model_calls,
                        model_kwargs=agent.model_kwargs if conversations is None else conversations.model_kwargs,
                        key_prefix=f"loop/p{index:03d}/",
                    )
                    if agent.nudge is not None:
                        runner = _Nudged(runner, agent.nudge)
            outcomes: dict[str, dict] = {}

            def on_done(result: AgentResult, output: Any) -> None:
                if fleet is not None:
                    fleet.agent_done(result.id)
                outcomes[result.id] = {
                    "status": result.status,
                    "error": result.error,
                    "t_start": result.t_start,
                    "t_end": result.t_end,
                    "suspensions": result.suspensions,
                }
                if conversations is not None and result.status == "done":
                    conversations.messages[result.id] = output.messages  # all of them, a nudge's included
                if agent.on_done is not None:
                    agent.on_done(result, output)

            host = AgentHost(
                runner,
                max_live_agents=max(1, min(cfg.max_live or len(specs), len(specs))),
                stagger=Stagger(batch=cfg.stagger_batch, interval_s=cfg.stagger_interval_s),
                collector=Collector(threshold=cfg.gc_threshold),
                on_done=on_done,
            )
            served = None
            if caller is None:
                report = await host.run(Agent(s.id, s.input) for s in specs)
                if side is not None:  # every agent has ended: wait for their stops, for the stats
                    await side.aclose()
            else:
                serving = AgentHost(  # called runs: never behind the population's agents, nor staggered
                    runner,
                    max_live_agents=caller.calls.serving,
                    stagger=None,
                    collector=Collector(threshold=cfg.gc_threshold),
                    on_done=lambda result, _output: fleet.agent_done(result.id) if fleet is not None else None,
                )
                async with serve(index, run_dir, store, serving, definition, caller) as served:
                    report = await host.run(Agent(s.id, s.input) for s in specs)
                    await served.linger()

            def ours(run_id: str) -> dict:  # what AUTONMI adds to a run's row: its model calls and tasks
                n, wait, service_s = calls_of.get(run_id, [0, 0.0, 0.0])
                ended = tasks.get(run_id, {})
                model = (
                    side.row(run_id)
                    if side is not None
                    else {"model_calls": n, "model_wait_s": round(wait, 6), "model_service_s": round(service_s, 6)}
                )
                return {**model, **{name: ended.get(outcome, 0) for name, outcome in TASK_COUNTS.items()}}

            rows = definition.rows(pop)
            for row in rows:  # what every application's rows carry: the agent's end, its model calls and tasks
                row.update(outcomes.get(row["agent_id"], {}))
                row.update(ours(row["agent_id"]))
            called_rows: list[dict] = []
            if served is not None:
                made: dict[str, Counter] = defaultdict(Counter)  # caller -> its calls, by how each ended
                for record in served.caller.records:
                    made[record["caller"]][record["outcome"]] += 1
                called_rows = served.served.rows
                for row in called_rows:
                    row.update(ours(row["run_id"]))
                for row, run_id in [(r, r["agent_id"]) for r in rows] + [(r, r["run_id"]) for r in called_rows]:
                    ended = made.get(run_id, {})
                    row.update({name: ended.get(outcome, 0) for name, outcome in CALL_COUNTS.items()})
            stats = {
                "index": index,
                "agents": len(specs),
                "wall_s": round(time.time() - t0, 3),
                # the CPU seconds of the process over the same span: under Dragon the population's own,
                # locally the mini-app's, which every population shares
                "cpu_s": round(time.process_time() - cpu0, 3),
                "outcomes": report.outcomes,
                "errors": report.errors,
                "states": report.states,
                "loop_lag": report.loop_lag,
                "runner": runner.stats(),
                "tasks": runtime.stats(),
                "fleet_calls": sum(c[0] for c in calls_of.values()) if fleet is not None else None,
                "model_outages": recovery.stats() if recovery is not None else None,
                "lost_tasks": sum(lost_tasks.values()),
                "lost_tasks_by_agent": dict(sorted(lost_tasks.items())),
                "pool_replaced": getattr(engine.executor, "replaced", None),
                # where the population's process ran: across nodes, its node as Dragon names it (as the
                # runtime's nodes and simulation_gpus do; its backend checked it landed there); else this host
                "node": cfg.host or socket.gethostname(),
                "backend_nodes": _backend_nodes(engine.backend),  # where its engine's workers may run
            }
            if served is not None:
                stats["calls"] = served.stats()
            if side is not None:
                stats["remote"] = side.stats()
    if engine.miniapp is not None:
        stats["telemetry"] = {"checked": True, **engine.miniapp.report.to_dict()}
    elif not cfg.rhapsody_telemetry:
        stats["telemetry"] = {"checked": False, "rhapsody_telemetry": False}
    else:
        stats["telemetry"] = _verify(pdir / "rhapsody", engine.flow.uid)
    app = run_dir / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / f"agents-p{index:03d}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    if conversations is not None:
        (app / f"conversations-p{index:03d}.jsonl").write_text(
            "".join(json.dumps(r, default=str) + "\n" for r in conversations.of_those_that_missed(rows))
        )
    if served is not None:
        (app / f"calls-p{index:03d}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in called_rows))
        (pdir / "calls-made.jsonl").write_text(
            "".join(json.dumps(r, default=str) + "\n" for r in served.caller.records)
        )
    (pdir / "population.json").write_text(json.dumps(stats, indent=1, default=str) + "\n")
    if cfg.backend == "dragon":  # a process of its own; locally the mini-app's process has one timer
        _stacks_if_stuck(pdir / "stacks.txt")
    return PopulationResult(index, len(specs), rows, stats, stats["telemetry"])


@dataclass
class _Engine:
    """A population's engine, as far as it started: its backend, engine, telemetry and `MiniApp`."""

    backend: Any = None
    flow: Any = None
    telemetry: Any = None
    miniapp: Any = None
    executor: Any = None  # the Concurrent backend's

    async def stop(self) -> None:
        """Shut the engine down, then stop its telemetry, then verify its `MiniApp` part.

        Without an engine, it shuts the backend down instead. Each step runs whatever failed before it.
        """
        try:
            if self.flow is not None:
                await self.flow.shutdown()
            elif self.backend is not None:
                await self.backend.shutdown()
        finally:
            try:
                if self.telemetry is not None:
                    await self.telemetry.stop()
            finally:
                if self.miniapp is not None:
                    self.miniapp.verify()


async def _start_engine(stack: contextlib.AsyncExitStack, cfg: PopulationConfig, pdir: Path, part: Any) -> _Engine:
    """Start the population's engine on its backend, with its telemetry and its `MiniApp`.

    `stack` stops whatever of it started. Its working files (AsyncFlow's session directory) go under
    `pdir`.
    """
    from radical.asyncflow import WorkflowEngine

    engine = _Engine()
    stack.push_async_callback(engine.stop)
    if cfg.backend == "dragon":
        from rhapsody.backends import DragonNativeExecutionBackend

        engine.backend = await DragonNativeExecutionBackend(**_placement.native_backend_kwargs(cfg))
    elif cfg.backend == "concurrent":
        from rhapsody.backends import ConcurrentExecutionBackend

        options = {"reuse_event_loop": True} if cfg.reuse_event_loop else {}
        engine.executor = _executor(cfg)
        engine.backend = await ConcurrentExecutionBackend(engine.executor, **options)
    else:
        raise ValueError(f"unknown population backend {cfg.backend!r}")
    engine.flow = await WorkflowEngine.create(backend=engine.backend, work_dir=str(pdir))
    if not cfg.rhapsody_telemetry:
        if part is not None:
            raise ValueError("a population's part of the run's MiniApp needs its RHAPSODY telemetry")
        return engine
    if cfg.backend == "dragon" and not _placement.node_samplers(cfg):
        _placement.without_node_samplers()
    engine.telemetry = await engine.flow.start_telemetry(
        checkpoint_path=str(pdir / "rhapsody"), resource_poll_interval=cfg.resource_poll_interval
    )
    if part is not None:
        from wfMiniAPI.api import MiniApp

        engine.miniapp = MiniApp(engine.flow, engine.telemetry, part_of=part)
    return engine


async def _close_transports(replicas: list, recovery: Any) -> None:
    """Close the fleet's transports, those a recovery rebuilt included.

    An `HTTPTransport` holds an httpx client.
    """
    rebuilt = getattr(getattr(getattr(recovery, "check", None), "__self__", None), "transports", [])
    seen: set[int] = set()
    for t in [*replicas, *rebuilt]:
        close = getattr(t, "aclose", None)
        if close is None or id(t) in seen:
            continue
        seen.add(id(t))
        with contextlib.suppress(Exception):
            await close()


class _Conversations:
    """The messages of a population's tool-calling agents, for those that end without their result.

    An agent that ends `done` gives its messages with its output. One that fails gives none: for it,
    these are the messages of its last model call, which the runner passes to `model_kwargs`, and
    what the runner added to that list since (the model's reply, and its tools' results unless the
    agent suspended on them: the runner then goes on with the copy it saved in the store).

    Only the population's own agents are kept. The runs it serves for calls go through the same
    runner, under ids of their own (`<agent>@<uuid>`), and have no row to write them with.
    """

    def __init__(self, model_kwargs: Any, agent_ids: Iterable[str]) -> None:
        self._kwargs = model_kwargs
        self._ours = frozenset(agent_ids)
        self.messages: dict[str, list[dict]] = {}

    def model_kwargs(self, agent_id: str, messages: list[dict]) -> Any:
        """Keep the messages of the population's own agent; return the agent's `model_kwargs` for the call."""
        if agent_id in self._ours:
            self.messages[agent_id] = messages
        return self._kwargs(agent_id, messages) if callable(self._kwargs) else (self._kwargs or {})

    def of_those_that_missed(self, rows: list[dict]) -> list[dict]:
        """Return a record for each row's agent that did not end `done` with its result."""
        return [
            {
                "agent_id": r["agent_id"],
                "status": r.get("status"),
                "finished": bool(r.get("finished")),
                "error": r.get("error"),
                "messages": self.messages.get(r["agent_id"], []),
            }
            for r in rows
            if r.get("status") != "done" or not r.get("finished")
        ]


class _Nudged:
    """A loop runner whose agents are nudged once.

    When an agent ends, `nudge(agent id)` may give a message, and the agent goes on with its
    conversation and that message. Everything else is the runner's. The agent goes on where it ended,
    as the runner resumes a suspended agent: from its state in the store (its messages and its model
    calls so far), so that its model-call limit counts over its whole run, and its later tool calls
    are keyed after its earlier ones, never as one of them.
    """

    def __init__(self, runner: LoopRunner, nudge: Callable[[str], str | None]) -> None:
        self._runner = runner
        self._nudge = nudge
        self._nudged: set[str] = set()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._runner, name)

    async def start(self, agent: Agent) -> Step:
        return await self._after(agent, await self._runner.start(agent))

    async def resume(self, agent: Agent, done: dict) -> Step:
        return await self._after(agent, await self._runner.resume(agent, done))

    async def _after(self, agent: Agent, step: Step) -> Step:
        if not isinstance(step, Finished) or agent.id in self._nudged:
            return step
        text = self._nudge(agent.id)
        if not text:
            return step
        self._nudged.add(agent.id)
        out = step.output
        messages = [*out.messages, {"role": "user", "content": text}]
        # the state LoopRunner saves when an agent suspends; resume() reads it, goes on from its
        # model-call count with the runner's token, and deletes it when the agent ends
        state = {"messages": messages, "model_calls": out.model_calls}
        await awaited(self._runner.store, "put", self._runner.key(agent.id), state)
        return await self.resume(agent, {})


def _executor(cfg: PopulationConfig) -> Executor:
    """Return the simulations' executor on the Concurrent backend.

    It is the GPU pools with `cfg.gpus`, else `cfg.executor`'s, else a thread pool.
    """
    if cfg.gpus:
        if cfg.executor is not None:
            raise ValueError("a population with gpus runs its simulations on autonmi.pools.GpuPools: give no executor")
        return pools.GpuPools(cfg.gpus, cfg.gpu_slots)
    if cfg.executor is None:
        return ThreadPoolExecutor(max_workers=cfg.workers)
    import importlib

    module, _, name = cfg.executor.partition(":")
    if not name:
        raise ValueError(f"executor {cfg.executor!r} is not 'module:function'")
    return getattr(importlib.import_module(module), name)(cfg.workers)


def _backend_nodes(backend: Any) -> list | None:
    """Return the nodes the population's backend uses, as it lists them (`topology()`), or None."""
    try:
        return [t.get("id") for t in backend.topology()]
    except Exception:  # noqa: BLE001 - a backend without nodes to list
        return None


def _close_queues(queues: Iterable[Any], timeout: float = 30.0) -> None:
    """Close the Dragon queues this process was handed, now, while the process runs.

    A Dragon queue unpickled in a process holds a reference to its channels, and releases it (a
    Global Services request) when closed, or else in `__del__` at the process's exit. That request at
    interpreter exit can wait for good, and so can a task that waits for the process to exit.
    `close()` marks the queue closed before its request, so `__del__` at exit does nothing. Each close
    runs in a daemon thread, bounded by `timeout`: one that hangs does not hold the process, which
    has already used the queue for the last time.
    """
    import threading

    for q in queues:
        close = getattr(q, "close", None)
        if close is None:
            continue
        t = threading.Thread(target=close, name="close-dragon-queue", daemon=True)
        t.start()
        t.join(timeout)


def _stacks_if_stuck(path: Path) -> None:
    """Write every thread's stack into `path` every `AUTONMI_STACKS` seconds, while this process lives.

    Nothing happens without `AUTONMI_STACKS`. A population in a process of its own should exit right
    after it returns: the stacks show where one that does not is stuck. A thread of Python's writes
    them, so a process whose interpreter lock is never released writes none.
    """
    import os

    seconds = float(os.environ.get("AUTONMI_STACKS") or 0)
    if seconds <= 0:
        return
    import faulthandler
    import threading

    def dump() -> None:
        with open(path, "w") as f:
            while True:
                time.sleep(seconds)
                # under the interpreter lock: faulthandler.dump_traceback_later reads the frames of
                # running threads without it, and has ended processes with a segmentation fault
                faulthandler.dump_traceback(f, all_threads=True)

    threading.Thread(target=dump, name="stacks", daemon=True).start()


def _verify(checkpoint_dir: Path, session_id: str) -> dict:
    """Return the population checkpoint's completeness, by workflow-mini-apps' own check."""
    try:
        from wfMiniAPI.telemetry.verify import verify_checkpoint
    except ImportError:
        return {"checked": False, "why": "wfMiniAPI is not installed"}
    report = verify_checkpoint(checkpoint_dir, session_id)
    return {"checked": True, **report.to_dict()}

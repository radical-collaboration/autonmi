"""One population: a share of the campaign's agents, with an AsyncFlow engine of its own.

The population's engine runs its agents' task tools (Flowgentic's `ToolRuntime(engine=...)`), so
every simulation is an AsyncFlow task, and its RHAPSODY telemetry checkpoint lands in
`<run>/populations/p<index>/rhapsody/`. The agents run on Flowgentic's agent host and loop, their
model calls go through a fleet (the application's stub, or model servers), and their MCP calls
through the tool service.

Locally a population runs in the mini-app's process, as an AsyncFlow block of the mini-app's
engine, on RHAPSODY's Concurrent backend: what a laptop needs. Under Dragon (`backend="dragon"`) it
is an AsyncFlow task that RHAPSODY's native backend starts as a Dragon process of its own; there it
runs its engine on a native backend of its own, opens the store by its spec, starts its tool-service
client on the Dragon queues it was given, and writes its own OpenTelemetry export
(`<run>/otel/p<index>/`). The demo's agent processes run the same way, started by its launcher.
On a runtime of several nodes the campaign places it on a node (`host`): its backend's workers and
its GPUs are that node's.

The fleet is the application's stub, or (`model`) one Flowgentic `HTTPTransport` per vLLM server of
the model job, with the demo's settings (`autonmi.models.model_transports`).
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
from typing import Any

from flowgentic.fleet import Fleet, RequestAdmission, TokenAdmission
from flowgentic.host import Agent, AgentHost, Collector, Finished, Stagger
from flowgentic.loop import LoopRunner
from flowgentic.tools import ToolRuntime

from autonmi import pools
from autonmi.agent import AgentDefinition, AgentSpec, PopulationContext
from autonmi.models import model_recovery, model_transports
from autonmi.scripted import ScriptedAgent, ScriptRunner
from autonmi.telemetry import Telemetry

log = logging.getLogger(__name__)


@dataclass
class PopulationConfig:
    """How a population runs; the campaign's `execution` and `model` settings."""

    workers: int = 8
    stagger_batch: int = 100
    stagger_interval_s: float = 0.5
    gc_threshold: int = 100_000
    cap_requests: int = 96
    cap_tokens: int = 235_000
    reply_reserve: int = 64
    stub_replicas: int = 1
    share: float = 1.0  # this population's share of each replica's admission caps
    resource_poll_interval: float = 1.0
    # one event loop per worker thread for the simulation tasks, instead of asyncio.run per task
    # (RHAPSODY's ConcurrentExecutionBackend(reuse_event_loop=True), rhapsody#163; not released)
    reuse_event_loop: bool = False
    # "concurrent": a pool in this process (threads, or `executor`'s); "dragon": RHAPSODY's native
    # Dragon backend, with `workers` pool workers, in a population that runs as its own Dragon process
    backend: str = "concurrent"
    # with "concurrent": "module:function", a function of `workers` that returns the executor the
    # simulations run on, such as a pool of spawned processes for simulations that must not share
    # the agents' process (fusion's real evaluation); None: a thread pool
    executor: str | None = None
    # the GPUs this population's simulations run on, one GPU per task, as the job numbers them; None:
    # none. Locally any number: one pool of `gpu_slots` spawned workers per GPU. Under Dragon one GPU
    # of the population's node, for now, with RHAPSODY's `gpu_workers_per_set=gpu_slots`; set
    # `workers=0` when every simulation is on a GPU, so that no CPU workers start
    gpus: list[int] | None = None
    # simulations at once on each of the population's GPUs
    gpu_slots: int = 1
    # the Dragon node the population runs on, filled by the campaign when the runtime has several:
    # its process is placed there, its engine's native backend keeps its workers there (RHAPSODY's
    # hosts=), and its GPUs are that node's. None: one node, where nothing is placed
    host: str | None = None
    # a scripted agent's simulation whose worker died runs again, with the same call, at most so
    # many times (every simulation must be safe to run again); its own errors are not retried. Locally
    # a death fails every task in its pool, and each of those runs again too. Scripted agents only: a
    # tool-calling agent's model reads the failure, and may call again
    retries: int = 2
    # the runs again of the whole population, at most; past it a lost simulation fails its agent. None:
    # no cap. Scripted agents only
    max_retries: int | None = None
    # RHAPSODY's telemetry for the population's engine, its checkpoint, and its part of the run's
    # MiniApp; False: none of them, and the run's checks leave the population's checkpoint out
    rhapsody_telemetry: bool = True
    # with RHAPSODY's telemetry under Dragon: its node samplers (RHAPSODY's Dragon resource adapter,
    # a Dragon process group of one sampler per node of the runtime). False: the population's
    # checkpoint keeps its tasks' events but no node resources, which the mini-app's own engine
    # samples on every node. None: on one node yes; across nodes (a `host`) no: every population
    # would sample every node, P x N processes that duplicate the mini-app's samples
    node_samplers: bool | None = None
    # agents live at once, suspended ones included (Flowgentic's max_live_agents); None: all of them
    max_live: int | None = None
    # None: the application's stub. Otherwise an OpenAI-compatible fleet: `endpoints` (base URLs) or
    # `endpoints_file`, `api_key_file` (never the key itself: the settings go into the run's
    # records), `name`, `max_tokens`, `timeout_s`, `thinking_off` (chat-template arguments sent with
    # every call), `outage_s`, `poll_s`; see `autonmi.models`
    model: dict | None = None
    # configure OpenTelemetry in this process with these settings, into <run>/otel/p<index>/ (a
    # population in a process of its own; locally the campaign configures it once, in its process)
    otel: Telemetry | None = None

    def __post_init__(self) -> None:
        if self.gpu_slots < 1:
            raise ValueError(f"gpu_slots is {self.gpu_slots}: at least one simulation at a time on each GPU")


# the task counts every row carries, from the tool runtime's records: field, the record's outcome
TASK_OUTCOMES = (
    ("tasks_ok", "ok"),
    ("tasks_failed", "error"),
    ("tasks_cancelled", "cancelled"),
    ("tasks_refused", "refused"),
)


@dataclass
class PopulationResult:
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
) -> PopulationResult:
    """Run one population's agents to their end; write its rows and stats; return them.

    With `part` (the `PartRef` the run's `MiniApp` handed out), the population's engine gets a
    `MiniApp` of its own that reports into the run's, as workflow-mini-apps' runs of many engines
    do; without it, the population verifies its checkpoint alone.

    Whatever fails, the population shuts down what it started, in order: the fleet's transports, the
    engine (with its telemetry and its `MiniApp`), the OpenTelemetry export, the tool-service client,
    and last the Dragon queues it was handed, so that its process can exit.
    """
    run_dir = Path(run_dir)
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
            from autonmi.store import open_store

            store = open_store(store_spec)
        engine = await _start_engine(stack, cfg, pdir, part)
        t0 = time.time()
        pop = PopulationContext(
            index=index,
            agent_ids=[s.id for s in specs],
            store=store,
            store_spec=store_spec,
            run_dir=run_dir,
            knobs=definition.knobs,
        )
        async with engine.miniapp if engine.miniapp is not None else contextlib.nullcontext():
            agent = definition.build(pop)
            variants = None  # a scripted agent's simulation tool on each of the population's GPUs
            if cfg.gpus and cfg.backend == "dragon":
                agent, variants = pools.on_dragon_gpus(agent, cfg.gpus, cfg.host)
            elif not cfg.gpus and (cfg.backend == "dragon" or isinstance(engine.executor, ProcessPoolExecutor)):
                agent = pools.without_gpus(agent)  # CPU simulations in processes of their own see no GPU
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

            def on_task(record) -> None:
                if record.outcome == "error" and pools.lost(record.error):
                    lost_tasks[record.info.agent_id] = lost_tasks.get(record.info.agent_id, 0) + 1

            runtime.add_listener(on_task)
            if agent.on_task is not None:
                runtime.add_listener(agent.on_task)
            if cfg.model:  # the model job's servers, waited out when one goes away
                replicas = model_transports(cfg.model)
                recovery = model_recovery(cfg.model, replicas)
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
            calls: dict[str, list] = {}  # agent -> [calls, admission wait s, service s]

            def on_call(rec, reply) -> None:
                c = calls.setdefault(rec.agent_id, [0, 0.0, 0.0])
                c[0] += 1
                c[1] += rec.wait_s
                c[2] += rec.service_s
                if agent.on_call is not None:
                    agent.on_call(rec, reply)

            fleet.add_listener(on_call)
            if isinstance(agent, ScriptedAgent):
                runner = ScriptRunner(
                    fleet,
                    agent,
                    runtime,
                    store,
                    key_prefix=f"script/p{index:03d}/",
                    retries=cfg.retries,
                    max_retries=cfg.max_retries,
                    variants=variants,
                )
            else:
                if cfg.max_retries is not None:
                    log.warning(
                        "population p%03d: max_retries=%s is for scripted agents; a tool-calling agent's "
                        "model reads a lost simulation's failure, and may call again",
                        index,
                        cfg.max_retries,
                    )
                runner = LoopRunner(
                    fleet,
                    agent.tools,
                    runtime=runtime,
                    store=store,
                    system_prompt=agent.system_prompt,
                    max_model_calls=agent.max_model_calls,
                    model_kwargs=agent.model_kwargs,
                    key_prefix=f"loop/p{index:03d}/",
                )
                if agent.nudge is not None:
                    runner = _Nudged(runner, agent.nudge)
            outcomes: dict[str, dict] = {}

            def on_done(result, output) -> None:
                fleet.agent_done(result.id)
                outcomes[result.id] = {
                    "status": result.status,
                    "error": result.error,
                    "t_start": result.t_start,
                    "t_end": result.t_end,
                    "suspensions": result.suspensions,
                }
                if agent.on_done is not None:
                    agent.on_done(result, output)

            host = AgentHost(
                runner,
                max_live_agents=max(1, min(cfg.max_live or len(specs), len(specs))),
                stagger=Stagger(batch=cfg.stagger_batch, interval_s=cfg.stagger_interval_s),
                collector=Collector(threshold=cfg.gc_threshold),
                on_done=on_done,
            )
            report = await host.run(Agent(s.id, s.input) for s in specs)
            rows = definition.rows(pop)
            for row in rows:  # what every application's rows carry: the agent's end, its model calls and tasks
                row.update(outcomes.get(row["agent_id"], {}))
                n, wait, service_s = calls.get(row["agent_id"], [0, 0.0, 0.0])
                row.update(model_calls=n, model_wait_s=round(wait, 6), model_service_s=round(service_s, 6))
                ended = tasks.get(row["agent_id"], {})
                row.update({name: ended.get(outcome, 0) for name, outcome in TASK_OUTCOMES})
            stats = {
                "index": index,
                "agents": len(specs),
                "wall_s": round(time.time() - t0, 3),
                "outcomes": report.outcomes,
                "errors": report.errors,
                "states": report.states,
                "loop_lag": report.loop_lag,
                "runner": runner.stats(),
                "tasks": runtime.stats(),
                "fleet_calls": sum(c[0] for c in calls.values()),
                "model_outages": recovery.stats() if recovery is not None else None,
                "lost_tasks": sum(lost_tasks.values()),
                "lost_tasks_by_agent": dict(sorted(lost_tasks.items())),
                "pool_replaced": getattr(engine.executor, "replaced", None),
                # where the population's process ran: across nodes, its node as Dragon names it (as the
                # runtime's nodes and simulation_gpus do; its backend checked it landed there); else this host
                "node": cfg.host or socket.gethostname(),
                "backend_nodes": _backend_nodes(engine.backend),  # where its engine's workers may run
            }
    if engine.miniapp is not None:
        stats["telemetry"] = {"checked": True, **engine.miniapp.report.to_dict()}
    elif not cfg.rhapsody_telemetry:
        stats["telemetry"] = {"checked": False, "rhapsody_telemetry": False}
    else:
        stats["telemetry"] = _verify(pdir / "rhapsody", engine.flow.uid)
    app = run_dir / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / f"agents-p{index:03d}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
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
        """Shut the engine down (or its backend, if the engine never started), then stop its
        telemetry, then verify its `MiniApp` part: each step runs whatever failed before it."""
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
    """The population's engine on its backend, with its telemetry and its `MiniApp`; the stack stops
    whatever of it started. Its working files (AsyncFlow's session directory) go under `pdir`."""
    from radical.asyncflow import WorkflowEngine

    engine = _Engine()
    stack.push_async_callback(engine.stop)
    if cfg.backend == "dragon":
        from rhapsody.backends import DragonNativeExecutionBackend

        engine.backend = await DragonNativeExecutionBackend(**native_backend_kwargs(cfg))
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
    if cfg.backend == "dragon" and not node_samplers(cfg):
        _without_node_samplers()
    engine.telemetry = await engine.flow.start_telemetry(
        checkpoint_path=str(pdir / "rhapsody"), resource_poll_interval=cfg.resource_poll_interval
    )
    if part is not None:
        from wfMiniAPI.api import MiniApp

        engine.miniapp = MiniApp(engine.flow, engine.telemetry, part_of=part)
    return engine


def native_backend_kwargs(cfg: PopulationConfig) -> dict:
    """The population's RHAPSODY native backend: `workers` CPU workers and `gpu_slots` workers per
    GPU; with a `host`, on that node only, which must be the node this process runs on.

    `hosts=` keeps the backend's workers, its unplaced tasks and its process slots on the node;
    without it, each population's backend would start `workers` workers on every node of the
    runtime. A GPU-only population (`workers=0`) starts no CPU workers, so it does without."""
    kwargs: dict = {"workers_per_node": cfg.workers, "gpu_workers_per_set": cfg.gpu_slots}
    if cfg.host is None:
        return kwargs
    here = pools.dragon_host()
    if here != cfg.host:
        raise RuntimeError(f"population placed on {cfg.host!r} runs on {here!r}")
    if pools.native_backend_takes_hosts():
        kwargs["hosts"] = [cfg.host]
    elif cfg.workers:
        raise RuntimeError(
            "RHAPSODY's DragonNativeExecutionBackend has no hosts=: its CPU workers would start on every node"
        )
    return kwargs


def node_samplers(cfg: PopulationConfig) -> bool:
    """Whether the population's RHAPSODY telemetry samples the nodes: as asked, else only on one node."""
    return cfg.node_samplers if cfg.node_samplers is not None else cfg.host is None


def _without_node_samplers() -> None:
    """RHAPSODY's Dragon resource adapter, in this process, never starts its samplers.

    RHAPSODY attaches it to every Dragon backend's telemetry, with no option to leave it out; it
    starts a Dragon process group of one sampler per node of the runtime. Only for a population in
    a process of its own (under Dragon), where the population's backend is the only one."""
    from rhapsody.telemetry.adapters.dragon import DragonTelemetryAdapter

    DragonTelemetryAdapter.start = lambda self: None


async def _close_transports(replicas: list, recovery: Any) -> None:
    """Close the fleet's transports (an `HTTPTransport` holds an httpx client), those a recovery
    rebuilt included."""
    rebuilt = getattr(getattr(getattr(recovery, "check", None), "__self__", None), "transports", [])
    seen: set[int] = set()
    for t in [*replicas, *rebuilt]:
        close = getattr(t, "aclose", None)
        if close is None or id(t) in seen:
            continue
        seen.add(id(t))
        with contextlib.suppress(Exception):
            await close()


class _Nudged:
    """A loop runner whose agents are nudged once: when an agent ends, `nudge(agent id)` may give a
    message, and the agent goes on with its conversation and that message. Everything else is the
    runner's.

    The agent goes on where it ended, as the runner resumes a suspended agent: from its state in the
    store (its messages and its model calls so far), so that its model-call limit counts over its
    whole run, and its later tool calls are keyed after its earlier ones, never as one of them."""

    def __init__(self, runner, nudge) -> None:
        self._runner = runner
        self._nudge = nudge
        self._nudged: set[str] = set()

    def __getattr__(self, name: str):
        return getattr(self._runner, name)

    async def start(self, agent):
        return await self._after(agent, await self._runner.start(agent))

    async def resume(self, agent, done):
        return await self._after(agent, await self._runner.resume(agent, done))

    async def _after(self, agent, step):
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
        self._runner.store.put(self._runner.key(agent.id), {"messages": messages, "model_calls": out.model_calls})
        return await self.resume(agent, {})


def _executor(cfg: PopulationConfig):
    """The simulations' executor on the concurrent backend: `cfg.executor`'s, the GPU pools with
    `cfg.gpus`, or a thread pool."""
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
    """The nodes the population's backend uses, as it lists them (`topology()`), when it can."""
    try:
        return [t.get("id") for t in backend.topology()]
    except Exception:  # noqa: BLE001 - a backend without nodes to list
        return None


def _close_queues(queues, timeout: float = 30.0) -> None:
    """Close the Dragon queues this process was handed, now, while the process runs.

    A Dragon queue unpickled in a process holds a reference to its channels, and releases it (a
    Global Services request) when closed, or else in `__del__` at the process's exit. That request
    at interpreter exit can wait for good, and RHAPSODY's native backend before rhapsody#121's
    `41da6a8` reported a function task that runs as its own process only once the process exited,
    so the population's task would never end. `close()` marks the queue closed before its request, so `__del__` at exit
    does nothing. Each close runs in a daemon thread, bounded by `timeout`: one that hangs does not
    hold the process, which has already used the queue for the last time."""
    import threading

    for q in queues:
        close = getattr(q, "close", None)
        if close is None:
            continue
        t = threading.Thread(target=close, name="close-dragon-queue", daemon=True)
        t.start()
        t.join(timeout)


def _stacks_if_stuck(path: Path) -> None:
    """With AUTONMI_STACKS=<s> set: every thread's stack into `path` every s seconds from now, while
    this process lives. A population in a process of its own should exit right after it returns."""
    import os

    seconds = float(os.environ.get("AUTONMI_STACKS") or 0)
    if seconds > 0:
        import faulthandler

        faulthandler.dump_traceback_later(seconds, repeat=True, file=open(path, "w"))  # noqa: SIM115


def _verify(checkpoint_dir: Path, session_id: str) -> dict:
    """The population checkpoint's completeness, with workflow-mini-apps' own check."""
    try:
        from wfMiniAPI.telemetry.verify import verify_checkpoint
    except ImportError:
        return {"checked": False, "why": "wfMiniAPI is not installed"}
    report = verify_checkpoint(checkpoint_dir, session_id)
    return {"checked": True, **report.to_dict()}

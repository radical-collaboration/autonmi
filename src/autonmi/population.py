"""One population: a share of the campaign's agents, with an AsyncFlow engine of its own.

The population's engine runs its agents' task tools (Flowgentic's `ToolRuntime(engine=...)`), so
every simulation is an AsyncFlow task, and its RHAPSODY telemetry checkpoint lands in
`<run>/populations/p<index>/rhapsody/`. The agents run on Flowgentic's agent host and loop, their
model calls go through a fleet (the application's stub, or model servers), and their MCP calls
through the tool service.

Here a population runs in the mini-app's process, as an AsyncFlow block of the mini-app's engine,
on RHAPSODY's Concurrent backend: what a laptop needs. On Dragon a population becomes a task placed
on a node (the design's scale steps).
"""

from __future__ import annotations

import contextlib
import json
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flowgentic.fleet import Fleet, RequestAdmission, TokenAdmission
from flowgentic.host import Agent, AgentHost, Collector, Stagger
from flowgentic.loop import LoopRunner
from flowgentic.tools import ToolRuntime

from autonmi.agent import AgentDefinition, AgentSpec, PopulationContext
from autonmi.scripted import ScriptedAgent, ScriptRunner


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
    """
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import ConcurrentExecutionBackend

    if part is not None:
        from wfMiniAPI.api import MiniApp

    pdir = run_dir / "populations" / f"p{index:03d}"
    pdir.mkdir(parents=True, exist_ok=True)
    options = {"reuse_event_loop": True} if cfg.reuse_event_loop else {}
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=cfg.workers), **options)
    engine = await WorkflowEngine.create(backend=backend)
    telemetry = await engine.start_telemetry(
        checkpoint_path=str(pdir / "rhapsody"), resource_poll_interval=cfg.resource_poll_interval
    )
    pop = PopulationContext(
        index=index,
        agent_ids=[s.id for s in specs],
        store=store,
        store_spec=store_spec,
        run_dir=run_dir,
        knobs=definition.knobs,
    )
    t0 = time.time()
    miniapp = MiniApp(engine, telemetry, part_of=part) if part is not None else None
    try:
        async with miniapp if miniapp is not None else contextlib.nullcontext():
            agent = definition.build(pop)
            runtime = ToolRuntime(service=service, engine=engine, telemetry=telemetry, order=agent.order)
            if agent.on_task is not None:
                runtime.add_listener(agent.on_task)
            fleet = Fleet(
                [definition.stub(r) for r in range(cfg.stub_replicas)],
                admission=TokenAdmission(cfg.cap_tokens, cfg.cap_requests)
                if cfg.cap_tokens
                else RequestAdmission(cfg.cap_requests),
                share=cfg.share,
                reply_reserve=cfg.reply_reserve,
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
                runner = ScriptRunner(fleet, agent, runtime, store, key_prefix=f"script/p{index:03d}/")
            else:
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
                max_live_agents=max(1, len(specs)),
                stagger=Stagger(batch=cfg.stagger_batch, interval_s=cfg.stagger_interval_s),
                collector=Collector(threshold=cfg.gc_threshold),
                on_done=on_done,
            )
            report = await host.run(Agent(s.id, s.input) for s in specs)
            rows = definition.rows(pop)
            for row in rows:  # what every application's rows carry: the agent's end and its model calls
                row.update(outcomes.get(row["agent_id"], {}))
                n, wait, service_s = calls.get(row["agent_id"], [0, 0.0, 0.0])
                row.update(model_calls=n, model_wait_s=round(wait, 6), model_service_s=round(service_s, 6))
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
            }
    finally:
        try:
            await engine.shutdown()
        finally:
            await telemetry.stop()
            if miniapp is not None:
                miniapp.verify()
    if miniapp is not None:
        stats["telemetry"] = {"checked": True, **miniapp.report.to_dict()}
    else:
        stats["telemetry"] = _verify(pdir / "rhapsody", engine.uid)
    app = run_dir / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / f"agents-p{index:03d}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    (pdir / "population.json").write_text(json.dumps(stats, indent=1, default=str) + "\n")
    return PopulationResult(index, len(specs), rows, stats, stats["telemetry"])


def _verify(checkpoint_dir: Path, session_id: str) -> dict:
    """The population checkpoint's completeness, with workflow-mini-apps' own check."""
    try:
        from wfMiniAPI.telemetry.verify import verify_checkpoint
    except ImportError:
        return {"checked": False, "why": "wfMiniAPI is not installed"}
    report = verify_checkpoint(checkpoint_dir, session_id)
    return {"checked": True, **report.to_dict()}


def queues(n: int, maxsize: int = 4096) -> list[queue.Queue]:
    return [queue.Queue(maxsize) for _ in range(n)]

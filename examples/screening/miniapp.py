"""The screening benchmark as a workflow mini-app: an AsyncFlow application on AUTONMI.

    python examples/screening/miniapp.py --agents 200 --populations 1 --sim-median 0.05 --no-burn

The script has workflow-mini-apps' shape: it builds the engine and its telemetry, attaches
`wfMiniAPI.api.MiniApp`, runs the workflow inside it, and owns the shutdown. The workflow adds the
campaign's populations to the engine (one AsyncFlow block each, with an engine of their own for
their simulations), then ranks the candidates as an ordinary AsyncFlow task.

Writes `<run-dir>/`: `launcher/` (the mini-app's checkpoint and MiniApp's report), `populations/`
(each population's checkpoint and stats), `app/` (per-agent rows, checks, ranking), `services/`.
Exit status 0 when every check passes and the telemetry is complete.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from radical.asyncflow import WorkflowEngine
from rhapsody.backends import ConcurrentExecutionBackend
from wfMiniAPI.api import MiniApp

from autonmi import Campaign, CampaignConfig
from autonmi.apps.screening import Screening
from autonmi.population import PopulationConfig
from rascal.config import Benchmark
from rascal.launch.verify import rank, read_reports


def parse(argv=None) -> argparse.Namespace:
    d = Benchmark()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents", type=int, default=d.agents)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--populations", type=int, default=1)
    p.add_argument("--workers", type=int, default=8, help="simulation workers per population")
    p.add_argument(
        "--reuse-event-loop",
        action="store_true",
        help="one event loop per worker thread for simulation tasks (needs RHAPSODY with rhapsody#163)",
    )
    p.add_argument("--lookup-calls", type=int, default=d.lookup_calls)
    p.add_argument("--sims-per-agent", type=int, default=d.sims_per_agent)
    p.add_argument("--sim-median", type=float, default=d.sim_median_s)
    p.add_argument("--suspend-fraction", type=float, default=d.suspend_fraction)
    p.add_argument("--no-burn", dest="burn", action="store_false")
    p.add_argument("--stub-latency", type=float, default=0.0)
    p.add_argument("--stagger-batch", type=int, default=100)
    p.add_argument("--stagger-interval", type=float, default=0.5)
    p.add_argument("--run-dir", default=None)
    return p.parse_args(argv)


async def run_miniapp(cfg: argparse.Namespace, run_dir: Path) -> int:
    logger = logging.getLogger("screening")
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=4))
    flow = await WorkflowEngine.create(backend=backend)
    telemetry = await flow.start_telemetry(checkpoint_path=str(run_dir / "launcher"))
    app = MiniApp(flow, telemetry)
    ok = False
    try:
        async with app, flow.workflow_scope("screening"):
            ok = await miniapp_workflow(cfg, flow, run_dir, logger, app)
    finally:
        try:
            await flow.shutdown()
        finally:
            await telemetry.stop()
            app.verify()
    report = app.report
    print(
        f"[screening] checks {'pass' if ok and report.checks_pass else 'FAIL'}; telemetry "
        f"{'complete' if report.telemetry_complete else 'INCOMPLETE'}; {run_dir}",
        flush=True,
    )
    return 0 if ok and report.exit_hint == 0 else 1


async def miniapp_workflow(cfg, flow, run_dir: Path, logger, app) -> bool:
    bench = Benchmark(
        agents=cfg.agents,
        seed=cfg.seed,
        lookup_calls=cfg.lookup_calls,
        sims_per_agent=cfg.sims_per_agent,
        sim_median_s=cfg.sim_median,
        sim_burn=cfg.burn,
        suspend_fraction=cfg.suspend_fraction,
    )
    campaign = Campaign(
        flow,
        Screening(bench, stub_latency_s=cfg.stub_latency),
        CampaignConfig(
            run_dir=str(run_dir),
            populations=cfg.populations,
            population=PopulationConfig(
                workers=cfg.workers,
                stagger_batch=cfg.stagger_batch,
                stagger_interval_s=cfg.stagger_interval,
                reuse_event_loop=cfg.reuse_event_loop,
            ),
        ),
        app=app,
    )
    await campaign.start_services()
    try:
        t0 = time.time()
        await campaign.run()
        logger.info("campaign done in %.1f s", time.time() - t0)
    finally:
        await campaign.stop_services()

    @flow.function_task
    async def rank_candidates() -> list:
        return rank(read_reports(campaign.store, bench.agents))

    ranking = await rank_candidates()
    (run_dir / "app" / "ranking.json").write_text(json.dumps(ranking, indent=1) + "\n")
    return campaign.check()


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = parse(argv)
    run_dir = Path(cfg.run_dir or f"runs/screening-{cfg.agents}-{time.strftime('%Y%m%dT%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    from autonmi.assemble import assemble
    from autonmi.telemetry import configure

    shutdown = configure(run_dir, run_id=run_dir.name, interval_s=1.0)
    try:
        rc = asyncio.run(run_miniapp(cfg, run_dir))
    finally:
        shutdown()
    summary = assemble(run_dir)
    print(
        f"[screening] assembled: {summary['agents']} agents, {summary['simulations']} simulations, "
        f"{summary['model_calls']} model calls; checks {'pass' if summary['ok'] else 'FAIL'}",
        flush=True,
    )
    return rc or (0 if summary["ok"] else 1)


if __name__ == "__main__":
    sys.exit(main())

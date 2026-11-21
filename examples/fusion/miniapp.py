"""The fusion mini-app on AUTONMI: fusion's agents as scripted agents, in an AsyncFlow application.

    python examples/fusion/miniapp.py --agents 100 --preset smoke --sim fixture

The same shape as the screening mini-app: the script owns the engine, its telemetry and the
`MiniApp` attached to them; the campaign adds the populations; each population runs fusion's own
decision logic (`fusion_miniapp.decide`) as scripted agents, with `evaluate` as a task on the
population's engine. Writes `<run-dir>/app/agents-*.jsonl` with each agent's result as fusion
reports it.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from radical.asyncflow import WorkflowEngine
from rhapsody.backends import ConcurrentExecutionBackend
from wfMiniAPI.api import MiniApp

from autonmi import Campaign, CampaignConfig
from autonmi.apps.fusion import Fusion
from autonmi.population import PopulationConfig


async def run_miniapp(a, run_dir: Path) -> int:
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=4))
    flow = await WorkflowEngine.create(backend=backend)
    telemetry = await flow.start_telemetry(checkpoint_path=str(run_dir / "launcher"))
    app = MiniApp(flow, telemetry)
    ok = False
    try:
        async with app, flow.workflow_scope("fusion"):
            ok = await miniapp_workflow(a, flow, run_dir, app)
    finally:
        try:
            await flow.shutdown()
        finally:
            await telemetry.stop()
            app.verify()
    report = app.report
    print(
        f"[fusion] checks {'pass' if ok and report.checks_pass else 'FAIL'}; telemetry "
        f"{'complete' if report.telemetry_complete else 'INCOMPLETE'}"
    )
    return 0 if ok and report.exit_hint == 0 else 1


async def miniapp_workflow(a, flow, run_dir: Path, app) -> bool:
    from fusion_miniapp import knobs as knob_files

    campaign = Campaign(
        flow,
        Fusion(knob_files.load(preset=a.preset), agents=a.agents, sim=a.sim),
        CampaignConfig(
            run_dir=str(run_dir),
            populations=a.populations,
            population=PopulationConfig(workers=a.workers, stagger_batch=500, stagger_interval_s=0.01),
        ),
        app=app,
    )
    await campaign.start_services()
    try:
        await campaign.run()
    finally:
        await campaign.stop_services()
    return campaign.check()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents", type=int, default=None)
    p.add_argument("--preset", default="smoke")
    p.add_argument("--sim", choices=("fixture", "real"), default="fixture")
    p.add_argument("--populations", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--run-dir", default=None)
    a = p.parse_args(argv)
    run_dir = Path(a.run_dir or f"runs/fusion-{time.strftime('%Y%m%dT%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    from autonmi.assemble import assemble
    from autonmi.telemetry import configure

    shutdown = configure(run_dir, run_id=run_dir.name, interval_s=1.0)
    try:
        rc = asyncio.run(run_miniapp(a, run_dir))
    finally:
        shutdown()
    summary = assemble(run_dir)
    print(
        f"[fusion] assembled: {summary['agents']} agents, {summary['simulations']} simulations, "
        f"{summary['model_calls']} model calls; checks {'pass' if summary['ok'] else 'FAIL'}",
        flush=True,
    )
    return rc or (0 if summary["ok"] else 1)


if __name__ == "__main__":
    sys.exit(main())

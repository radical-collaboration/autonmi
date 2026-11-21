"""The screening benchmark as a workflow mini-app: an AsyncFlow application on AUTONMI.

    python examples/screening/miniapp.py --agents 200 --populations 1 --sim-median 0.05 --no-burn

    # under Dragon, as the demo runs: RaDEX, tool services and populations as Dragon processes
    python -m dragon -s examples/screening/miniapp.py --runtime dragon --populations 2 --workers 52 \
        --model openai --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key

The script has workflow-mini-apps' shape: it builds the engine and its telemetry, attaches
`wfMiniAPI.api.MiniApp`, runs the workflow inside it, and owns the shutdown. The workflow adds the
campaign's populations to the engine (one AsyncFlow node each, with an engine of their own for
their simulations), then ranks the candidates as an ordinary AsyncFlow task.

With `--runtime dragon` the mini-app's engine runs on RHAPSODY's native Dragon backend (2 pool
workers), and each population is a function task that backend starts as a Dragon process of its
own. With `--model openai` the fleet calls the model job's vLLM servers, with the demo's settings,
and the mini-app samples the servers' own counters over the campaign (the demo's `VllmSampler`),
so the run's checks can compare Flowgentic's token counts with the servers'.

Writes `<run-dir>/`: `launcher/` (the mini-app's checkpoint and MiniApp's report), `populations/`
(each population's checkpoint and stats), `app/` (per-agent rows, checks, ranking), `otel/`
(Flowgentic's export, one directory per population process under Dragon), `services/`, `vllm/`.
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
from wfMiniAPI.api import MiniApp

from autonmi import Campaign, CampaignConfig
from autonmi.apps.screening import Screening
from autonmi.population import PopulationConfig
from rascal.config import Benchmark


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
    p.add_argument("--runtime", choices=["local", "dragon"], default="local")
    p.add_argument("--mcp-servers", type=int, default=4)
    p.add_argument("--toolservices", type=int, default=8, help="at most one per population")
    p.add_argument("--lookup-calls", type=int, default=d.lookup_calls)
    p.add_argument("--sims-per-agent", type=int, default=d.sims_per_agent)
    p.add_argument("--sim-median", type=float, default=d.sim_median_s)
    p.add_argument("--suspend-fraction", type=float, default=d.suspend_fraction)
    p.add_argument("--no-burn", dest="burn", action="store_false")
    p.add_argument("--stub-latency", type=float, default=0.0)
    p.add_argument("--stagger-batch", type=int, default=100)
    p.add_argument("--stagger-interval", type=float, default=0.5)
    p.add_argument("--model", choices=["stub", "openai"], default="stub")
    p.add_argument("--endpoints-file", default=None, help="the model job's base URLs, one per line")
    p.add_argument("--api-key-file", default=None)
    p.add_argument("--model-name", default="Qwen3-8B")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--cap-tokens", type=int, default=235_000, help="admitted tokens per replica")
    p.add_argument("--cap-requests", type=int, default=96, help="admitted requests per replica")
    p.add_argument("--model-wait", type=float, default=1800.0, help="seconds to wait for the model servers")
    p.add_argument("--vllm-interval", type=float, default=2.0, help="seconds between samples of the servers")
    p.add_argument("--run-dir", default=None)
    return p.parse_args(argv)


async def make_engine(cfg: argparse.Namespace):
    if cfg.runtime == "dragon":
        from rhapsody.backends import DragonNativeExecutionBackend

        backend = await DragonNativeExecutionBackend(workers_per_node=2)
    else:
        from rhapsody.backends import ConcurrentExecutionBackend

        backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=4))
    return await WorkflowEngine.create(backend=backend)


async def run_miniapp(cfg: argparse.Namespace, run_dir: Path) -> int:
    logger = logging.getLogger("screening")
    flow = await make_engine(cfg)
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


async def wait_for_models(cfg: argparse.Namespace) -> dict:
    """The model job's servers, once every one answers `/health`: the fleet's settings (the demo's)."""
    from rascal.launch.campaign import _healthy

    path, end = Path(cfg.endpoints_file), time.monotonic() + cfg.model_wait
    while True:
        urls = [u.strip() for u in path.read_text().splitlines() if u.strip()] if path.exists() else []
        if urls and all([await asyncio.to_thread(_healthy, u) for u in urls]):
            break
        if time.monotonic() > end:
            raise TimeoutError(f"no healthy servers in {path} after {cfg.model_wait} s (last read: {urls})")
        await asyncio.sleep(5)
    return {  # the key stays in its file: these settings go into the run's records
        "endpoints": urls,
        "api_key_file": cfg.api_key_file,
        "name": cfg.model_name,
        "max_tokens": cfg.max_tokens,
        "timeout_s": 600.0,
        "thinking_off": {"enable_thinking": False},
    }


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
    model = await wait_for_models(cfg) if cfg.model == "openai" else None
    campaign = Campaign(
        flow,
        Screening(bench, stub_latency_s=cfg.stub_latency),
        CampaignConfig(
            run_dir=str(run_dir),
            populations=cfg.populations,
            runtime=cfg.runtime,
            mcp_servers=cfg.mcp_servers,
            toolservices=cfg.toolservices,
            population=PopulationConfig(
                workers=cfg.workers,
                stagger_batch=cfg.stagger_batch,
                stagger_interval_s=cfg.stagger_interval,
                reuse_event_loop=cfg.reuse_event_loop,
                cap_tokens=cfg.cap_tokens,
                cap_requests=cfg.cap_requests,
                model=model,
            ),
        ),
        app=app,
    )
    try:
        await campaign.start_services()
        sampler = None
        if model is not None:
            from rascal.telemetry.vllm import VllmSampler

            key = Path(cfg.api_key_file).read_text().strip() if cfg.api_key_file else None
            sampler = VllmSampler(model["endpoints"], key, cfg.vllm_interval)
            sampler.start()
        try:
            t0 = time.time()
            await campaign.run()
            logger.info("campaign done in %.1f s", time.time() - t0)
        finally:
            if sampler is not None:
                await asyncio.to_thread(sampler.stop)
                (run_dir / "vllm").mkdir(parents=True, exist_ok=True)
                (run_dir / "vllm" / "vllm.json").write_text(json.dumps(sampler.raw()) + "\n")
            await campaign.stop_services()

        @flow.function_task
        async def rank_candidates(store_spec: str, agents: int) -> list:
            from rascal.launch.verify import rank, read_reports
            from rascal.store import open_store

            return rank(read_reports(open_store(store_spec), agents))

        ranking = await rank_candidates(campaign._store_spec, bench.agents)
        (run_dir / "app" / "ranking.json").write_text(json.dumps(ranking, indent=1) + "\n")
        return campaign.check()
    finally:
        await campaign.close()


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = parse(argv)
    if cfg.model == "openai" and not cfg.endpoints_file:
        raise SystemExit("--model openai needs --endpoints-file")
    run_dir = Path(cfg.run_dir or f"runs/screening-{cfg.agents}-{time.strftime('%Y%m%dT%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    from autonmi.assemble import assemble
    from autonmi.telemetry import configure

    shutdown = configure(run_dir, run_id=run_dir.name, interval_s=1.0)
    import os

    if float(os.environ.get("AUTONMI_STACKS") or 0) > 0:  # every thread's stack, every s seconds
        import faulthandler

        stacks = open(run_dir / "launcher-stacks.txt", "w")  # noqa: SIM115
        faulthandler.dump_traceback_later(float(os.environ["AUTONMI_STACKS"]), repeat=True, file=stacks)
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

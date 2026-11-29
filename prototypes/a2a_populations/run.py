"""PROTOTYPE (A2A in populations): run the a2a toy as an AUTONMI campaign, locally or under Dragon, and report.

    python run.py --run-dir RUN [--runtime local|dragon] [--a2a table|hash|off] [knobs...]
    python -m dragon -s run.py --runtime dragon --run-dir RUN ...            # one node
    dragon -w slurm -t tcp --network-prefix RE run.py --runtime dragon ...   # several nodes

Writes RUN/report.json: the campaign's span, its checks, and per population its node, its endpoint,
its receiver, its calls (count, latency quantiles), its CPU and its a2a summary. The process ends with
`os._exit` once the report is written, as the repository's Dragon drivers do.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _quantiles(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    xs = sorted(xs)

    def q(p: float) -> float:
        return round(xs[min(len(xs) - 1, int(p * len(xs)))] * 1e3, 3)

    return {
        "n": len(xs),
        "mean_ms": round(statistics.fmean(xs) * 1e3, 3),
        "p50_ms": q(0.5),
        "p90_ms": q(0.9),
        "p99_ms": q(0.99),
        "max_ms": round(xs[-1] * 1e3, 3),
    }


async def main(a: argparse.Namespace) -> dict:
    sys.path.insert(0, str(HERE))
    import a2a_toy
    import cloudpickle

    from autonmi import Campaign, CampaignConfig
    from autonmi.population import PopulationConfig

    cloudpickle.register_pickle_by_value(a2a_toy)  # the population processes need not find the module
    toy = a2a_toy.A2AToy(
        a.agents,
        a.populations,
        callers=a.callers,
        calls=a.calls,
        delay_s=a.delay_s,
        shift=a.shift,
        quiet=tuple(a.quiet),
    )
    a2a = None
    if a.a2a != "off":
        a2a = {
            "placement": a.a2a,
            "tls": not a.no_tls,
            "jwt": not a.no_tls,
            "linger": not a.no_linger,
            "serve_slots": a.serve_slots,
            "deadline_s": a.deadline_s,
            "two_hosts": a.two_hosts,
            "loop": a.loop,
            "endpoint": {"timings": a.timings, "push_connections_per_receiver": a.push_connections},
            "client": {"timings": a.timings, "connections_per_endpoint": a.connections, "connect_timeout_s": a.connect_timeout_s},
        }
        if a.profile:
            a2a["profile_dir"] = str(Path(a.run_dir).resolve() / "profiles")
            Path(a2a["profile_dir"]).mkdir(parents=True, exist_ok=True)
    pcfg = PopulationConfig(
        workers=a.workers, stagger_interval_s=0.0, rhapsody_telemetry=False, a2a=a2a, max_live=a.max_live
    )
    run_dir = Path(a.run_dir)
    if a.runtime == "dragon":
        from radical.asyncflow import WorkflowEngine
        from rhapsody.backends import DragonNativeExecutionBackend

        os.environ["DRAGON_PATCH_MP"] = "True"  # importing RHAPSODY clears it
        backend = await DragonNativeExecutionBackend(workers_per_node=0)
    else:
        from radical.asyncflow import WorkflowEngine
        from rhapsody.backends import ConcurrentExecutionBackend

        backend = await ConcurrentExecutionBackend()
    flow = await WorkflowEngine.create(backend=backend, work_dir=str(run_dir))
    config = CampaignConfig(
        run_dir=str(run_dir),
        runtime=a.runtime,
        populations=a.populations,
        telemetry=None,
        population=pcfg,
        timeout_s=a.timeout_s,
    )
    campaign = Campaign(flow, toy, config)
    t = {}
    try:
        await campaign.start_services()
        hosts = campaign._population_hosts()
        t["run_start"] = time.time()
        results = await campaign.run()
        t["run_end"] = time.time()
        await campaign.stop_services()
        ok = campaign.check()
    finally:
        await campaign.close()
        await flow.shutdown()
    pops = []
    for r in results:
        s = r.stats.get("a2a") or {}
        lat = [c["s"] for row in r.rows for c in row["calls"]]
        pops.append(
            {
                "index": r.index,
                "host": hosts[r.index],
                "node": r.stats.get("node"),
                "agents": r.agents,
                "outcomes": r.stats.get("outcomes"),
                "wall_s": r.stats.get("wall_s"),
                "calls": _quantiles(lat),
                "failed_calls": sum(1 for row in r.rows for c in row["calls"] if not c["reply"].startswith("pong")),
                "a2a": {k: v for k, v in s.items() if k != "endpoint_summary"},
                "endpoint_summary": s.get("endpoint_summary"),
            }
        )
    return {
        "argv": sys.argv[1:],
        "ok": ok,
        "span_s": round(t["run_end"] - t["run_start"], 3),
        "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in campaign.checks],
        "nodes": campaign.runtime.nodes if a.runtime == "dragon" else None,
        "populations": pops,
    }


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--runtime", choices=("local", "dragon"), default="local")
    p.add_argument("--a2a", choices=("table", "hash", "off"), default="table")
    p.add_argument("--agents", type=int, default=16)
    p.add_argument("--populations", type=int, default=2)
    p.add_argument("--callers", type=float, default=1.0)
    p.add_argument("--calls", type=int, default=1)
    p.add_argument("--delay-s", type=float, default=0.0)
    p.add_argument("--shift", type=int, default=None)
    p.add_argument("--quiet", type=int, nargs="*", default=[])
    p.add_argument("--serve-slots", type=int, default=64)
    p.add_argument("--max-live", type=int, default=None)
    p.add_argument("--deadline-s", type=float, default=None)
    p.add_argument("--no-tls", action="store_true", help="TLS and the token off")
    p.add_argument("--no-linger", action="store_true")
    p.add_argument("--two-hosts", action="store_true", help="a second host per population for served runs")
    p.add_argument("--loop", choices=("asyncio", "uvloop"), default="asyncio", help="the populations' event loop")
    p.add_argument("--timings", action="store_true", help="a2a-hpc's phase timings, endpoint and client")
    p.add_argument("--profile", action="store_true", help="cProfile each population's agents phase")
    p.add_argument("--connections", type=int, default=64, help="client connections per endpoint")
    p.add_argument("--push-connections", type=int, default=16, help="endpoint push connections per receiver")
    p.add_argument("--connect-timeout-s", type=float, default=10.0, help="client connect and TLS handshake timeout")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout-s", type=float, default=900)
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse(sys.argv[1:])
    report = Path(args.run_dir) / "report.json"
    try:
        if args.loop == "uvloop" and args.runtime == "local":  # local populations run on the driver's loop
            import uvloop

            out = uvloop.run(main(args))
        else:
            out = asyncio.run(main(args))
    except BaseException as exc:  # noqa: BLE001 - the report carries the error
        out = {"argv": sys.argv[1:], "error": "".join(traceback.format_exception(exc))[-6000:]}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: out.get(k) for k in ("ok", "span_s", "checks", "error")}, indent=1, default=str))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

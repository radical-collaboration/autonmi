"""A campaign whose agents call each other, under Dragon, by hand on a cluster (`test_calls.py`):

    python -m dragon -s dragon_calls.py MODE REPORT [AGENTS [POPULATIONS [CALLS]]]
    dragon -w slurm -t tcp --network-prefix RE dragon_calls.py MODE REPORT [AGENTS [POPULATIONS [CALLS]]]

MODE is `scripted` (the conformance kit's `CallingToy`: each agent calls the next ones, CALLS
calls each, default 2, and each called run doubles its number in a simulation), `echo` (the same,
with called runs that reply at once: what calls themselves cost; CALLS 0 makes no call, the
baseline) or `tool` (`CallingToolToy`: each agent asks the next for its number). Each population is
a Dragon process of its own, which the campaign places over the runtime's nodes, with an a2a-hpc
endpoint and client, TLS and the token on.

`AUTONMI_CALLS` takes the campaign's `Calls` settings as JSON, such as
`{"serving": 64, "deadline_s": 30}`; `AUTONMI_MAX_LIVE` sets each population's `max_live`. The
report holds the runtime's nodes, each population's node, its endpoint and its calls' stats, the
calls made by outcome, the called runs by status, each population's wall and CPU seconds, and the
campaign's checks, the toy's `every_reply_is_right` among them. The process ends with `os._exit`
once the report is written, as `dragon_nodes.py` does.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path


async def main(mode: str, report: Path, args: list[str]) -> dict:
    from calls_toys import EchoToy
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import DragonNativeExecutionBackend

    from autonmi import Calls, Campaign, CampaignConfig
    from autonmi.conformance.toy import CallingToolToy, CallingToy
    from autonmi.population import PopulationConfig

    os.environ["DRAGON_PATCH_MP"] = "True"  # importing RHAPSODY clears it
    agents = int(args[0]) if args else 16
    populations = int(args[1]) if len(args) > 1 else 4
    k = int(args[2]) if len(args) > 2 else 2
    if mode == "scripted":
        toy = CallingToy(agents, calls=k)
    elif mode == "echo":
        toy = EchoToy(agents, calls=k)
    elif mode == "tool":
        toy = CallingToolToy(agents)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    settings = json.loads(os.environ.get("AUTONMI_CALLS", "{}"))
    calls = None if mode == "echo" and k == 0 else Calls(**settings)  # the baseline: no calls
    max_live = os.environ.get("AUTONMI_MAX_LIVE")
    pcfg = PopulationConfig(workers=2, stagger_interval_s=0.0, max_live=int(max_live) if max_live else None)
    run_dir = report.with_suffix(".run")
    backend = await DragonNativeExecutionBackend(workers_per_node=0)
    flow = await WorkflowEngine.create(backend=backend, work_dir=str(run_dir))
    config = CampaignConfig(
        run_dir=str(run_dir),
        runtime="dragon",
        populations=populations,
        telemetry=None,
        population=pcfg,
        timeout_s=900,
        calls=calls,
    )
    campaign = Campaign(flow, toy, config)
    t0 = time.time()
    try:
        await campaign.start_services()
        hosts = campaign._population_hosts()
        results = await campaign.run()
        span = time.time() - t0
        await campaign.stop_services()
        ok = campaign.check()
    finally:
        await campaign.close()
        await flow.shutdown()
    made = [json.loads(line) for p in sorted(run_dir.glob("populations/p*/calls-made.jsonl")) for line in p.open()]
    served = [json.loads(line) for p in sorted(run_dir.glob("app/calls-p*.jsonl")) for line in p.open()]
    return {
        "nodes": campaign.runtime.nodes,
        "ok": ok,
        "span_s": round(span, 2),
        "argv": [mode, *args],
        "calls_settings": settings if calls is not None else None,
        "max_live": pcfg.max_live,
        "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in campaign.checks],
        "made": dict(Counter(m["outcome"] for m in made)),
        "served": dict(Counter(s["status"] for s in served)),
        "cpu_s": round(sum(r.stats.get("cpu_s") or 0 for r in results), 3),
        "populations": [
            {
                "index": r.index,
                "host": hosts[r.index],
                "agents": r.agents,
                "wall_s": r.stats.get("wall_s"),
                "cpu_s": r.stats.get("cpu_s"),
                "calls": r.stats.get("calls"),
            }
            for r in results
        ],
    }


if __name__ == "__main__":
    mode, report = sys.argv[1], Path(sys.argv[2])
    try:
        out = asyncio.run(main(mode, report, sys.argv[3:]))
    except BaseException as exc:  # noqa: BLE001 - the test reads the error from the report
        out = {"error": "".join(traceback.format_exception(exc))[-4000:]}
    report.write_text(json.dumps(out, indent=1, default=str) + "\n")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

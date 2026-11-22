"""Can a population run as an AsyncFlow task on RHAPSODY's native Dragon backend, with an AsyncFlow
engine of its own on a native backend of its own? (AUTONMI design, step 2 of "Scale"; MTU-188.)

    python -m dragon -s nest_probe.py RUN_DIR [POPULATIONS] [TASKS] [WORKERS]

The mini-app's engine runs on a native backend with 2 pool workers. Each population is a function
task with `process_template={}`, so the backend starts it as its own Dragon process. In it, the
population starts a native backend with WORKERS pool workers, an AsyncFlow engine on it, RHAPSODY
telemetry into its own checkpoint, and a wfMiniAPI `MiniApp` that is a part of the run's. It runs
TASKS async sleep tasks and returns what ran where. The run's `MiniApp` then assembles the parts.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import time
from pathlib import Path


async def population(index: int, tasks: int, workers: int, run_dir: str, ref) -> dict:
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import DragonNativeExecutionBackend
    from wfMiniAPI.api import MiniApp

    t0 = time.time()
    pdir = Path(run_dir) / "populations" / f"p{index:03d}"
    pdir.mkdir(parents=True, exist_ok=True)
    backend = await DragonNativeExecutionBackend(workers_per_node=workers)
    engine = await WorkflowEngine.create(backend=backend)
    telemetry = await engine.start_telemetry(checkpoint_path=str(pdir / "rhapsody"))
    app = MiniApp(engine, telemetry, part_of=ref)
    out = {"index": index, "pid": os.getpid(), "host": socket.gethostname()}
    try:
        async with app:

            @engine.function_task
            async def sim(i: int) -> tuple:
                await asyncio.sleep(0.05)
                return i, os.getpid()

            t1 = time.time()
            results = await asyncio.gather(*(sim(i) for i in range(tasks)))
            out["tasks_s"] = round(time.time() - t1, 3)
            out["tasks"] = len(results)
            out["worker_pids"] = len({pid for _, pid in results})
            out["ran_elsewhere"] = all(pid != os.getpid() for _, pid in results)
    finally:
        try:
            await engine.shutdown()
        finally:
            await telemetry.stop()
            app.verify()
    out["part_complete"] = app.report.telemetry_complete
    out["wall_s"] = round(time.time() - t0, 3)
    return out


async def main(run_dir: Path, populations: int, tasks: int, workers: int) -> int:
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import DragonNativeExecutionBackend
    from wfMiniAPI.api import MiniApp

    backend = await DragonNativeExecutionBackend(workers_per_node=2)
    flow = await WorkflowEngine.create(backend=backend)
    telemetry = await flow.start_telemetry(checkpoint_path=str(run_dir / "launcher"))
    app = MiniApp(flow, telemetry)
    results: list = []
    try:
        async with app:
            app.parameters({"populations": populations, "tasks": tasks, "workers": workers})
            refs = [app.part(f"p{i:03d}") for i in range(populations)]

            @flow.function_task
            async def run_population(index, tasks, workers, run_dir, ref, task_description={"process_template": {}}):  # noqa: B006 - AsyncFlow reads it
                return await population(index, tasks, workers, run_dir, ref)

            results = await asyncio.gather(
                *(run_population(i, tasks, workers, str(run_dir), refs[i]) for i in range(populations))
            )
            app.check(
                "every_population_ran_its_tasks_in_its_own_workers",
                ok=all(r["tasks"] == tasks and r["ran_elsewhere"] for r in results),
                detail={"pids": [r["pid"] for r in results]},
            )
            app.check(
                "populations_in_their_own_processes",
                ok=len({r["pid"] for r in results}) == populations and os.getpid() not in {r["pid"] for r in results},
            )
    finally:
        try:
            await flow.shutdown()
        finally:
            await telemetry.stop()
            app.verify()
    rep = app.report
    summary = {
        "launcher_pid": os.getpid(),
        "populations": results,
        "telemetry_complete": rep.telemetry_complete,
        "checks_pass": rep.checks_pass,
        "exit_hint": rep.exit_hint,
        "parts": rep.parts,
    }
    (run_dir / "probe.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(json.dumps(summary, default=str)[:3000], flush=True)
    return rep.exit_hint


if __name__ == "__main__":
    run = Path(sys.argv[1])
    run.mkdir(parents=True, exist_ok=True)
    n, t, w = (int(a) for a in (sys.argv[2:5] + ["2", "200", "4"][len(sys.argv[2:5]) :]))
    sys.exit(asyncio.run(main(run, n, t, w)))

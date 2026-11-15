"""Simulations through the agent process's RHAPSODY session.

`Compute.simulate(thread, call_id, temperature, doping)` returns an asyncio task that submits one
`ComputeTask` (the function `rascal.workflow.sim.run_simulation`) and resolves to the tool's result:
`{"result_key", "seconds"}`, or `{"error"}`. It is keyed by thread and tool-call id: a second call
with the same key returns the first call's task and submits nothing. RHAPSODY's `Session` does not
guarantee that (rhapsody#151 is in review), so the key-to-task map is kept here. The host calls it
when an agent suspends, and the `simulate` tool calls it again when the agent resumes.
"""

from __future__ import annotations

import asyncio
import re
import time
from array import array

from rascal.config import Benchmark
from rascal.telemetry import percentiles
from rascal.workflow import physics
from rascal.workflow.sim import run_simulation

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")


async def make_session(kind: str, workers: int | None):
    """A RHAPSODY session: the native Dragon backend, or a thread pool for local runs and tests."""
    from rhapsody import Session

    if kind == "native":
        from rhapsody.backends import DragonNativeExecutionBackend

        backend = await DragonNativeExecutionBackend(workers_per_node=workers)
    elif kind == "local":
        from concurrent.futures import ThreadPoolExecutor

        from rhapsody.backends import ConcurrentExecutionBackend

        backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=workers or 8))
    else:
        raise ValueError(f"unknown compute kind {kind!r}")
    return Session(backends=[backend]), backend


def backend_workers(backend) -> int | None:
    n = getattr(backend, "num_workers", None)
    if n is not None:
        return n
    return getattr(getattr(backend, "executor", None), "_max_workers", None)


class Compute:
    def __init__(self, session, store_spec: str, bench: Benchmark, workers: int | None = None) -> None:
        self.session = session
        self.store_spec = store_spec
        self.bench = bench
        self.workers = workers
        self.jobs: dict[str, asyncio.Task] = {}
        self.per_thread: dict[str, int] = {}
        self.submitted = 0
        self.completed = 0
        self.failed = 0
        self.repeats = 0
        self.refused = 0
        self.running = 0
        self.running_max = 0
        self.failures: list[str] = []
        self.queue_s = array("d")  # submit to start in a worker
        self.run_s = array("d")  # start to result written
        self.put_s = array("d")  # the tensor's put to the store
        self.back_s = array("d")  # result written to the host having it
        self.sim_seconds = 0.0
        self.thread_seconds: dict[str, float] = {}  # drawn durations per agent
        self.t_done = array("d")  # when each simulation's result reached this process
        self.t_first: float | None = None
        self.t_last: float | None = None

    def simulate(self, thread_id: str, call_id: str, temperature, doping) -> asyncio.Future:
        key = f"res/{thread_id}/{_UNSAFE.sub('_', call_id)}"
        job = self.jobs.get(key)
        if job is not None:
            self.repeats += 1
            return job
        loop = asyncio.get_running_loop()
        n = self.per_thread.get(thread_id, 0)
        try:
            t, d = float(temperature), float(doping)
        except (TypeError, ValueError):
            job = loop.create_future()
            job.set_result({"error": f"temperature and doping must be numbers, got {temperature!r} and {doping!r}"})
            return job
        if n >= self.bench.max_sims:
            self.refused += 1
            job = loop.create_future()
            job.set_result(
                {"error": f"simulation budget spent: at most {self.bench.max_sims} simulations per material"}
            )
            self.jobs[key] = job
            return job
        self.per_thread[thread_id] = n + 1
        job = asyncio.ensure_future(self._run(key, f"sim.{_UNSAFE.sub('_', thread_id)}.{n}", thread_id, t, d))
        self.jobs[key] = job
        return job

    async def _run(self, key: str, uid: str, thread_id: str, temperature: float, doping: float) -> dict:
        from rhapsody import ComputeTask

        index = physics.index_of(thread_id)
        task = ComputeTask(
            function=run_simulation, args=(self.store_spec, key, index, temperature, doping, self.bench), uid=uid
        )
        self.submitted += 1
        self.running += 1
        self.running_max = max(self.running_max, self.running)
        t_submit = time.time()
        self.t_first = self.t_first or t_submit
        try:
            (future,) = await self.session.submit_tasks([task])
            await future
            result = task["return_value"]
            if not isinstance(result, dict) or "key" not in result:
                raise RuntimeError(
                    f"task ended {task.get('state')}: {str(task.get('exception') or task.get('stderr'))[:300]}"
                )
        except Exception as exc:  # noqa: BLE001 - the agent reads the failure
            self.failed += 1
            if len(self.failures) < 5:
                self.failures.append(f"{key}: {type(exc).__name__}: {exc}"[:400])
            return {"error": f"simulation failed: {type(exc).__name__}: {exc}"[:300]}
        finally:
            self.running -= 1
        now = time.time()
        self.t_last = now
        self.completed += 1
        self.queue_s.append(result["t_start"] - t_submit)
        self.run_s.append(result["t_end"] - result["t_start"])
        self.put_s.append(result["put_s"])
        self.back_s.append(now - result["t_end"])
        self.sim_seconds += result["seconds"]
        self.thread_seconds[thread_id] = self.thread_seconds.get(thread_id, 0.0) + result["seconds"]
        self.t_done.append(now)
        return {"result_key": key, "seconds": round(result["seconds"], 3)}

    def raw(self) -> dict:
        return {"t_done": list(self.t_done), "queue_s": list(self.queue_s), "run_s": list(self.run_s)}

    def metrics(self, wall_s: float) -> dict:
        busy = sum(self.run_s)
        return {
            "workers": self.workers,
            "submitted": self.submitted,
            "completed": self.completed,
            "failed": self.failed,
            # A suspended agent's simulation is asked for twice by design: by the host as the agent
            # suspends, and by the tool as it resumes. The second call submits nothing.
            "repeat_calls": self.repeats,
            "refused_over_budget": self.refused,
            "running_max": self.running_max,
            "failures": self.failures,
            "drawn_seconds": round(self.sim_seconds, 1),
            "worker_busy_s": round(busy, 1),
            "worker_busy_share": round(busy / (self.workers * wall_s), 4) if self.workers and wall_s else None,
            "queue_s": percentiles(self.queue_s),
            "run_s": percentiles(self.run_s),
            "put_s": percentiles(self.put_s),
            "back_s": percentiles(self.back_s),
        }

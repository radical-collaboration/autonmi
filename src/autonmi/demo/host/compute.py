"""Simulations through the agent process's RHAPSODY session, as a Flowgentic task tool.

`Compute.tool()` is the `simulate` tool: the model sees two arguments, the temperature and the
dopant fraction, and reads back `{"result_key", "seconds"}`. Flowgentic runs
`autonmi.demo.workflow.sim.run_simulation` as one RHAPSODY function task per call, keyed by the agent and
the tool-call id, so a call made again (as LangGraph does when a suspended agent resumes) returns
the first call's task and submits nothing. `prepare` adds what the model never sees: the store, the
result key, the candidate and the benchmark. The agent suspends before its n-th simulation with the
seeded draw `physics.suspends`; a budget policy refuses simulations past `bench.max_sims`; a
listener keeps each simulation's times for the characterization, before its agent is told.
"""

from __future__ import annotations

import re
from array import array

from flowgentic.tools import TaskInfo, TaskRecord, ToolRuntime, task_tool
from pydantic import BaseModel, Field

from autonmi.demo.config import Benchmark
from autonmi.demo.telemetry import percentiles
from autonmi.demo.workflow import physics
from autonmi.demo.workflow.sim import run_simulation

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")


class SimulateArgs(BaseModel):
    """Run a simulation of the material at this synthesis temperature (K) and dopant fraction. Returns a result_key."""

    temperature: float = Field(description="synthesis temperature, K")
    doping: float = Field(description="dopant fraction")


class Budget:
    """Refuses an agent's simulations past `most`: the agent reads the refusal as the tool's error."""

    def __init__(self, most: int) -> None:
        self.most = most
        self.used: dict[str, int] = {}
        self.refused = 0

    async def admit(self, info: TaskInfo) -> None:
        n = self.used.get(info.agent_id, 0)
        if n >= self.most:
            self.refused += 1
            raise RuntimeError(f"simulation budget spent: at most {self.most} simulations per material")
        self.used[info.agent_id] = n + 1

    def done(self, info: TaskInfo) -> None:
        return None


async def make_session(kind: str, workers: int | None):
    """A RHAPSODY session: the native Dragon backend, or a thread pool for local runs and tests."""
    from rhapsody import Session

    if kind == "native":
        from dragon.native.machine import current as current_node
        from rhapsody.backends import DragonNativeExecutionBackend

        # The pool stays on this agent process's node: in a runtime of several nodes, each node's
        # agent processes run their simulations on that node's workers.
        here = current_node().hostname
        backend = await DragonNativeExecutionBackend(workers_per_node=workers, hosts=[here])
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
    def __init__(self, session, store_spec: str, bench: Benchmark, workers: int | None = None, service=None) -> None:
        self.session = session
        self.store_spec = store_spec
        self.bench = bench
        self.workers = workers
        self.budget = Budget(bench.max_sims)
        self.runtime = ToolRuntime(session, service, order=self.budget)
        self.runtime.add_listener(self._ended)
        self.on_sim = None  # (thread id, tool call id, temperature, doping, result key), as a simulation ends
        self.asked: dict[str, int] = {}  # simulations asked for, per agent
        self.running = 0
        self.running_max = 0
        self.completed = 0
        self.failed = 0
        self.failures: list[str] = []
        self.queue_s = array("d")  # submit to start in a worker
        self.run_s = array("d")  # start to result written
        self.put_s = array("d")  # the tensor's put to the store
        self.back_s = array("d")  # result written to the host having it
        self.sim_seconds = 0.0
        self.thread_seconds: dict[str, float] = {}  # drawn durations per agent
        self.t_done = array("d")  # when each simulation's result reached this process

    def tool(self):
        bench = self.bench

        def prepare(thread_id: str, call_id: str, args: dict) -> dict:
            kwargs = {
                "store_spec": self.store_spec,
                "key": f"res/{thread_id}/{_UNSAFE.sub('_', call_id)}",
                "index": physics.index_of(thread_id),
                "temperature": float(args["temperature"]),
                "doping": float(args["doping"]),
                "bench": bench,
            }
            self.asked[thread_id] = self.asked.get(thread_id, 0) + 1
            self.running += 1
            self.running_max = max(self.running_max, self.running)
            return kwargs

        def suspend(thread_id: str, args: dict) -> bool:
            return physics.suspends(thread_id, self.asked.get(thread_id, 1), bench)

        return task_tool(
            run_simulation,
            name="simulate",
            description=SimulateArgs.__doc__,
            args_schema=SimulateArgs,
            prepare=prepare,
            output=lambda v: {"result_key": v["key"], "seconds": round(v["seconds"], 3)},
            suspend=suspend,
        )

    def _ended(self, r: TaskRecord) -> None:
        self.running -= 1
        if not r.ok:
            if r.t_admit is not None:
                self.failed += 1
                if len(self.failures) < 5:
                    self.failures.append(f"{r.info.key}: {r.error}"[:400])
            return
        v, agent = r.value, r.info.agent_id
        self.completed += 1
        self.queue_s.append(v["t_start"] - r.t_submit)
        self.run_s.append(v["t_end"] - v["t_start"])
        self.put_s.append(v["put_s"])
        self.back_s.append(r.t_end - v["t_end"])
        self.sim_seconds += v["seconds"]
        self.thread_seconds[agent] = self.thread_seconds.get(agent, 0.0) + v["seconds"]
        self.t_done.append(r.t_end)
        if self.on_sim is not None:
            self.on_sim(agent, r.info.call_id, r.info.kwargs["temperature"], r.info.kwargs["doping"], v["key"])

    def raw(self) -> dict:
        return {"t_done": list(self.t_done), "queue_s": list(self.queue_s), "run_s": list(self.run_s)}

    def metrics(self, wall_s: float) -> dict:
        busy = sum(self.run_s)
        stats = self.runtime.stats()
        return {
            "workers": self.workers,
            "submitted": stats["submitted"] - self.budget.refused,
            "completed": self.completed,
            "failed": self.failed,
            # A suspended agent's simulation is asked for twice by design: once as it suspends,
            # once as it resumes. The second call submits nothing.
            "repeat_calls": stats["repeats"],
            "refused_over_budget": self.budget.refused,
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

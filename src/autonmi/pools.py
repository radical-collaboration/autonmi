"""Where a population's simulations run, and what happens when a worker dies.

Locally a population's simulations run on the executor of RHAPSODY's Concurrent backend. A
`concurrent.futures.ProcessPoolExecutor` breaks for good when one of its workers dies: every task in
flight fails with `BrokenProcessPool`, and so does every later one. `SpawnPool` is a pool of spawned
processes that replaces itself instead, so a dead worker costs only the tasks that were in flight in
it. `GpuPools` is one `SpawnPool` per GPU, each of whose workers sees only its GPU
(`CUDA_VISIBLE_DEVICES`, and the AMD variables), and gives each task to the GPU with the fewest in
flight. Both are `ProcessPoolExecutor`s, because RHAPSODY's Concurrent backend cloudpickles a task's
function only for one, and Flowgentic hands it a wrapper that cannot be pickled by reference; they
run nothing in their own processes.

Under Dragon, RHAPSODY's native backend fails only a dead worker's task and replaces the worker.
`pinned` gives a task tool a GPU there: its tasks then run on a pool worker that Dragon starts for
that host and GPU, and that sees only that GPU.

`lost` tells a task that failed because its worker died from one that failed in its own code.
"""

from __future__ import annotations

import dataclasses
import multiprocessing
import os
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

# The variables that choose the GPUs a process sees: NVIDIA's, then AMD's.
GPU_VARIABLES = ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")

# How RHAPSODY's native backend (rhapsody#121) words a pool task whose worker died: "Dragon worker
# <n> on <host> exited with code <c> while running <uid>", or, for a task that waited for a worker
# that died before it was ready, "no Dragon worker for <key>: ...". Plain RuntimeErrors, read by
# their text until RHAPSODY gives them a type of their own.
_DRAGON_LOST = ("Dragon worker ", " while running ")
_DRAGON_NONE = "no Dragon worker for "


def lost(error: BaseException | str | None) -> bool:
    """Whether a task failed because the worker running it died, not because of its own code.

    `error` is the task's exception, whose causes are looked at too, or an error's text as
    Flowgentic's task records and the agents' rows keep it (`"RuntimeError: Dragon worker ..."`)."""
    if error is None:
        return False
    if isinstance(error, str):
        start, middle = _DRAGON_LOST
        at = error.find(start)
        return "BrokenProcessPool" in error or (at >= 0 and middle in error[at:]) or _DRAGON_NONE in error
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, BrokenProcessPool):
            return True
        if isinstance(error, RuntimeError):
            text = str(error)
            start, middle = _DRAGON_LOST
            if (text.startswith(start) and middle in text) or text.startswith(_DRAGON_NONE):
                return True
        error = error.__cause__
    return False


# --- local pools ------------------------------------------------------------------------------------


def _see(gpu: str) -> None:
    """A worker's initializer: the GPUs it may see, set before anything in it can start CUDA."""
    for name in GPU_VARIABLES:
        os.environ[name] = gpu


class SpawnPool(ProcessPoolExecutor):
    """A pool of `workers` spawned processes that replaces itself when a worker dies.

    The tasks in flight in the broken pool fail with `BrokenProcessPool` (`lost` says so); the next
    task starts a new pool. `gpu`: the GPU id each worker sees, `""` for none, or None to leave the
    variables as the parent has them. `replaced`: how many times the pool was replaced."""

    def __init__(self, workers: int, gpu: int | str | None = None) -> None:
        if workers < 1:
            raise ValueError("a SpawnPool needs at least one worker")
        context = multiprocessing.get_context("spawn")
        # The executor RHAPSODY sees: it never starts a process (see the module's docstring).
        super().__init__(max_workers=workers, mp_context=context)
        self.workers = workers
        self.gpu = None if gpu is None else str(gpu)
        self.replaced = 0
        self._context = context
        self._lock = threading.Lock()
        self._pool = self._new()

    def _new(self) -> ProcessPoolExecutor:
        if self.gpu is None:
            return ProcessPoolExecutor(self.workers, mp_context=self._context)
        return ProcessPoolExecutor(self.workers, mp_context=self._context, initializer=_see, initargs=(self.gpu,))

    def submit(self, fn, /, *args, **kwargs) -> Future:
        with self._lock:
            try:
                return self._pool.submit(fn, *args, **kwargs)
            except BrokenProcessPool:
                self._pool.shutdown(wait=False, cancel_futures=True)
                self._pool = self._new()
                self.replaced += 1
                return self._pool.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        with self._lock:
            self._pool.shutdown(wait=wait, cancel_futures=cancel_futures)
        super().shutdown(wait=wait, cancel_futures=cancel_futures)


class GpuPools(ProcessPoolExecutor):
    """One `SpawnPool` of `slots` workers per GPU in `gpus`; each task goes to the GPU with the
    fewest tasks in flight. A dead worker breaks only its GPU's pool, which replaces itself."""

    def __init__(self, gpus: list[int], slots: int = 1) -> None:
        if not gpus:
            raise ValueError("GpuPools needs at least one GPU")
        if slots < 1:
            raise ValueError("GpuPools needs at least one slot per GPU")
        super().__init__(max_workers=len(gpus) * slots, mp_context=multiprocessing.get_context("spawn"))
        self.gpus = list(gpus)
        self._pools = {g: SpawnPool(slots, gpu=g) for g in self.gpus}
        self._flight = dict.fromkeys(self.gpus, 0)
        self._lock = threading.Lock()

    @property
    def replaced(self) -> int:
        return sum(p.replaced for p in self._pools.values())

    def submit(self, fn, /, *args, **kwargs) -> Future:
        with self._lock:
            gpu = min(self.gpus, key=lambda g: self._flight[g])
            future = self._pools[gpu].submit(fn, *args, **kwargs)
            self._flight[gpu] += 1
        future.add_done_callback(lambda _f, g=gpu: self._ended(g))
        return future

    def _ended(self, gpu: int) -> None:
        with self._lock:
            self._flight[gpu] -= 1

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        for pool in self._pools.values():
            pool.shutdown(wait=wait, cancel_futures=cancel_futures)
        super().shutdown(wait=wait, cancel_futures=cancel_futures)


def spawn_pool(workers: int) -> SpawnPool:
    """An executor factory for `PopulationConfig.executor` ("autonmi.pools:spawn_pool")."""
    return SpawnPool(workers)


# --- Dragon -----------------------------------------------------------------------------------------


def dragon_host() -> str:
    """The name of the Dragon node this process runs on, as Dragon's policies name it."""
    from dragon.native.machine import current

    return current().hostname  # as RHAPSODY's native backend names this node


def dragon_gpus(host: str) -> list[int]:
    """The GPUs Dragon lists on `host` (empty when it finds none: on some machines Dragon needs the
    CUDA runtime's unversioned `libcudart.so` on `LD_LIBRARY_PATH` to find them)."""
    from dragon.native.machine import Node, System

    for h_uid in System().nodes:
        node = Node(h_uid)
        if node.hostname == host:
            return list(node.gpus or [])
    raise ValueError(f"{host!r} is not a node of this Dragon runtime")


def pinned(tool: Any, host: str, gpu: int) -> Any:
    """A copy of Flowgentic task tool `tool` whose tasks run, under RHAPSODY's native backend, on a
    pool worker for GPU `gpu` of `host`, which sees only that GPU.

    The task carries `process_template={"policy": Policy(host, gpu_affinity=[gpu])}`: a template
    that holds only a policy naming a host and GPUs sends a function task to the pool. A tool that
    already gives its tasks a process template is refused."""
    from dragon.infrastructure.policy import Policy

    task = dict(tool.task)
    specific = dict(task.get("task_backend_specific_kwargs") or {})
    if "process_template" in specific or "process_templates" in specific:
        raise ValueError(
            f"task tool {tool.name} gives its tasks a process template already: it cannot be pinned to a GPU"
        )
    policy = Policy(placement=Policy.Placement.HOST_NAME, host_name=host, gpu_affinity=[gpu])
    specific["process_template"] = {"policy": policy}
    task["task_backend_specific_kwargs"] = specific
    return dataclasses.replace(tool, task=task)


def is_task_tool(tool: Any) -> bool:
    from flowgentic.tools import TaskTool

    return isinstance(tool, TaskTool)


def on_dragon_gpu(agent: Any, gpus: list[int]) -> Any:
    """A population's agent (a `ScriptedAgent` or a `ToolAgent`) with its task tools pinned to the
    population's GPU on this Dragon node. One GPU per population for now."""
    from autonmi.scripted import ScriptedAgent

    if len(gpus) != 1:
        raise ValueError(
            f"under Dragon a population's simulations take one GPU for now, not {len(gpus)} ({gpus}): "
            "give each population one"
        )
    host = dragon_host()
    listed = dragon_gpus(host)
    if gpus[0] not in listed:
        raise ValueError(f"GPU {gpus[0]} is not on Dragon node {host!r}, whose GPUs are {listed}")
    if isinstance(agent, ScriptedAgent):
        return dataclasses.replace(agent, simulate=pinned(agent.simulate, host, gpus[0]))
    tools = [pinned(t, host, gpus[0]) if is_task_tool(t) else t for t in agent.tools]
    return dataclasses.replace(agent, tools=tools)

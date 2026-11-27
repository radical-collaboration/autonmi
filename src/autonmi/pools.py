"""Executors for a population's simulations on one machine, and the test for a task lost with its worker.

A worker that dies (killed for memory, a crash in native code) fails simulations, by executor:

- `GpuPools`, for a population with GPUs: every task in that GPU's pool, running or queued. The pool
  replaces itself at its next task.
- `SpawnPool` (`PopulationConfig.executor="autonmi.pools:spawn_pool"`): every task in the pool, running
  or queued. The pool replaces itself at its next task.
- A plain `concurrent.futures.ProcessPoolExecutor`: every task in it, and every later one.
- The default thread pool: the simulation runs in the agents' process, which dies with it.
- Under Dragon, RHAPSODY's native backend: the dead worker's task only. It replaces a CPU worker,
  and a GPU worker when tasks wait for its GPU. A worker that dies while it starts is not replaced:
  when it was the last for its node or GPU, the tasks waiting for one fail too.

`lost` tells these failures from a simulation's own errors. A script whose simulations run on
`SpawnPool` or `GpuPools` needs the `if __name__ == "__main__":` guard (`SpawnPool` says why).
`GpuPools` says how GPUs are numbered and pinned.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import multiprocessing
import os
import threading
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

__all__ = ["GpuPools", "SpawnPool", "lost", "spawn_pool"]

# Every variable that pins or hides GPUs, NVIDIA's and AMD's: CUDA's; ROCr's, applied first on AMD;
# HIP's, read on AMD before CUDA's, both as positions in what ROCr's leaves.
_GPU_VARIABLES = ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")

# How RHAPSODY's native backend (rhapsody#121) words a pool task whose worker died: "Dragon worker
# <n> on <host> exited with code <c> while running <uid>", or, for a task that waited for a worker
# that died before it was ready, "no Dragon worker for <key>: ...". Plain RuntimeErrors, read by
# their text until RHAPSODY gives them a type of their own.
_DRAGON_LOST = ("Dragon worker ", " while running ")
_DRAGON_NONE = "no Dragon worker for "


def _lost_text(error: str) -> bool:
    """Return whether one of the errors in an error's text is a lost worker's.

    The text is `"<type>: <message>"`, maybe within others' (`"SimulationFailed: ...: RuntimeError:
    Dragon worker ..."`). Only an error's own type and the start of its message count, not words
    further in another's message.
    """
    start, middle = _DRAGON_LOST
    at = 0
    while True:
        part = error[at:]
        if part.startswith("BrokenProcessPool"):
            return True
        if part.startswith("RuntimeError: "):
            message = part[len("RuntimeError: ") :]
            if (message.startswith(start) and middle in message) or message.startswith(_DRAGON_NONE):
                return True
        at = error.find(": ", at)
        if at < 0:
            return False
        at += 2


def lost(error: BaseException | str | None) -> bool:
    """Return whether a task failed because the worker running it died, not because of its own code.

    A lost task's error is a `BrokenProcessPool` (the pools here), or the `RuntimeError` RHAPSODY's
    native backend raises under Dragon for a worker that died, or that died before it was ready.

    Args:
        error: the task's exception, whose causes count too; or an error's text, as Flowgentic's task
            records and the agents' rows keep it (`"RuntimeError: Dragon worker ..."`), where only
            each error's own type and the start of its message count; or None.

    Returns:
        False for None.
    """
    if error is None:
        return False
    if isinstance(error, str):
        return _lost_text(error)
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


def _see(env: dict) -> None:
    """Set a worker's GPU variables: its initializer, which runs before anything in it can start CUDA."""
    os.environ.update(env)


def _visible(name: str) -> list[str] | None:
    """Return the entries of this process's GPU variable `name`, or None when it is not set."""
    value = os.environ.get(name)
    if value is None:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def _gpu_variable() -> str:
    """Return the variable that lists this process's GPUs.

    It is `CUDA_VISIBLE_DEVICES` when it names a GPU, else `ROCR_VISIBLE_DEVICES` when it is set, else
    `CUDA_VISIBLE_DEVICES`. CUDA's comes first because Slurm can set both, to the same list, on NVIDIA
    nodes, where CUDA ignores ROCr's.
    """
    if not _visible("CUDA_VISIBLE_DEVICES") and "ROCR_VISIBLE_DEVICES" in os.environ:
        return "ROCR_VISIBLE_DEVICES"
    return "CUDA_VISIBLE_DEVICES"


def _gpu_env(gpu: int | str) -> dict:
    """Return the variables that make a process see only the job's GPU `gpu`, or no GPU for `""`.

    `GpuPools` documents the rule. With `""` every variable of `_GPU_VARIABLES` is empty.

    Raises:
        ValueError: `gpu` is not a position in the list of the variable that lists the job's GPUs. An
            empty list has none: with `ROCR_VISIBLE_DEVICES` empty and `CUDA_VISIBLE_DEVICES` unset,
            the process has no GPU.
    """
    if gpu == "":
        return dict.fromkeys(_GPU_VARIABLES, "")
    gpu = int(gpu)
    name = _gpu_variable()
    listed = _visible(name)
    if listed is None:
        entry = str(gpu)
    elif 0 <= gpu < len(listed):
        entry = listed[gpu]
    else:
        raise ValueError(f"GPU {gpu} is not one of this job's: {name}={','.join(listed)}")
    if name == "ROCR_VISIBLE_DEVICES":
        return {name: entry, "HIP_VISIBLE_DEVICES": "0"}
    # HIP's is a position among the GPUs that ROCr's leaves: the job's list when it is set (the same
    # list as CUDA's, as Slurm sets them), else every GPU.
    return {name: entry, "HIP_VISIBLE_DEVICES": str(gpu) if _visible("ROCR_VISIBLE_DEVICES") else entry}


def _local_gpus() -> list[int]:
    """Return the job's GPUs on this machine, for `simulation_gpus="all"` without Dragon.

    They are the positions in the list of the variable that lists them (`_gpu_variable`), else
    PyTorch's devices, if PyTorch is installed and sees any.
    """
    listed = _visible(_gpu_variable())
    if listed is not None:
        return list(range(len(listed)))
    try:
        import torch
    except ImportError:
        return []
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


def _split_gpus(gpus: list[int], index: int, populations: int) -> list[int]:
    """Return population `index`'s share of a node's simulation GPUs, among `populations`.

    With at least as many GPUs as populations, it is every `populations`-th GPU from position
    `index`; with fewer, one GPU, which other populations share.

    Raises:
        ValueError: `gpus` is empty.
    """
    if not gpus:
        raise ValueError("no simulation GPUs to share")
    if populations <= len(gpus):
        return list(gpus[index::populations])
    return [gpus[index % len(gpus)]]


def _without_gpus(agent: Any) -> Any:
    """Return a population's agent whose task tools run with no GPU visible.

    Each task empties the GPU variables in the worker that runs it, before the simulation starts, so
    that a simulation meant for CPUs cannot reach the model servers' GPUs. Only for workers that are
    processes of their own: in a thread it would change the agents' process.

    Args:
        agent: a `ScriptedAgent` or a `ToolAgent`.
    """
    from autonmi.scripted import ScriptedAgent

    if isinstance(agent, ScriptedAgent):
        return dataclasses.replace(agent, simulate=_hidden(agent.simulate))
    return dataclasses.replace(agent, tools=[_hidden(t) if _is_task_tool(t) else t for t in agent.tools])


def _hidden(tool: Any) -> Any:
    """Return a copy of task tool `tool` whose function empties the GPU variables before it runs."""
    fn = tool.fn
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def run_async(*args: Any, **kwargs: Any) -> Any:
            os.environ.update(dict.fromkeys(_GPU_VARIABLES, ""))
            return await fn(*args, **kwargs)

        return dataclasses.replace(tool, fn=run_async)

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        os.environ.update(dict.fromkeys(_GPU_VARIABLES, ""))
        return fn(*args, **kwargs)

    return dataclasses.replace(tool, fn=run)


# Both pools are ProcessPoolExecutors, though they run nothing in their own processes: RHAPSODY's
# Concurrent backend cloudpickles a task's function only for one, and Flowgentic hands it a wrapper
# that cannot be pickled by reference.


class SpawnPool(ProcessPoolExecutor):
    """A pool of spawned processes that replaces itself when a worker dies.

    A dead worker fails every task in the pool, running or queued, with `BrokenProcessPool`, which
    `lost` counts as lost; the next task starts a new pool. Once shut down, the pool takes no task.

    Each worker imports the script's main module. A script whose simulations run here needs the
    `if __name__ == "__main__":` guard around its campaign: without it each worker runs the campaign
    again before it takes a task. A campaign whose run directory already holds the run refuses it,
    the worker dies, and every simulation fails as lost, its agent with it; with a new run directory
    each worker runs a second campaign of its own.

    Args:
        workers: how many processes, at least 1.
        gpu: the job's GPU that every worker sees (`GpuPools` says how), `""` for none, or None to
            leave the GPU variables as this process has them.

    Attributes:
        workers: how many processes.
        gpu: the `gpu` argument.
        replaced: how many times the pool has replaced itself.

    Raises:
        ValueError: `workers` is below 1, or `gpu` is not one of the job's GPUs.
    """

    def __init__(self, workers: int, gpu: int | str | None = "") -> None:
        if workers < 1:
            raise ValueError("a SpawnPool needs at least one worker")
        context = multiprocessing.get_context("spawn")
        # The executor RHAPSODY sees: it never starts a process (see the comment above the class).
        super().__init__(max_workers=workers, mp_context=context)
        self.workers = workers
        self.gpu = gpu
        self._env = None if gpu is None else _gpu_env(gpu)  # read here, in the parent
        self.replaced = 0
        self._context = context
        self._lock = threading.Lock()
        self._shut = False
        self._pool = self._new()

    def _new(self) -> ProcessPoolExecutor:
        if self._env is None:
            return ProcessPoolExecutor(self.workers, mp_context=self._context)
        return ProcessPoolExecutor(self.workers, mp_context=self._context, initializer=_see, initargs=(self._env,))

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        """Run `fn(*args, **kwargs)` on a worker, on a new pool if the current one broke.

        Raises:
            RuntimeError: the pool is shut down.
        """
        # The inner pool's submit takes its own lock, which its manager thread holds while it fails a
        # broken pool's tasks and runs their callbacks: a callback must never wait for this lock.
        with self._lock:
            if self._shut:
                raise RuntimeError("cannot schedule new futures after shutdown")
            try:
                return self._pool.submit(fn, *args, **kwargs)
            except BrokenProcessPool:
                self._pool.shutdown(wait=False, cancel_futures=True)
                self._pool = self._new()
                self.replaced += 1
                return self._pool.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Shut the pool down for good, as `ProcessPoolExecutor.shutdown` does."""
        with self._lock:
            self._shut = True
            pool = self._pool
        pool.shutdown(wait=wait, cancel_futures=cancel_futures)
        super().shutdown(wait=wait, cancel_futures=cancel_futures)


class GpuPools(ProcessPoolExecutor):
    """One `SpawnPool` per GPU, whose workers see only that GPU.

    Each task goes to the GPU with the fewest tasks in flight. A dead worker fails only its GPU's
    pool's tasks, and that pool replaces itself. Its script needs the guard that `SpawnPool` needs.

    GPU ids are the job's numbering on this machine: positions, from 0, in the list of the variable
    that lists the job's GPUs, which is `CUDA_VISIBLE_DEVICES` when it names a GPU, else
    `ROCR_VISIBLE_DEVICES` when it is set. With neither set, an id is the device's own number. A
    GPU's workers get its entry of that list in that variable, and `HIP_VISIBLE_DEVICES` set to the
    GPU's position among the GPUs that `ROCR_VISIBLE_DEVICES` leaves visible: on AMD GPUs HIP reads
    its own variable before CUDA's, as a position in ROCr's list, and PyTorch's device count can
    ignore CUDA's when ROCr's is set. With both set, the position assumes they hold the same list, as
    Slurm sets them: with `CUDA_VISIBLE_DEVICES=ROCR_VISIBLE_DEVICES=4,6`, GPU 1 gets CUDA's `6` and
    HIP's `1`; with ROCr's alone, ROCr's `6` and HIP's `0`.

    Args:
        gpus: the GPU ids, at least one.
        slots: workers per GPU, at least 1: how many tasks run at once on each.

    Attributes:
        gpus: the GPU ids, in order.

    Raises:
        ValueError: `gpus` is empty, `slots` is below 1, or an id is not a position in the job's list.
    """

    # The count of tasks in flight per GPU is kept under a lock that is never held while a pool is
    # called: a pool's manager thread runs the tasks' callbacks, which count them down, while it holds
    # that pool's own lock, which `submit` takes.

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
        self._shut = False

    @property
    def replaced(self) -> int:
        """How many times the GPUs' pools have replaced themselves, all together."""
        return sum(p.replaced for p in self._pools.values())

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        """Run `fn(*args, **kwargs)` on a worker of the GPU with the fewest tasks in flight.

        Raises:
            RuntimeError: the pools are shut down.
        """
        with self._lock:  # only choose the GPU and count the task: never call a pool under it
            if self._shut:
                raise RuntimeError("cannot schedule new futures after shutdown")
            gpu = min(self.gpus, key=lambda g: self._flight[g])
            self._flight[gpu] += 1
        try:
            future = self._pools[gpu].submit(fn, *args, **kwargs)
        except BaseException:
            self._ended(gpu)
            raise
        future.add_done_callback(lambda _f, g=gpu: self._ended(g))
        return future

    def _ended(self, gpu: int) -> None:
        with self._lock:
            self._flight[gpu] -= 1

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Shut every GPU's pool down for good, as `ProcessPoolExecutor.shutdown` does."""
        with self._lock:
            self._shut = True
        for pool in self._pools.values():
            pool.shutdown(wait=wait, cancel_futures=cancel_futures)
        super().shutdown(wait=wait, cancel_futures=cancel_futures)


def spawn_pool(workers: int) -> SpawnPool:
    """Return a `SpawnPool` of `workers` processes that see no GPU.

    It is the executor factory that `PopulationConfig.executor="autonmi.pools:spawn_pool"` names.
    """
    return SpawnPool(workers)


def _is_task_tool(tool: Any) -> bool:
    from flowgentic.tools import TaskTool

    return isinstance(tool, TaskTool)

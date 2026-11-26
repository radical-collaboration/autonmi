"""Where a population's simulations run, and what happens when a worker dies.

Locally a population's simulations run on the executor of RHAPSODY's Concurrent backend. A
`concurrent.futures.ProcessPoolExecutor` breaks for good when one of its workers dies: every task in
it then, running or queued, fails with `BrokenProcessPool`, and so does every later one. `SpawnPool`
is a pool of spawned processes that replaces itself instead, so a dead worker costs the tasks that
were in the pool when it died, and later tasks run. `GpuPools` is one `SpawnPool` per GPU, each of
whose workers sees only its GPU (`CUDA_VISIBLE_DEVICES`, and the AMD variables), and gives each task to
the GPU with the fewest in flight: a dead worker costs only its GPU's pool's tasks. Both are `ProcessPoolExecutor`s, because RHAPSODY's Concurrent backend cloudpickles a task's
function only for one, and Flowgentic hands it a wrapper that cannot be pickled by reference; they
run nothing in their own processes.

Under Dragon, RHAPSODY's native backend fails only a dead worker's task and replaces the worker.
`pinned` gives a task tool a GPU there: its tasks then run on a pool worker that Dragon starts for
that host and GPU, and that sees only that GPU.

`lost` tells a task that failed because its worker died from one that failed in its own code.

GPU ids are the job's: positions in the list of GPUs it sees (`CUDA_VISIBLE_DEVICES`, or
`ROCR_VISIBLE_DEVICES` on AMD), from 0, as Dragon lists them. CPU simulations see no GPU:
`without_gpus` empties the variables in the worker that runs them, before the simulation starts.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import multiprocessing
import os
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

# The variables that choose the GPUs a process sees: NVIDIA's, then AMD's (HIP also reads
# CUDA_VISIBLE_DEVICES, as an index into what ROCR_VISIBLE_DEVICES leaves).
GPU_VARIABLES = ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")

# How RHAPSODY's native backend (rhapsody#121) words a pool task whose worker died: "Dragon worker
# <n> on <host> exited with code <c> while running <uid>", or, for a task that waited for a worker
# that died before it was ready, "no Dragon worker for <key>: ...". Plain RuntimeErrors, read by
# their text until RHAPSODY gives them a type of their own.
_DRAGON_LOST = ("Dragon worker ", " while running ")
_DRAGON_NONE = "no Dragon worker for "


def _lost_text(error: str) -> bool:
    """An error's text, `"<type>: <message>"`, maybe within others' (`"SimulationFailed: ...:
    RuntimeError: Dragon worker ..."`): whether one of the errors in it is a lost worker's. Only an
    error's own type and the start of its message count, not words further in another's message."""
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
    """Whether a task failed because the worker running it died, not because of its own code.

    `error` is the task's exception, whose causes are looked at too, or an error's text as
    Flowgentic's task records and the agents' rows keep it (`"RuntimeError: Dragon worker ..."`)."""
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
    """A worker's initializer: the GPUs it may see, set before anything in it can start CUDA."""
    os.environ.update(env)


def _visible(name: str) -> list[str] | None:
    """The entries of this process's GPU variable `name`; None when it is not set."""
    value = os.environ.get(name)
    if value is None:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def _gpu_variable() -> str:
    """Return the variable that lists this process's GPUs: `CUDA_VISIBLE_DEVICES` when it names one,
    else `ROCR_VISIBLE_DEVICES` (AMD) when it is set, else `CUDA_VISIBLE_DEVICES`.

    CUDA's comes first because Slurm can set both, to the same list, on NVIDIA nodes, where CUDA
    ignores ROCR's."""
    if not _visible("CUDA_VISIBLE_DEVICES") and "ROCR_VISIBLE_DEVICES" in os.environ:
        return "ROCR_VISIBLE_DEVICES"
    return "CUDA_VISIBLE_DEVICES"


def gpu_env(gpu: int | str) -> dict:
    """The variables that make a process see only the job's GPU `gpu`, or none with `""`.

    Pinning sets the variable that lists this process's GPUs (`_gpu_variable`) to the entry of its
    list at position `gpu`, or to `gpu` itself when the variable is not set. On AMD a pinned
    `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES` is an index into what `ROCR_VISIBLE_DEVICES`
    leaves, and HIP reads its own variable instead of CUDA's when it is not empty: pinning CUDA's then
    sets HIP's to the same entry.

    Raises `ValueError` when `gpu` is not a position in the list. An empty list has none: with
    `ROCR_VISIBLE_DEVICES` empty and `CUDA_VISIBLE_DEVICES` unset, the process has no GPU."""
    if gpu == "":
        return dict.fromkeys(GPU_VARIABLES, "")
    gpu = int(gpu)
    name = _gpu_variable()
    listed = _visible(name)
    if listed is None:
        return {name: str(gpu)}
    if not 0 <= gpu < len(listed):
        raise ValueError(f"GPU {gpu} is not one of this job's: {name}={','.join(listed)}")
    if name == "CUDA_VISIBLE_DEVICES" and _visible("HIP_VISIBLE_DEVICES"):
        return {name: listed[gpu], "HIP_VISIBLE_DEVICES": listed[gpu]}
    return {name: listed[gpu]}


def local_gpus() -> list[int]:
    """The job's GPUs on this machine, for `simulation_gpus="all"` without Dragon: the entries of the
    variable that lists them (`_gpu_variable`), else what PyTorch counts, if it is here."""
    listed = _visible(_gpu_variable())
    if listed is not None:
        return list(range(len(listed)))
    try:
        import torch
    except ImportError:
        return []
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


def split_gpus(gpus: list[int], index: int, populations: int) -> list[int]:
    """Population `index`'s share of a node's simulation GPUs: every `populations`-th GPU when
    there are at least as many GPUs as populations, else one GPU, shared with other populations."""
    if not gpus:
        raise ValueError("no simulation GPUs to share")
    if populations <= len(gpus):
        return list(gpus[index::populations])
    return [gpus[index % len(gpus)]]


def without_gpus(agent: Any) -> Any:
    """A population's agent (a `ScriptedAgent` or a `ToolAgent`) whose task tools run with no GPU
    visible: each task empties the GPU variables in the worker that runs it, before the simulation
    starts, so that a simulation meant for CPUs cannot reach the model servers' GPUs. For workers
    that are processes of their own: in a thread it would change the agents' process."""
    from autonmi.scripted import ScriptedAgent

    if isinstance(agent, ScriptedAgent):
        return dataclasses.replace(agent, simulate=_hidden(agent.simulate))
    return dataclasses.replace(agent, tools=[_hidden(t) if is_task_tool(t) else t for t in agent.tools])


def _hidden(tool: Any) -> Any:
    fn = tool.fn
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def run(*args, **kwargs):
            import os

            for name in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
                os.environ[name] = ""
            return await fn(*args, **kwargs)

    else:

        @functools.wraps(fn)
        def run(*args, **kwargs):
            import os

            for name in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
                os.environ[name] = ""
            return fn(*args, **kwargs)

    return dataclasses.replace(tool, fn=run)


class SpawnPool(ProcessPoolExecutor):
    """A pool of `workers` spawned processes that replaces itself when a worker dies.

    The tasks in the broken pool, running or queued, fail with `BrokenProcessPool` (`lost` says so);
    the next task starts a new pool. `gpu`: the job's GPU each worker sees (`gpu_env`), `""` for none
    (the default), or None to leave the variables as they are. `replaced`: how many times the pool was
    replaced. Once shut down, it takes no task."""

    def __init__(self, workers: int, gpu: int | str | None = "") -> None:
        if workers < 1:
            raise ValueError("a SpawnPool needs at least one worker")
        context = multiprocessing.get_context("spawn")
        # The executor RHAPSODY sees: it never starts a process (see the module's docstring).
        super().__init__(max_workers=workers, mp_context=context)
        self.workers = workers
        self.gpu = gpu
        self._env = None if gpu is None else gpu_env(gpu)  # read here, in the parent
        self.replaced = 0
        self._context = context
        self._lock = threading.Lock()
        self._shut = False
        self._pool = self._new()

    def _new(self) -> ProcessPoolExecutor:
        if self._env is None:
            return ProcessPoolExecutor(self.workers, mp_context=self._context)
        return ProcessPoolExecutor(self.workers, mp_context=self._context, initializer=_see, initargs=(self._env,))

    def submit(self, fn, /, *args, **kwargs) -> Future:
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
        with self._lock:
            self._shut = True
            pool = self._pool
        pool.shutdown(wait=wait, cancel_futures=cancel_futures)
        super().shutdown(wait=wait, cancel_futures=cancel_futures)


class GpuPools(ProcessPoolExecutor):
    """One `SpawnPool` of `slots` workers per GPU in `gpus`; each task goes to the GPU with the
    fewest tasks in flight. A dead worker breaks only its GPU's pool, which replaces itself.

    The count of tasks in flight per GPU is kept under a lock that is never held while a pool is
    called: a pool's manager thread runs the tasks' callbacks, which count them down, while it holds
    that pool's own lock, which `submit` takes."""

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
        return sum(p.replaced for p in self._pools.values())

    def submit(self, fn, /, *args, **kwargs) -> Future:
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
        with self._lock:
            self._shut = True
        for pool in self._pools.values():
            pool.shutdown(wait=wait, cancel_futures=cancel_futures)
        super().shutdown(wait=wait, cancel_futures=cancel_futures)


def spawn_pool(workers: int) -> SpawnPool:
    """An executor factory for `PopulationConfig.executor` ("autonmi.pools:spawn_pool"): workers
    that see no GPU."""
    return SpawnPool(workers)


# --- Dragon -----------------------------------------------------------------------------------------


def dragon_host() -> str:
    """The name of the Dragon node this process runs on, as Dragon's policies name it."""
    from dragon.native.machine import current

    return current().hostname  # as RHAPSODY's native backend names this node


def native_backend_takes_hosts() -> bool:
    """Whether RHAPSODY's native Dragon backend can be kept to some nodes (`hosts=`, rhapsody#169)."""
    from rhapsody.backends import DragonNativeExecutionBackend

    return "hosts" in inspect.signature(DragonNativeExecutionBackend.__init__).parameters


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


def on_dragon_gpus(agent: Any, gpus: list[int], host: str | None = None) -> tuple[Any, list | None]:
    """A population's agent on its GPUs of its Dragon node (`host`, by default this process's), and,
    for a scripted agent with several, a variant of its simulation's tool per GPU, for its runner to
    choose from at each call.

    A tool-calling agent's runner (Flowgentic's `LoopRunner`) cannot choose per call: it takes one
    GPU per population until Flowgentic can place each call."""
    from autonmi.scripted import ScriptedAgent

    if len(gpus) == 1:
        return on_dragon_gpu(agent, gpus, host), None
    scripted = isinstance(agent, ScriptedAgent)
    if not scripted:  # a setting to change, not a wrong type
        raise ValueError(
            f"under Dragon a population of tool-calling agents takes one GPU, not {len(gpus)} ({gpus}): "
            "give the campaign at least as many populations as GPUs"
        )
    variants = [on_dragon_gpu(agent, [g], host).simulate for g in gpus]
    return dataclasses.replace(agent, simulate=variants[0]), variants


def on_dragon_gpu(agent: Any, gpus: list[int], host: str | None = None) -> Any:
    """A population's agent (a `ScriptedAgent` or a `ToolAgent`) with its task tools pinned to the
    population's GPU on its Dragon node (`host`, by default this process's). The pin names the host
    as well as the GPU: GPU ids are the job's numbering on that node (`CUDA_VISIBLE_DEVICES` and
    `ROCR_VISIBLE_DEVICES` are per node), and Dragon sets the worker's variable there."""
    from autonmi.scripted import ScriptedAgent

    if len(gpus) != 1:
        raise ValueError(
            f"under Dragon a population's simulations take one GPU for now, not {len(gpus)} ({gpus}): "
            "give each population one"
        )
    host = host or dragon_host()
    listed = dragon_gpus(host)
    if gpus[0] not in listed:
        raise ValueError(f"GPU {gpus[0]} is not on Dragon node {host!r}, whose GPUs are {listed}")
    if isinstance(agent, ScriptedAgent):
        return dataclasses.replace(agent, simulate=pinned(agent.simulate, host, gpus[0]))
    tools = [pinned(t, host, gpus[0]) if is_task_tool(t) else t for t in agent.tools]
    return dataclasses.replace(agent, tools=tools)

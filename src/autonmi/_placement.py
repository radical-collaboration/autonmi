"""Where things run: the populations' nodes and GPUs, and their tasks' placement under Dragon.

A campaign on a Dragon runtime of several nodes places its populations in contiguous blocks over
the nodes (`assign_hosts`), the mini-app's node first, and starts each as a Dragon process on its
node (`on_node`). A population's native backend keeps its workers on that node
(`native_backend_kwargs`), and its simulations run on that node's GPUs when it has some
(`on_dragon_gpus`). Locally, and on one Dragon node, nothing is placed.

GPU ids are the job's numbering on each node: under Dragon the ids Dragon lists there
(`dragon_gpus`), locally the positions `autonmi.pools.GpuPools` describes. GPU 0 of one node is not
GPU 0 of another, so a pin names the node as well as the GPU (`pinned`).
"""

from __future__ import annotations

import dataclasses
import inspect
import os
import socket
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from autonmi import pools

if TYPE_CHECKING:
    from autonmi.population import PopulationConfig

__all__ = [
    "assign_hosts",
    "check_gpus",
    "check_nodes",
    "dragon_gpus",
    "dragon_host",
    "native_backend_kwargs",
    "native_backend_takes_hosts",
    "node_gpus",
    "node_samplers",
    "on_dragon_gpu",
    "on_dragon_gpus",
    "on_node",
    "pinned",
    "population_gpus",
    "population_hosts",
    "without_node_samplers",
]


def assign_hosts(count: int, nodes: list[str]) -> list[str]:
    """Return the node of each of `count` components (populations), in order.

    Component i goes to node i * N // count of the N `nodes`. With at least as many components as
    nodes, that makes contiguous blocks, as even as they can be, the larger ones first: 4 components
    on 2 nodes put 0 and 1 on the first node and 2 and 3 on the second; 5 put 3 on the first, which is
    the launcher's node (under a campaign, also the tool services' and every queue's). With fewer
    components than nodes they spread out, at most one per node: 2 components on 4 nodes go to the
    first and the third, and some nodes get none.

    Raises:
        ValueError: `nodes` is empty, or `count` is negative.
    """
    if not nodes:
        raise ValueError("no nodes to place components on")
    if count < 0:
        raise ValueError(f"cannot place {count} components")
    return [nodes[i * len(nodes) // count] for i in range(count)]


def population_hosts(populations: int, nodes: list[str]) -> list[str | None]:
    """Return each population's node: contiguous blocks over the Dragon runtime's `nodes` (`assign_hosts`).

    The mini-app's node is first in `nodes`. Locally and on one node (`nodes` empty, or one) nothing
    is placed: every population gets None.
    """
    if len(nodes) > 1:
        return [*assign_hosts(populations, nodes)]
    return [None] * populations


def check_nodes(nodes: list[str], workers: int) -> None:
    """Refuse a runtime of several nodes where the populations' backends cannot stay on their nodes.

    RHAPSODY's native backend without `hosts=` starts its CPU workers on every node; populations
    without CPU workers (`workers` 0) need no `hosts=`.

    Raises:
        RuntimeError: `nodes` has several, `workers` is not 0, and the backend has no `hosts=`.
    """
    if len(nodes) < 2 or workers == 0 or native_backend_takes_hosts():
        return
    raise RuntimeError(
        f"Dragon has {len(nodes)} nodes, and this RHAPSODY's DragonNativeExecutionBackend has no hosts=: "
        "each population's backend would start its CPU workers on every node. Install RHAPSODY with "
        "hosts= (rhapsody#169), or run GPU-only populations (population.workers=0)"
    )


def node_gpus(simulation_gpus: Any, host: str | None, dragon: bool) -> list[int]:
    """Return `simulation_gpus` on `host` as GPU ids in the job's numbering on that node.

    Args:
        simulation_gpus: `CampaignConfig.simulation_gpus`, not None: `"all"`, a list of ids, or a dict
            of either by node name.
        host: the node, or None for this one, locally or on one Dragon node.
        dragon: whether this runs under Dragon, which lists the GPUs for `"all"`; else this
            machine's variables or PyTorch do (`autonmi.pools.GpuPools`).

    Raises:
        ValueError: the setting names no GPUs for the node, `"all"` finds none, or it is malformed.
    """
    want = simulation_gpus
    if isinstance(want, dict):
        node = host if host is not None else (dragon_host() if dragon else socket.gethostname())
        if node not in want:
            raise ValueError(f"simulation_gpus names no GPUs for node {node!r}: it names {sorted(want)}")
        want = want[node]
    else:
        node = host
    where = f"node {node!r}" if node is not None else "this node"
    if want == "all":
        if dragon:
            found = dragon_gpus(node if node is not None else dragon_host())
        else:
            found = pools._local_gpus()
        if not found:
            raise ValueError(f"simulation_gpus='all', but the job has no GPU that can be found on {where}")
        return found
    if isinstance(want, str) or not want:
        raise ValueError(f"simulation_gpus for {where} is {want!r}: None, 'all', a list of GPU ids, or a dict")
    return [int(g) for g in want]


def population_gpus(
    simulation_gpus: Any, gpus: list[int] | None, hosts: list[str | None], dragon: bool
) -> list[list[int]] | None:
    """Return each population's GPUs: its node's simulation GPUs, shared among its populations.

    With at least as many GPUs on a node as its P populations, each gets every P-th GPU; with fewer,
    each gets one GPU, which others share.

    Args:
        simulation_gpus: `CampaignConfig.simulation_gpus` (`node_gpus`).
        gpus: the populations' own setting, `PopulationConfig.gpus`, which excludes `simulation_gpus`.
        hosts: each population's node (`population_hosts`).
        dragon: whether this runs under Dragon.

    Returns:
        None when `simulation_gpus` is None: each population keeps `PopulationConfig.gpus`, or runs
        its simulations on CPUs.

    Raises:
        ValueError: both `simulation_gpus` and `gpus` are set, or `node_gpus` refuses a node's.
    """
    if simulation_gpus is None:
        return None
    if gpus is not None:
        raise ValueError("give simulation_gpus or population.gpus, not both")
    on_node: dict[str | None, list[int]] = defaultdict(list)  # node -> its populations, in order
    for i, h in enumerate(hosts):
        on_node[h].append(i)
    out: list[list[int]] = [[] for _ in hosts]
    for h, members in on_node.items():
        found = node_gpus(simulation_gpus, h, dragon)
        for k, i in enumerate(members):
            out[i] = pools._split_gpus(found, k, len(members))
    return out


def check_gpus(simulation_gpus: Any, gpus: list[int] | None, hosts: list[str | None], dragon: bool) -> None:
    """Refuse GPU settings that do not hold, before anything starts.

    It refuses what `population_gpus` refuses and, under Dragon, a GPU id that Dragon does not list
    on its population's node. Each population would refuse the last in its own process, once the
    store, the MCP servers, the tool services and every other population had started. The arguments
    are `population_gpus`'s.

    Raises:
        ValueError: a setting that does not hold.
    """
    placed = population_gpus(simulation_gpus, gpus, hosts, dragon)
    if placed is None:
        placed = [list(gpus or [])] * len(hosts)
    if not dragon:
        return
    on_node: dict[str | None, set[int]] = defaultdict(set)  # node -> its populations' GPUs
    for h, ids in zip(hosts, placed, strict=True):
        on_node[h].update(ids)
    for h, ids in on_node.items():
        if not ids:
            continue
        node = h if h is not None else dragon_host()
        listed = dragon_gpus(node)
        if wrong := sorted(ids - set(listed)):
            raise ValueError(f"node {node!r} has no GPU {wrong}: Dragon lists {listed} there")


def on_node(host: str | None) -> dict:
    """Return the AsyncFlow task description that starts a population as a Dragon process on `host`.

    The process is the population's own, on RHAPSODY's native backend; with `host` None, anywhere. The
    process template holds the host's policy and `cwd`: a template that holds only a policy would send
    the task to the mini-app's pool of workers, not to a process of its own.
    """
    # Stands in for AsyncFlow's placement keys (radical.asyncflow#134): once a task can carry
    # placement={"host": host}, the population's task can say it there, with process_template={}.
    if host is None:
        return {"process_template": {}}
    from dragon.infrastructure.policy import Policy

    policy = Policy(placement=Policy.Placement.HOST_NAME, host_name=host)
    return {"process_template": {"policy": policy, "cwd": os.getcwd()}}


def native_backend_kwargs(cfg: PopulationConfig) -> dict:
    """Return the keyword arguments of the population's RHAPSODY native backend.

    It has `workers` CPU workers and `gpu_slots` workers per GPU; with a `host`, on that node only,
    which must be the node this process runs on. `hosts=` keeps the backend's workers, its unplaced
    tasks and its process slots on the node; without it, each population's backend would start
    `workers` workers on every node of the runtime. A GPU-only population (`workers=0`) starts no CPU
    workers, so it does without.

    Raises:
        RuntimeError: the population is placed on another node than this process's, or it has CPU
            workers and this RHAPSODY's backend has no `hosts=`.
    """
    kwargs: dict = {"workers_per_node": cfg.workers, "gpu_workers_per_set": cfg.gpu_slots}
    if cfg.host is None:
        return kwargs
    here = dragon_host()
    if here != cfg.host:
        raise RuntimeError(f"population placed on {cfg.host!r} runs on {here!r}")
    if native_backend_takes_hosts():
        kwargs["hosts"] = [cfg.host]
    elif cfg.workers:
        raise RuntimeError(
            "RHAPSODY's DragonNativeExecutionBackend has no hosts=: its CPU workers would start on every node"
        )
    return kwargs


def node_samplers(cfg: PopulationConfig) -> bool:
    """Return whether the population's RHAPSODY telemetry samples the nodes: as asked, else only on one node."""
    return cfg.node_samplers if cfg.node_samplers is not None else cfg.host is None


def without_node_samplers() -> None:
    """Keep RHAPSODY's Dragon resource adapter, in this process, from starting its samplers.

    RHAPSODY attaches it to every Dragon backend's telemetry, with no option to leave it out; it
    starts a Dragon process group of one sampler per node of the runtime. This replaces the adapter's
    `start` for the whole process: only for a population in a process of its own (under Dragon), where
    the population's backend is the only one.
    """
    from rhapsody.telemetry.adapters.dragon import DragonTelemetryAdapter

    DragonTelemetryAdapter.start = lambda self: None


def dragon_host() -> str:
    """Return the name of the Dragon node this process runs on, as Dragon's policies name it."""
    from dragon.native.machine import current

    return current().hostname  # as RHAPSODY's native backend names this node


def native_backend_takes_hosts() -> bool:
    """Return whether RHAPSODY's native Dragon backend can be kept to some nodes (`hosts=`, rhapsody#169)."""
    from rhapsody.backends import DragonNativeExecutionBackend

    return "hosts" in inspect.signature(DragonNativeExecutionBackend.__init__).parameters


def dragon_gpus(host: str) -> list[int]:
    """Return the GPUs Dragon lists on `host`.

    The list is empty when Dragon finds none: on some machines it needs the CUDA runtime's
    unversioned `libcudart.so` on `LD_LIBRARY_PATH` to find them.

    Raises:
        ValueError: `host` is not a node of this Dragon runtime.
    """
    from dragon.native.machine import Node, System

    for h_uid in System().nodes:
        node = Node(h_uid)
        if node.hostname == host:
            return list(node.gpus or [])
    raise ValueError(f"{host!r} is not a node of this Dragon runtime")


def pinned(tool: Any, host: str, gpu: int) -> Any:
    """Return a copy of Flowgentic task tool `tool` whose tasks run on GPU `gpu` of `host`.

    Under RHAPSODY's native backend they run on a pool worker for that GPU, which Dragon pins to it
    (`CUDA_VISIBLE_DEVICES` on NVIDIA GPUs, `ROCR_VISIBLE_DEVICES` on AMD ones). The task carries
    `process_template={"policy": Policy(host, gpu_affinity=[gpu])}`: a template that holds only a
    policy naming a host and GPUs sends a function task to the pool.

    Raises:
        ValueError: the tool gives its tasks a process template already.
    """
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


def on_dragon_gpus(agent: Any, gpus: list[int], host: str | None = None) -> tuple[Any, list | None]:
    """Return a population's agent on its GPUs of its Dragon node, and its simulation's variants.

    For a scripted agent with several GPUs the variants are its simulation's tool on each GPU, for its
    runner to choose from at each call; else None. A tool-calling agent's runner (Flowgentic's
    `LoopRunner`) does not choose per call: it takes one GPU per population. AUTONMI does not use
    Flowgentic 0.7.0's placement of each call (`ToolRuntime(place=...)`) yet.

    Args:
        agent: a `ScriptedAgent` or a `ToolAgent`.
        gpus: the population's GPU ids on its node, at least one.
        host: the node, this process's by default.

    Raises:
        ValueError: a tool-calling agent has several GPUs, or a GPU is not on the node (`on_dragon_gpu`).
    """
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
    """Return a population's agent with its task tools pinned to its GPU on its Dragon node (`pinned`).

    Args:
        agent: a `ScriptedAgent` or a `ToolAgent`.
        gpus: one GPU id, in the job's numbering on the node.
        host: the node, this process's by default.

    Raises:
        ValueError: `gpus` is not one id, or Dragon does not list it on the node.
    """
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
    tools = [pinned(t, host, gpus[0]) if pools._is_task_tool(t) else t for t in agent.tools]
    return dataclasses.replace(agent, tools=tools)

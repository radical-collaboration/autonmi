"""Where the components run: under one Dragon runtime, or in threads of this process.

Both give the launcher the same four things: a store, queues, a way to start a component (a
function and its arguments), and a teardown.

- `DragonRuntime`: RaDEX on a Dragon distributed dictionary started through RHAPSODY's
  `DragonDataBackend` (managers of 2 GiB or less), Dragon queues, and Dragon processes. Run the
  launcher under `dragon`. The runtime may span several nodes: the dictionary then has managers on
  every node, and a component or a queue can be placed on a node by its hostname.
- `LocalRuntime`: a dictionary in this process, `queue.Queue`s and threads. For tests and CI: the
  same code paths, with a thread pool in place of RHAPSODY's native backend. It has one node, and
  ignores placements.

Both name their nodes (`nodes`, the launcher's node first) and the launcher's node (`head`).
"""

from __future__ import annotations

import queue
import socket
import threading
import uuid

GiB = 1024**3


def assign_hosts(processes: int, nodes: list[str]) -> list[str]:
    """The node of each of `processes` agent processes: contiguous blocks, as even as they can be.

    Process i goes to node i * N // processes, so with 4 processes on 2 nodes, processes 0 and 1 run
    on the first node and 2 and 3 on the second. With fewer processes than nodes, some nodes get none.
    """
    if not nodes:
        raise ValueError("no nodes to place agent processes on")
    return [nodes[i * len(nodes) // processes] for i in range(processes)]


class LocalRuntime:
    kind = "local"
    compute = "local"

    def __init__(self) -> None:
        self.threads: list[threading.Thread] = []
        self.spec: str | None = None
        self.head = socket.gethostname()
        self.nodes = [self.head]

    async def start_store(self) -> str:
        self.spec = f"memory:{uuid.uuid4().hex}"
        return self.spec

    def queue(self, maxsize: int = 0, host: str | None = None):
        return queue.Queue(maxsize)

    def start(self, target, args: tuple, name: str, host: str | None = None):
        t = threading.Thread(target=target, args=args, name=name, daemon=True)
        t.start()
        self.threads.append(t)
        return t

    def describe(self) -> dict:
        return {"kind": self.kind, "nodes": self.nodes}

    async def stop(self) -> None:
        from rascal.store import forget_store

        for t in self.threads:
            t.join(timeout=30)
        if self.spec:
            forget_store(self.spec)


class DragonRuntime:
    kind = "dragon"
    compute = "native"

    def __init__(self, managers: int = 4, manager_gib: float = 2.0) -> None:
        if manager_gib > 2.0:
            raise ValueError("RaDEX managers stay at 2 GiB or less until Dragon fixes the put cost (S2)")
        self.managers = managers  # per node
        self.manager_gib = manager_gib
        self.data = None
        self.procs: list = []
        from dragon.native.machine import Node, System
        from dragon.native.machine import current as current_node

        self.head = current_node().hostname
        others = [Node(h_uid).hostname for h_uid in System().nodes]
        self.nodes = [self.head] + [h for h in others if h != self.head]

    def _policy(self, host: str | None):
        if host is None:
            return None
        if host not in self.nodes:
            # Dragon aborts the whole runtime on an unknown host, so check first.
            raise ValueError(f"{host!r} is not a node of this runtime: {self.nodes}")
        from dragon.infrastructure.policy import Policy

        return Policy(placement=Policy.Placement.HOST_NAME, host_name=host)

    async def start_store(self) -> str:
        from rhapsody.backends.data.dragon import DragonDataBackend

        n = len(self.nodes)
        self.data = DragonDataBackend(
            name="radex",
            managers_per_node=self.managers,
            n_nodes=n,
            total_mem=int(n * self.managers * self.manager_gib * GiB),
        )
        await self.data.start()
        return "radex:" + self.data.endpoints[0].serialize()

    def queue(self, maxsize: int = 4096, host: str | None = None):
        from dragon.native.queue import Queue

        policy = self._policy(host)
        if policy is None:
            return Queue(maxsize=maxsize, block_size=4096)
        return Queue(maxsize=maxsize, block_size=4096, policy=policy)

    def start(self, target, args: tuple, name: str, host: str | None = None):
        from dragon.native.process import Process

        policy = self._policy(host)
        p = Process(target, args=args) if policy is None else Process(target, args=args, policy=policy)
        p.start()
        self.procs.append(p)
        return p

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "nodes": self.nodes,
            "dictionary_managers": self.managers * len(self.nodes),
            "dictionary_managers_per_node": self.managers,
            "manager_gib": self.manager_gib,
        }

    def dictionary_stats(self) -> dict | None:
        try:
            stats = self.data._ddict.stats
        except Exception:  # noqa: BLE001
            return None
        return {
            "managers": len(stats),
            "keys": sum(s.num_keys for s in stats),
            "used_bytes": sum(s.total_used_bytes for s in stats),
            "max_manager_utilization_percent": round(max(s.pool_utilization for s in stats), 2),
        }

    async def stop(self) -> None:
        for p in self.procs:
            try:
                p.join(timeout=60)
            except Exception:  # noqa: BLE001
                pass
        if self.data is not None:
            await self.data.shutdown()

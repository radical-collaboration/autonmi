"""Where the components run: under one Dragon runtime, or in threads of this process.

Both give the launcher the same four things: a store, queues, a way to start a component (a
function and its arguments), and a teardown.

- `DragonRuntime`: RaDEX on a Dragon distributed dictionary started through RHAPSODY's
  `DragonDataBackend` (managers of 2 GiB or less), Dragon queues, and Dragon processes. Run the
  launcher under `dragon`.
- `LocalRuntime`: a dictionary in this process, `queue.Queue`s and threads. For tests and CI: the
  same code paths, with a thread pool in place of RHAPSODY's native backend.
"""

from __future__ import annotations

import queue
import threading
import uuid

GiB = 1024**3


class LocalRuntime:
    kind = "local"
    compute = "local"

    def __init__(self) -> None:
        self.threads: list[threading.Thread] = []
        self.spec: str | None = None

    async def start_store(self) -> str:
        self.spec = f"memory:{uuid.uuid4().hex}"
        return self.spec

    def queue(self, maxsize: int = 0):
        return queue.Queue(maxsize)

    def start(self, target, args: tuple, name: str):
        t = threading.Thread(target=target, args=args, name=name, daemon=True)
        t.start()
        self.threads.append(t)
        return t

    def describe(self) -> dict:
        return {"kind": self.kind}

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
        self.managers = managers
        self.manager_gib = manager_gib
        self.data = None
        self.procs: list = []

    async def start_store(self) -> str:
        from rhapsody.backends.data.dragon import DragonDataBackend
        from dragon.native.machine import System

        self.data = DragonDataBackend(
            name="radex",
            managers_per_node=self.managers,
            n_nodes=System().nnodes,
            total_mem=int(self.managers * self.manager_gib * GiB),
        )
        await self.data.start()
        return "radex:" + self.data.endpoints[0].serialize()

    def queue(self, maxsize: int = 4096):
        from dragon.native.queue import Queue

        return Queue(maxsize=maxsize, block_size=4096)

    def start(self, target, args: tuple, name: str, host_name: str | None = None):
        from dragon.native.process import Process
        from dragon.infrastructure.policy import Policy
        import socket

        policy = Policy(placement=Policy.Placement.HOST_NAME, host_name=socket.gethostname())
        p = Process(target, args=args, policy=policy)
        p.start()
        self.procs.append(p)
        return p

    def describe(self) -> dict:
        return {"kind": self.kind, "dictionary_managers": self.managers, "manager_gib": self.manager_gib}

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

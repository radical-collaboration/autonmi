"""Where the components run: under one Dragon runtime, or in threads of this process.

Both give a campaign the same four things: a store, queues, a way to start a component (a function and
its arguments), and a teardown.

- `DragonRuntime`: RaDEX on a Dragon distributed dictionary started through RHAPSODY's
  `DragonDataBackend` (managers of 2 GiB or less), Dragon queues, and Dragon processes. Run the
  launcher under `dragon`. The runtime may span several nodes: the dictionary then has `managers`
  on every node, and a component or a queue can be placed on a node by its hostname.
- `LocalRuntime`: a dictionary in this process, `queue.Queue`s and threads. For tests and CI: the
  same code paths, with a thread pool in place of RHAPSODY's native backend. It has one node, and
  ignores placements.

Both name their nodes (`nodes`, the launcher's first) and the launcher's node (`head`). A Dragon
runtime reads them from Dragon the first time they are asked for, so it can be built outside Dragon.
"""

from __future__ import annotations

import logging
import math
import numbers
import queue
import socket
import threading
import time
import uuid
from collections.abc import Callable

__all__ = ["DragonRuntime", "LocalRuntime"]

log = logging.getLogger(__name__)

GiB = 1024**3

# The store's managers' timeout under Dragon, in seconds (`CampaignConfig.store_timeout_s`). A third
# of the clients' own 30 s (Flowgentic's `RadexStore`): a manager stuck on a client that stopped
# reading gives up on it, and answers the clients that wait behind it before they give up. Dragon
# also bounds the store's start with it, which took at most 1.9 s on three nodes with 4 or 8
# managers on each (Dragon 0.15).
STORE_TIMEOUT_S = 10.0


def _timed_out(exc: BaseException | None) -> bool:
    """Return whether a timeout is among `exc` and the exceptions that led to it.

    Dragon's own timeouts (`dragon.fli.DragonFLITimeoutError`, `DDictTimeoutError`) come wrapped in
    DDict's and RHAPSODY's `RuntimeError`s, as their causes or contexts.
    """
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__:
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


class LocalRuntime:
    """Components in threads of this process, a memory store and `queue.Queue`s, on one node.

    Attributes:
        kind: `"local"`.
        head: this machine's hostname.
        nodes: `[head]`.
        threads: the threads `start` started.
        spec: the store's spec once `start_store` has run, else None.
    """

    kind = "local"

    def __init__(self) -> None:
        self.threads: list[threading.Thread] = []
        self.spec: str | None = None
        self.head = socket.gethostname()
        self.nodes = [self.head]

    async def start_store(self) -> str:
        """Return a new memory store's spec (`memory:<name>`): the store lives in this process."""
        self.spec = f"memory:{uuid.uuid4().hex}"
        return self.spec

    def queue(self, maxsize: int = 0, host: str | None = None):
        """Return a `queue.Queue` of at most `maxsize` items (0: no limit). `host` is ignored."""
        return queue.Queue(maxsize)

    def start(self, target: Callable, args: tuple, name: str, host: str | None = None):
        """Start `target(*args)` in a daemon thread named `name`, and return the thread. `host` is ignored."""
        t = threading.Thread(target=target, args=args, name=name, daemon=True)
        t.start()
        self.threads.append(t)
        return t

    async def stop(self) -> None:
        """Wait up to 30 s for each thread `start` started, then forget the store.

        A thread still running after its 30 s is left to run: it is a daemon.
        """
        from autonmi.store import forget_store

        for t in self.threads:
            t.join(timeout=30)
        if self.spec:
            forget_store(self.spec)


class DragonRuntime:
    """Components as Dragon processes, Dragon queues and RaDEX's store, over every node of the runtime.

    It can be built outside Dragon: `nodes` and `head` are read from Dragon the first time they are
    asked for. Everything else needs a process under `dragon`.

    Args:
        managers: RaDEX's managers on each node.
        manager_gib: each manager's memory, in GiB, at most 2.
        timeout_s: the store's timeout, Dragon's DDict `timeout`, in seconds: how long each of a
            manager's sends and receives may wait, and how long its start may take
            (`start_store`). None: no limit.

    Attributes:
        kind: `"dragon"`.
        managers: RaDEX's managers on each node.
        manager_gib: each manager's memory, in GiB.
        timeout_s: the store's timeout, in seconds, or None.
        data: RHAPSODY's `DragonDataBackend` once `start_store` has run, else None.
        procs: the processes `start` started.

    Raises:
        ValueError: `manager_gib` is above 2, or `timeout_s` is neither None nor a positive number.
    """

    kind = "dragon"

    def __init__(self, managers: int = 4, manager_gib: float = 2.0, timeout_s: float | None = STORE_TIMEOUT_S) -> None:
        if manager_gib > 2.0:
            raise ValueError("RaDEX managers stay at 2 GiB or less until Dragon fixes the put cost")
        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, numbers.Real)
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError(f"store_timeout_s must be None or a positive number of seconds, not {timeout_s!r}")
        self.managers = managers  # per node
        self.manager_gib = manager_gib
        self.timeout_s = timeout_s
        self.data = None
        self.procs: list = []
        self._nodes: list[str] | None = None

    @property
    def nodes(self) -> list[str]:
        """The runtime's nodes by hostname, as Dragon's policies name them, this process's first."""
        if self._nodes is None:
            from dragon.native.machine import Node, System
            from dragon.native.machine import current as current_node

            head = current_node().hostname
            others = [Node(h_uid).hostname for h_uid in System().nodes]
            self._nodes = [head] + [h for h in others if h != head]
        return self._nodes

    @property
    def head(self) -> str:
        """The node this process (the launcher, the mini-app) runs on."""
        return self.nodes[0]

    def _policy(self, host: str | None):
        if host is None:
            return None
        if host not in self.nodes:  # Dragon aborts the whole runtime on an unknown host: check first
            raise ValueError(f"{host!r} is not a node of this runtime: {self.nodes}")
        from dragon.infrastructure.policy import Policy

        return Policy(placement=Policy.Placement.HOST_NAME, host_name=host)

    async def start_store(self) -> str:
        """Start RaDEX's dictionary, `managers` managers on every node, and return its spec (`radex:<descriptor>`).

        The dictionary gets `timeout_s` as Dragon's DDict `timeout`. Its managers keep it: without
        one, a manager waits forever on a send, so one client that stops reading, as on a slow or
        stuck node, stops the manager for every client. Dragon 0.15 bounds the start with the same
        timeout and has no other: each manager waits that long for the others to start, and this
        call that long for all of them. A start that takes more than half of it is logged as a
        warning.

        A start that fails leaves what it started of the store, the orchestrator and the managers
        that started, running until the Dragon runtime ends: RHAPSODY keeps no handle to them, and
        `stop` cannot end them. Under Dragon 0.15 they end with the runtime, which exits normally.

        Raises:
            TimeoutError: The start timed out: Dragon bounds it with `timeout_s`. Dragon's own error is
                its cause.
            rhapsody.backends.data.base.DataBackendStartupError: It failed otherwise.
        """
        from rhapsody.backends.data.dragon import DragonDataBackend

        n = len(self.nodes)
        self.data = DragonDataBackend(
            name="radex",
            managers_per_node=self.managers,
            n_nodes=n,
            total_mem=int(n * self.managers * self.manager_gib * GiB),
            timeout=self.timeout_s,
        )
        t0 = time.monotonic()
        try:
            await self.data.start()
        except Exception as exc:
            if self.timeout_s is not None and _timed_out(exc):
                raise TimeoutError(
                    f"RaDEX's store did not start within store_timeout_s ({self.timeout_s} s), with "
                    f"{self.managers} managers on each of {n} nodes; it failed after {time.monotonic() - t0:.1f} s. "
                    "Dragon bounds the start with store_timeout_s: raise it"
                ) from exc
            raise
        took = time.monotonic() - t0
        started = f"RaDEX's store started in {took:.1f} s, with {self.managers} managers on each of {n} nodes"
        if self.timeout_s is not None and took > self.timeout_s / 2:
            log.warning(
                "%s: more than half of store_timeout_s (%s s), which bounds the start; raise it",
                started,
                self.timeout_s,
            )
        else:
            log.info("%s", started)
        return "radex:" + self.data.endpoints[0].serialize()

    def queue(self, maxsize: int = 4096, host: str | None = None):
        """Return a Dragon queue of at most `maxsize` items, in `host`'s memory when given.

        Without `host`, Dragon places it. A campaign puts every tool-service queue on the services'
        node, whichever side reads it (`Campaign.start_services`).

        Raises:
            ValueError: `host` is not a node of this runtime.
        """
        from dragon.native.queue import Queue

        policy = self._policy(host)
        if policy is None:
            return Queue(maxsize=maxsize, block_size=4096)
        return Queue(maxsize=maxsize, block_size=4096, policy=policy)

    def start(self, target: Callable, args: tuple, name: str, host: str | None = None):
        """Start `target(*args)` as a Dragon process, on `host` when given, else where Dragon puts it.

        Returns the process. `name` is not used: the local runtime names its threads with it.

        Raises:
            ValueError: `host` is not a node of this runtime.
        """
        from dragon.native.process import Process

        policy = self._policy(host)
        p = Process(target, args=args) if policy is None else Process(target, args=args, policy=policy)
        p.start()
        self.procs.append(p)
        return p

    async def stop(self) -> None:
        """Wait up to 60 s for each process `start` started, then shut the store down.

        A process still running after its 60 s is left to Dragon.
        """
        for p in self.procs:
            try:
                p.join(timeout=60)
            except Exception:  # noqa: BLE001, S110 - a process that does not join is left to Dragon
                pass
        if self.data is not None:
            await self.data.shutdown()

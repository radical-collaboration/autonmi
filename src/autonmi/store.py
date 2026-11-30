"""Where agents keep their state and simulations their results: Flowgentic's stores, by spec.

`open_store(spec)` returns this process's store for a spec, made once and reused:

- `radex:<descriptor>`: Flowgentic's `RadexStore`, RaDEX's client on a Dragon distributed
  dictionary, from the descriptor that RHAPSODY's `DragonDataBackend` hands back;
- `memory:<name>`: Flowgentic's `MemoryStore`, a dictionary in this process, for tests and local
  runs, shared by its threads.

Both are Flowgentic `KeyValueStore`s, so Flowgentic's loop keeps the agents' state in them, and both
hold float64 tensors (`put_tensor`, `get_tensor`). Their `get` raises `KeyError` for a missing key
without a default, and deleting a missing key is not an error.

Code on an event loop calls a store with `await awaited(store, "put", key, value)`: a call made on
the loop that waits, as for a manager on a slow node, holds every agent of the process.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from flowgentic.store import MemoryStore, RadexStore

__all__ = ["awaited", "forget_store", "open_store"]

_stores: dict[str, MemoryStore | RadexStore] = {}
_stores_lock = threading.Lock()

# The threads `awaited` runs a store's sync calls on: this process's, made on the first such call,
# and shut down by `_close_threads`; a forked child makes its own. Not the event loop's default
# executor, which RHAPSODY and AUTONMI's model recovery use too: Flowgentic 0.7.0's RadexStore makes
# one call at a time, so while a manager does not answer, every store call waits, and would hold
# every thread of that executor. Four: such a store gains nothing from more, and a store that can
# make calls at once makes four.
STORE_THREADS = 4
_threads: ThreadPoolExecutor | None = None
_threads_lock = threading.Lock()


def open_store(spec: str) -> MemoryStore | RadexStore:
    """Return this process's store for `spec`, made on the first call and reused after.

    Safe to call from several threads: they all get the same store.

    Args:
        spec: `radex:<descriptor>` or `memory:<name>` (see the module's docstring).

    Raises:
        ValueError: `spec` is of neither kind.
        ModuleNotFoundError: A `radex:` spec, and RaDEX is not installed.
    """
    with _stores_lock:
        store = _stores.get(spec)
        if store is None:
            kind, _, arg = spec.partition(":")
            if kind == "memory":
                store = MemoryStore()
            elif kind == "radex":
                store = RadexStore.attach(arg)
            else:
                raise ValueError(f"unknown store spec {spec[:40]!r}")
            _stores[spec] = store
        return store


def forget_store(spec: str) -> None:
    """Drop this process's store for `spec`; a spec never opened is not an error.

    The next `open_store(spec)` of a `memory:` spec makes a new, empty store. Flowgentic keeps one
    RaDEX client per descriptor and process, so that of a `radex:` spec returns the same client.
    """
    with _stores_lock:
        _stores.pop(spec, None)


async def awaited(store: Any, name: str, *args: Any) -> Any:
    """Return `store.<name>(*args)`, called off the event loop.

    It awaits the store's own async call (`a<name>`, as Flowgentic's `RadexStore` has after 0.7.0),
    which waits only for the manager that holds the key. Else it runs the call on one of
    `STORE_THREADS` threads of the process's own, not on the loop's default executor. A
    `MemoryStore`, whose calls never wait, is called on the loop.

    A cancelled call that has started still completes: a thread cannot be stopped, and RadexStore's
    async calls run on threads too. So a put can land in the store after its agent was cancelled.
    A call still queued for a thread when it is cancelled does not run.

    Args:
        store: A store from `open_store`, or another Flowgentic `KeyValueStore`.
        name: The call: `get`, `put`, `delete`, `contains`, `get_tensor` or `put_tensor`.
        *args: The call's arguments.
    """
    acall = getattr(store, "a" + name, None)
    if acall is not None:
        return await acall(*args)
    call = getattr(store, name)
    if isinstance(store, MemoryStore):
        return call(*args)
    loop = asyncio.get_running_loop()
    run = functools.partial(contextvars.copy_context().run, call, *args)
    global _threads
    with _threads_lock:  # not shut down between being taken and given the call
        if _threads is None:
            _threads = ThreadPoolExecutor(STORE_THREADS, thread_name_prefix="autonmi-store")
        future = loop.run_in_executor(_threads, run)
    return await future


def _close_threads() -> None:
    """Shut down the threads `awaited` runs store calls on, without waiting for them.

    The calls already given to them still run, and the threads end once they have. The next store
    call that needs a thread makes new ones. A campaign calls it when it closes, and a population in
    a process of its own when its agents have ended.
    """
    global _threads
    with _threads_lock:
        threads, _threads = _threads, None
    if threads is not None:
        threads.shutdown(wait=False)


def _forget_threads_after_fork() -> None:
    # A forked child has the parent's pool without its threads, so a call given to it never runs;
    # and a thread that did not survive the fork may hold the lock. The child makes its own.
    global _threads, _threads_lock
    _threads = None
    _threads_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_threads_after_fork)

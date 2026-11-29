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
import threading
from typing import Any

from flowgentic.store import MemoryStore, RadexStore

__all__ = ["awaited", "forget_store", "open_store"]

_stores: dict[str, MemoryStore | RadexStore] = {}
_stores_lock = threading.Lock()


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
    which waits only for the manager that holds the key; else it runs the call on a thread. A
    `MemoryStore`, whose calls never wait, is called on the loop.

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
    return await asyncio.to_thread(call, *args)

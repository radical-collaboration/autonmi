"""Where agents keep their state and simulations their results: Flowgentic's stores, by spec.

`open_store(spec)` returns this process's store for a spec, made once and reused:

- `radex:<descriptor>`: Flowgentic's `RadexStore`, RaDEX's client on a Dragon distributed
  dictionary, from the descriptor that RHAPSODY's `DragonDataBackend` hands back;
- `memory:<name>`: Flowgentic's `MemoryStore`, a dictionary in this process, for tests and local
  runs, shared by its threads.

Both are Flowgentic `KeyValueStore`s, so Flowgentic's loop keeps the agents' state in them, and both
hold float64 tensors (`put_tensor`, `get_tensor`).
"""

from __future__ import annotations

import threading

from flowgentic.store import MemoryStore, RadexStore

__all__ = ["forget_store", "open_store"]

_stores: dict[str, MemoryStore | RadexStore] = {}
_stores_lock = threading.Lock()


def open_store(spec: str) -> MemoryStore | RadexStore:
    """Return this process's store for `spec`, made on the first call and reused after.

    Args:
        spec: `radex:<descriptor>` or `memory:<name>` (see the module's docstring).

    Raises:
        ValueError: `spec` is of neither kind.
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
    """Drop this process's store for `spec`: the next `open_store(spec)` makes a new one."""
    with _stores_lock:
        _stores.pop(spec, None)

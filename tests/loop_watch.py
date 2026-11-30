"""A store that waits as a slow node's manager does, and a watch on the event loop meanwhile.

`run_watched` runs a definition's agents as one population on a `WaitingStore`, with `Ticks` ticking
on the population's event loop. Each of the store's waiting calls waits until the loop has ticked
three times, or `patience_s`, and records the ticks it saw: a call made on the loop sees none, since
the loop cannot tick while it waits; a call awaited off the loop sees three.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from flowgentic.store import MISSING, MemoryStore


class Ticks:
    """A counter that a task on the event loop increments every 5 ms."""

    def __init__(self) -> None:
        self.n = 0

    async def run(self) -> None:
        while True:
            self.n += 1
            await asyncio.sleep(0.005)


class WaitingStore:
    """A sync store, neither a `MemoryStore` nor with async calls, whose calls named in `waits` wait
    for the loop to tick (see the module). `seen` lists each such call and the ticks it saw."""

    def __init__(self, ticks: Ticks, waits: tuple[str, ...], patience_s: float = 0.5) -> None:
        self._inner = MemoryStore()
        self._ticks, self._waits, self._patience_s = ticks, waits, patience_s
        self._lock = threading.Lock()
        self.seen: list[tuple[str, int]] = []

    def _wait(self, name: str) -> None:
        if name not in self._waits:
            return
        start, deadline = self._ticks.n, time.monotonic() + self._patience_s
        while self._ticks.n < start + 3 and time.monotonic() < deadline:
            time.sleep(0.002)
        with self._lock:
            self.seen.append((name, self._ticks.n - start))

    def get(self, key: str, default: Any = MISSING) -> Any:
        self._wait("get")
        return self._inner.get(key, default)

    def put(self, key: str, value: Any) -> None:
        self._wait("put")
        self._inner.put(key, value)

    def delete(self, key: str) -> None:
        self._wait("delete")
        self._inner.delete(key)

    def contains(self, key: str) -> bool:
        self._wait("contains")
        return self._inner.contains(key)


def run_watched(definition: Any, store: WaitingStore, ticks: Ticks, run_dir: Path, **settings: Any) -> Any:
    """Run `definition`'s agents as one population on `store`, with `ticks` on its event loop, and
    return the population's result. `settings` are `PopulationConfig`'s."""
    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import _close_threads

    async def main():
        ticker = asyncio.create_task(ticks.run())
        try:
            cfg = PopulationConfig(**{"stagger_interval_s": 0.0, **settings})
            specs = list(definition.agents())
            return await run_population(definition, 0, specs, run_dir, cfg, store, "memory:unused")
        finally:
            ticker.cancel()

    try:
        return asyncio.run(main())
    finally:
        _close_threads()  # as the campaign would

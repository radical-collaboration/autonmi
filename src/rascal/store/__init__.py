"""Where agents keep their state and simulations their results.

`open_store(spec)` returns this process's store for a spec, made once and reused:

- `radex:<descriptor>`: RaDEX's client on a Dragon distributed dictionary, from the descriptor that
  RHAPSODY's `DragonDataBackend` hands back;
- `memory:<name>`: a dictionary in this process, for tests and local runs, shared by its threads.

Every call is timed by operation, for the run's RaDEX metrics.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

_MISSING = object()


class LogHistogram:
    """Counts of positive values in logarithmic buckets, 20 per decade (from spike part 1).

    Percentiles are accurate to a bucket, about 12 %, and memory does not grow with the count.
    """

    PER_DECADE = 20

    def __init__(self, low: float = 1e-7, high: float = 1e4) -> None:
        self.low_exp = math.floor(math.log10(low))
        self.n = (math.ceil(math.log10(high)) - self.low_exp) * self.PER_DECADE + 1
        self.counts = [0] * self.n
        self.count = 0
        self.total = 0.0
        self.max = 0.0

    def add(self, x: float) -> None:
        self.count += 1
        self.total += x
        self.max = max(self.max, x)
        if x <= 0:
            i = 0
        else:
            i = int((math.log10(x) - self.low_exp) * self.PER_DECADE)
            i = min(max(i, 0), self.n - 1)
        self.counts[i] += 1

    def merge(self, other: LogHistogram) -> None:
        for i, c in enumerate(other.counts):
            self.counts[i] += c
        self.count += other.count
        self.total += other.total
        self.max = max(self.max, other.max)

    def percentile(self, p: float) -> float | None:
        if not self.count:
            return None
        rank = p / 100 * self.count
        seen = 0
        for i, c in enumerate(self.counts):
            seen += c
            if seen >= rank and c:
                return min(10 ** (self.low_exp + (i + 1) / self.PER_DECADE), self.max)
        return self.max

    def summary(self, scale: float = 1.0, digits: int = 4) -> dict:
        if not self.count:
            return {"count": 0}
        return {
            "count": self.count,
            "mean": round(scale * self.total / self.count, digits),
            "p50": round(scale * self.percentile(50), digits),
            "p99": round(scale * self.percentile(99), digits),
            "max": round(scale * self.max, digits),
            "total_s": round(self.total, 3),
        }


class Store:
    """A key-value store of picklable values and float64 tensors, with every call timed."""

    def __init__(self) -> None:
        self.times: dict[str, LogHistogram] = {}
        self.errors = 0
        self._lock = threading.Lock()

    def _timed(self, op: str, fn, *args):
        t = time.perf_counter()
        try:
            return fn(*args)
        except KeyError:
            op += "_miss"
            raise
        except Exception:
            with self._lock:
                self.errors += 1
            raise
        finally:
            dt = time.perf_counter() - t
            with self._lock:
                h = self.times.get(op)
                if h is None:
                    h = self.times[op] = LogHistogram()
                h.add(dt)

    def put(self, key: str, value: Any) -> None:
        self._timed("put", self._put, key, value)

    def get(self, key: str, default: Any = _MISSING) -> Any:
        try:
            return self._timed("get", self._get, key)
        except KeyError:
            if default is _MISSING:
                raise
            return default

    def contains(self, key: str) -> bool:
        return self._timed("contains", self._contains, key)

    def delete(self, key: str) -> None:
        self._timed("delete", self._delete, key)

    def delete_if_present(self, key: str) -> None:
        """Delete `key` if it exists. A RaDEX delete of a missing key blocks for the attach timeout (S2)."""
        if self.contains(key):
            self.delete(key)

    def put_tensor(self, key: str, array) -> None:
        self._timed("put_tensor", self._put_tensor, key, array)

    def get_tensor(self, key: str):
        return self._timed("get_tensor", self._get_tensor, key)

    def metrics(self) -> dict:
        with self._lock:
            calls = {op: h.summary(scale=1e6, digits=1) for op, h in sorted(self.times.items())}
            total = sum(h.total for h in self.times.values())
            count = sum(h.count for h in self.times.values())
        return {"calls_us": calls, "count": count, "total_s": round(total, 3), "errors": self.errors}

    # implemented by each store; a missing key raises KeyError
    def _put(self, key: str, value: Any) -> None: ...
    def _get(self, key: str) -> Any: ...
    def _contains(self, key: str) -> bool: ...
    def _delete(self, key: str) -> None: ...
    def _put_tensor(self, key: str, array) -> None: ...
    def _get_tensor(self, key: str): ...


class MemoryStore(Store):
    """A dictionary in this process. Values are pickled, as RaDEX would, so callers share nothing."""

    def __init__(self) -> None:
        super().__init__()
        self._d: dict[str, bytes] = {}
        self._data_lock = threading.Lock()

    def _put(self, key, value):
        import pickle

        data = pickle.dumps(value, protocol=5)
        with self._data_lock:
            self._d[key] = data

    def _get(self, key):
        import pickle

        with self._data_lock:
            data = self._d[key]
        return pickle.loads(data)

    def _contains(self, key):
        with self._data_lock:
            return key in self._d

    def _delete(self, key):
        with self._data_lock:
            del self._d[key]

    def _put_tensor(self, key, array):
        import numpy as np

        self._put(key, np.array(array, dtype=np.float64))

    def _get_tensor(self, key):
        return self._get(key)

    def keys(self) -> list[str]:
        with self._data_lock:
            return list(self._d)


class RadexStore(Store):
    """RaDEX's Dragon client. Imported only where RaDEX is built."""

    def __init__(self, descriptor: str, timeout: int = 30) -> None:
        super().__init__()
        from radex.clients.core import DragonClient
        from radex.exceptions import KeyNotFoundError
        from radex.handles.handles import IncomingHandle, OutgoingHandle

        self._client = DragonClient(descriptor, timeout)
        self._missing = KeyNotFoundError
        self._in = IncomingHandle
        self._out = OutgoingHandle

    def _put(self, key, value):
        self._client.put_picklable(key, value)

    def _get(self, key):
        try:
            return self._client.get_picklable(key)
        except self._missing as exc:
            raise KeyError(key) from exc

    def _contains(self, key):
        return self._client.contains(key)

    def _delete(self, key):
        self._client.delete_item(self._out(key))

    def _put_tensor(self, key, array):
        import numpy as np

        self._client.put_tensor(self._out(key), np.ascontiguousarray(array, dtype=np.float64))

    def _get_tensor(self, key):
        try:
            return self._client.get_tensor(self._in(key))
        except self._missing as exc:
            raise KeyError(key) from exc


_stores: dict[str, Store] = {}
_stores_lock = threading.Lock()


def open_store(spec: str) -> Store:
    """This process's store for `spec` (see the module's docstring)."""
    with _stores_lock:
        store = _stores.get(spec)
        if store is None:
            kind, _, arg = spec.partition(":")
            if kind == "memory":
                store = MemoryStore()
            elif kind == "radex":
                store = RadexStore(arg)
            else:
                raise ValueError(f"unknown store spec {spec[:40]!r}")
            _stores[spec] = store
        return store


def forget_store(spec: str) -> None:
    with _stores_lock:
        _stores.pop(spec, None)

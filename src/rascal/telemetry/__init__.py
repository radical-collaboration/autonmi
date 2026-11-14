"""Telemetry: agents in each state over time, per-call timings, and the process's own costs.

From spike part 1's metrics (loop lag, collector pauses, CPU, memory), with the loop lag weighted by
time (MTU-79's `lag_weighted.py`) and the agent-state counts the wider effort asks for.
"""

from __future__ import annotations

import asyncio
import gc
import os
import threading
import time
from array import array
from collections.abc import Iterable

import psutil

# --- agent states ---------------------------------------------------------------------------------

# Fine states, and the three the wider effort reports: working, waiting, making a model request.
NOT_STARTED, HOST, TOOL, MODEL_QUEUE, MODEL, SIM_WAIT, DONE = range(7)
STATE_NAMES = ("not_started", "host", "tool", "model_queue", "model_request", "sim_wait", "done")
CATEGORY = {
    "host": "working",  # in the agent process: LangGraph, cheap tools, the host
    "tool": "working",  # running a tool in the tool service (MCP)
    "model_queue": "waiting",  # queued for a model replica's admission
    "sim_wait": "waiting",  # suspended, or waiting, while its simulation is queued or runs
    "model_request": "model_request",  # in flight at a model server
}


class AgentStates:
    """How many agents are in each state, and the agent-seconds spent in each.

    `enter(agent, state)` moves an agent; it is called on the event loop. A sampler thread reads
    the counts every `interval` seconds into a time series, and with them any probes added with
    `add_probe(name, fn)`: `fn()` returns a list of numbers, read the same way.
    """

    def __init__(self, agents: Iterable[str], interval: float = 1.0) -> None:
        self.state: dict[str, int] = {a: NOT_STARTED for a in agents}
        self.counts = [0] * len(STATE_NAMES)
        self.counts[NOT_STARTED] = len(self.state)
        self.agent_seconds = [0.0] * len(STATE_NAMES)
        self._t = time.time()
        self.interval = interval
        self.series_t = array("d")
        self.series = [array("l") for _ in STATE_NAMES]
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self.probes: dict = {}
        self.probe_series: dict[str, list] = {}

    def add_probe(self, name: str, fn) -> None:
        self.probes[name] = fn
        self.probe_series[name] = []

    def _advance(self, now: float) -> None:
        dt = now - self._t
        if dt > 0:
            for s, c in enumerate(self.counts):
                if c:
                    self.agent_seconds[s] += c * dt
            self._t = now

    def enter(self, agent: str, state: int) -> int:
        """Move `agent` to `state`; returns the state it was in."""
        old = self.state[agent]
        if old != state:
            self._advance(time.time())
            self.counts[old] -= 1
            self.counts[state] += 1
            self.state[agent] = state
        return old

    def start(self) -> None:
        self._t = time.time()

        def run() -> None:
            while not self._halt.wait(self.interval):
                counts = list(self.counts)
                self.series_t.append(time.time())
                for s, c in enumerate(counts):
                    self.series[s].append(c)
                for name, fn in self.probes.items():
                    try:
                        self.probe_series[name].append(list(fn()))
                    except Exception:  # noqa: BLE001 - a probe must not stop the sampler
                        self.probe_series[name].append(None)

        self._thread = threading.Thread(target=run, name="agent-states", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._advance(time.time())
        self._halt.set()
        if self._thread is not None:
            self._thread.join()

    def summary(self) -> dict:
        names = STATE_NAMES
        secs = {n: round(self.agent_seconds[i], 1) for i, n in enumerate(names)}
        cats: dict[str, float] = {"working": 0.0, "waiting": 0.0, "model_request": 0.0}
        for n, c in CATEGORY.items():
            cats[c] += secs[n]
        active = sum(cats.values())
        peak = {n: max(self.series[i], default=0) for i, n in enumerate(names)}
        return {
            "agent_seconds": secs,
            "agent_seconds_by_category": {k: round(v, 1) for k, v in cats.items()},
            "share_by_category": {k: round(v / active, 4) if active else None for k, v in cats.items()},
            "peak_agents": peak,
        }

    def series_dict(self) -> dict:
        out = {"t": list(self.series_t), **{n: list(self.series[i]) for i, n in enumerate(STATE_NAMES)}}
        if self.probe_series:
            out["probes"] = self.probe_series
        return out


# --- loop lag, collector pauses, process resources -------------------------------------------------


class LoopLag:
    """Samples how late the event loop wakes a 100 ms timer. `weighted()` weighs each sample by its
    period, so a long block counts for its whole length (MTU-79)."""

    INTERVAL = 0.1

    def __init__(self) -> None:
        self.samples = array("d")
        self._task: asyncio.Task | None = None

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            t = loop.time()
            await asyncio.sleep(self.INTERVAL)
            self.samples.append(max(loop.time() - t - self.INTERVAL, 0.0))

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run())

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()

    def weighted(self) -> dict:
        lag = list(self.samples)
        if not lag:
            return {"samples": 0}
        total = sum(self.INTERVAL + x for x in lag)

        def p_over(x: float) -> float:
            return sum(max(v - x, 0.0) for v in lag) / total

        lo, hi = 0.0, max(lag)
        if p_over(0.0) <= 0.01:
            p99 = 0.0
        else:
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if p_over(mid) > 0.01 else (lo, mid)
            p99 = hi
        return {
            "samples": len(lag),
            "max_ms": round(1e3 * max(lag), 1),
            "time_weighted_p99_ms": round(1e3 * p99, 1),
            "share_over_100ms": round(p_over(0.1), 4),
        }


class GcTimer:
    """Collector pauses, by generation, from `gc.callbacks`."""

    def __init__(self) -> None:
        self.seconds = array("d")
        self.generations = array("b")
        self._t0 = 0.0

    def _callback(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._t0 = time.perf_counter()
        else:
            self.seconds.append(time.perf_counter() - self._t0)
            self.generations.append(info.get("generation", -1))

    def start(self) -> None:
        gc.callbacks.append(self._callback)

    def stop(self) -> None:
        if self._callback in gc.callbacks:
            gc.callbacks.remove(self._callback)

    def summary(self) -> dict:
        out = {"pauses": len(self.seconds), "total_s": round(sum(self.seconds), 3)}
        for g in (0, 1, 2):
            xs = [s for s, gen in zip(self.seconds, self.generations) if gen == g]
            if xs:
                out[f"gen{g}"] = {"count": len(xs), "total_s": round(sum(xs), 3), "max_ms": round(1e3 * max(xs), 1)}
        return out


class ProcessSampler(threading.Thread):
    """This process's CPU share and resident memory, every `interval` seconds."""

    def __init__(self, interval: float = 1.0) -> None:
        super().__init__(name="process-sampler", daemon=True)
        self.interval = interval
        self.proc = psutil.Process(os.getpid())
        self.t = array("d")
        self.cpu_percent = array("d")
        self.rss = array("d")
        self._halt = threading.Event()

    def run(self) -> None:
        self.proc.cpu_percent()
        while not self._halt.wait(self.interval):
            self.t.append(time.time())
            self.cpu_percent.append(self.proc.cpu_percent())
            self.rss.append(self.proc.memory_info().rss)

    def stop(self) -> None:
        self._halt.set()
        self.join()

    def summary(self) -> dict:
        cpu = list(self.cpu_percent)
        return {
            "cpu_percent_mean": round(sum(cpu) / len(cpu), 1) if cpu else None,
            "cpu_percent_max": round(max(cpu), 1) if cpu else None,
            "rss_peak_bytes": int(max(self.rss)) if self.rss else None,
        }


def percentiles(values, ps=(50, 90, 99), digits: int = 4) -> dict | None:
    xs = sorted(values)
    if not xs:
        return None
    out = {"count": len(xs), "mean": round(sum(xs) / len(xs), digits)}
    for p in ps:
        out[f"p{p}"] = round(xs[min(int(p / 100 * len(xs)), len(xs) - 1)], digits)
    out["max"] = round(xs[-1], digits)
    return out

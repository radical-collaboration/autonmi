"""The tool service process: Flowgentic's tool service, run for a campaign.

Agent processes send MCP calls on one request queue; the service answers process `i` on reply
queue `i` (Flowgentic's `flowgentic.tools.service`). Under Dragon these are Dragon queues and the
service is a Dragon process; in local runs they are `queue.Queue`s and the service is a thread. A
campaign can run several services, each on its own request queue, for a share of the processes.

The protocol, beyond Flowgentic's requests and replies:

- `pack(None)` on the request queue stops the service; it then puts `pack(None)` on every reply queue.
- The service reports on the control queue with tuples `(kind, payload)`, in this order:
  `("service-ready", {"index": k, "pool": <the MCP pool's stats>})` once it has a client up on
  every MCP server; then `("service-done", <stats>)` once it has stopped (see `service_main`).
  A service that fails sends `("service-failed", <its traceback's last 4,000 characters>)` in
  place of the message still due.
"""

from __future__ import annotations

import asyncio
import pickle
import resource
import time
import traceback
from array import array
from collections.abc import Iterable
from typing import Any

from flowgentic.tools.mcp import SupervisedMcpPool
from flowgentic.tools.service import serve

__all__ = ["pack", "service_main"]


def _percentiles(values: Iterable[float], ps: tuple[int, ...] = (50, 90, 99), digits: int = 4) -> dict | None:
    xs = sorted(values)
    if not xs:
        return None
    out = {"count": len(xs), "mean": round(sum(xs) / len(xs), digits)}
    for p in ps:
        out[f"p{p}"] = round(xs[min(int(p / 100 * len(xs)), len(xs) - 1)], digits)
    out["max"] = round(xs[-1], digits)
    return out


def pack(obj: Any) -> bytes:
    """Pickle `obj` as the service's queues carry it: `pack(None)` stops a service."""
    return pickle.dumps(obj, protocol=5)


def service_main(cfg: dict, req_q: Any, reply_qs: list, ctrl_q: Any) -> None:
    """Run the tool service until `pack(None)` arrives on `req_q`, reporting on `ctrl_q`.

    The stats of `service-done` are Flowgentic's `serve` counters, the MCP pool's stats under
    `pool`, and: `queue_s` and `call_s`, each call's seconds from its arrival to its call and from
    its call to its answer, as `{count, mean, p50, p90, p99, max}` (None without calls); `index`;
    and `cpu_s`, the CPU seconds of the service's process since it was ready (in a local run, the
    whole process's).

    Args:
        cfg: `mcp_urls`, the MCP servers' URLs; optional: `index` (0), the service's number;
            `clients` (8, and at least as many as servers) and `per_client` (16), the MCP pool's
            clients and the calls in flight on each; `call_timeout` (120 s) and `connect_timeout`
            (60 s); `times_path`, a `.npy` file
            for every call's times, one row each of received, called and answered (Unix seconds)
            and 1.0 or 0.0 for success.
        req_q: The request queue, shared by the agent processes this service serves.
        reply_qs: The reply queues, one per agent process, by the process's index.
        ctrl_q: The control queue (see the module's docstring).

    Raises:
        BaseException: What stopped the service, re-raised once reported as `service-failed`.
    """
    try:
        asyncio.run(_serve(cfg, req_q, reply_qs, ctrl_q))
    except BaseException:
        ctrl_q.put(("service-failed", traceback.format_exc()[-4000:]))
        raise


async def _serve(cfg: dict, req_q: Any, reply_qs: list, ctrl_q: Any) -> None:
    times = array("d")  # per call: received, called, answered, ok (1 or 0)
    marks: dict = {}

    def cpu() -> float:
        r = resource.getrusage(resource.RUSAGE_SELF)  # the service's process (all of it, in a local run)
        return r.ru_utime + r.ru_stime

    def ready(state: dict) -> None:
        marks["t"], marks["cpu"] = time.time(), cpu()
        ctrl_q.put(("service-ready", {"index": cfg.get("index", 0), "pool": state["pool"]}))

    def listener(uid: str, tool: str, t_recv: float, t_call: float, t_done: float, ok: bool) -> None:
        times.extend((t_recv, t_call, t_done, 1.0 if ok else 0.0))

    pool = SupervisedMcpPool(cfg["mcp_urls"], clients=cfg.get("clients", 8), per_client=cfg.get("per_client", 16))
    m = await serve(
        req_q,
        reply_qs,
        pool,
        call_timeout=cfg.get("call_timeout", 120.0),
        connect_timeout=cfg.get("connect_timeout", 60.0),
        on_ready=ready,
        listener=listener,
    )
    if cfg.get("times_path"):
        import numpy as np

        np.save(cfg["times_path"], np.frombuffer(times, dtype=np.float64).reshape(-1, 4))
    rows = [times[i : i + 4] for i in range(0, len(times), 4)]
    m["queue_s"] = _percentiles([c - r for r, c, _, _ in rows])
    m["call_s"] = _percentiles([d - c for _, c, d, _ in rows])
    m["index"] = cfg.get("index", 0)
    m["cpu_s"] = round(cpu() - marks.get("cpu", 0.0), 1)
    ctrl_q.put(("service-done", m))

"""The tool service process: Flowgentic's tool service, run for a campaign.

Agent processes send MCP calls on one request queue; the service answers each process on its own
reply queue (Flowgentic's `flowgentic.tools.service`). Under Dragon these are Dragon queues and the
service is a Dragon process; in local runs they are `queue.Queue`s and the service is a thread.
`None` (`pack(None)`) on the request queue stops the service.

A campaign can run several services, each on its own request queue, for a share of the agent
processes: one service's MCP clients get through about 1,300 lookups per second. Each service writes
every call's times to `times_path`, and the campaign merges them.
"""

from __future__ import annotations

import asyncio
import pickle
import resource
import time
import traceback
from array import array

from flowgentic.tools.mcp import SupervisedMcpPool
from flowgentic.tools.service import serve

from rascal.telemetry import percentiles


def pack(obj) -> bytes:
    return pickle.dumps(obj, protocol=5)


def service_main(cfg: dict, req_q, reply_qs: list, ctrl_q) -> None:
    """Run the tool service until `None` arrives on `req_q`; report on `ctrl_q`."""
    try:
        asyncio.run(_serve(cfg, req_q, reply_qs, ctrl_q))
    except BaseException:
        ctrl_q.put(("service-failed", traceback.format_exc()[-4000:]))
        raise


async def _serve(cfg: dict, req_q, reply_qs: list, ctrl_q) -> None:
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

    urls = cfg.get("mcp_urls") or [cfg["mcp_url"]]
    pool = SupervisedMcpPool(urls, clients=cfg.get("clients", 8), per_client=cfg.get("per_client", 16))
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
    m["queue_s"] = percentiles([c - r for r, c, _, _ in rows])
    m["call_s"] = percentiles([d - c for _, c, d, _ in rows])
    m["index"] = cfg.get("index", 0)
    m["cpu_s"] = round(cpu() - marks.get("cpu", 0.0), 1)
    ctrl_q.put(("service-done", m))

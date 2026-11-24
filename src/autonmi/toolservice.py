"""The tool service process: Flowgentic's tool service, run for a campaign; and the helpers for an
application's MCP server processes (ports, start-up, CPU time, stop).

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
import os
import pickle
import resource
import socket
import subprocess
import time
import traceback
from array import array


def percentiles(values, ps=(50, 90, 99), digits: int = 4) -> dict | None:
    xs = sorted(values)
    if not xs:
        return None
    out = {"count": len(xs), "mean": round(sum(xs) / len(xs), digits)}
    for p in ps:
        out[f"p{p}"] = round(xs[min(int(p / 100 * len(xs)), len(xs) - 1)], digits)
    out["max"] = round(xs[-1], digits)
    return out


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
    # here, not at the top: an MCP server's process imports this module for its port helpers alone
    from flowgentic.tools.mcp import SupervisedMcpPool
    from flowgentic.tools.service import serve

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


# --- an application's MCP server processes -----------------------------------------------------


def free_ports(n: int) -> list[int]:
    """`n` distinct free ports on 127.0.0.1 (all held open while chosen, so none repeats)."""
    socks = []
    try:
        for _ in range(n):
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            socks.append(s)
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


def wait_port(port: int, timeout: float) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"nothing listens on 127.0.0.1:{port} after {timeout} s")


def cpu_s(pid: int) -> float | None:
    """A process's user and system CPU seconds, from /proc (None where there is none)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rpartition(")")[2].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def stop_servers(procs: list[subprocess.Popen], timeout: float = 10.0) -> None:
    for proc in procs:
        proc.terminate()
    end = time.monotonic() + timeout
    for proc in procs:
        try:
            proc.wait(max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()

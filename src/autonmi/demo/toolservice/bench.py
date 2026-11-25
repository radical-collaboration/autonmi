"""How many reference lookups per second the tool service gets through, by MCP server count and
tool-service process count (MTU-120).

    python -m autonmi.demo.toolservice.bench --servers 1 2 4 8 --services 1 2 4 --calls 20000

For each setting: start the servers (`mcp_server.start_servers`) and `services` processes, each a
`ToolService` whose supervised pool spreads `clients` clients over every server, as the
campaign does; hand them `calls` lookups at once, split evenly (a 100K-agent run's start, at its
worst: every agent's first tool call is a lookup), and time them. Prints one JSON line per setting:
lookups per second, when the last one finished, each call's latency from the burst to its answer,
the calls per server, and the CPU seconds of the tool services and of the servers (from `/proc`,
on Linux).

The tool services run without the queues to the agent processes. With `--spin N`, N processes
spin a CPU each throughout, as a campaign's simulation workers do (the 100K run had 80 in 104 CPUs).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import resource
import tempfile
import time
from array import array

from flowgentic.tools.mcp import SupervisedMcpPool
from flowgentic.tools.service import ToolService

from autonmi.demo.config import Benchmark
from autonmi.demo.telemetry import percentiles
from autonmi.demo.toolservice.mcp_server import cpu_s, start_servers, stop_servers
from autonmi.demo.workflow import physics


def _spin(stop) -> None:
    while not stop.is_set():
        for _ in range(100_000):
            pass


def own_cpu_s() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


async def burst(
    urls: list[str],
    calls: int,
    clients: int,
    per_client: int,
    timeout: float,
    agents: int,
    first: int = 0,
    barrier=None,
) -> dict:
    """`calls` lookups handed to one tool service at once; returns what it measured. With a
    `barrier`, waits there after warming up, so that several services start together."""
    done = asyncio.Event()
    latency = array("d")
    t0 = 0.0
    got = [0, 0]  # answered, failed

    def out(src: int, items: list) -> None:
        now = time.time()
        for _uid, ok, _payload, _stamps in items:
            got[0 if ok else 1] += 1
            latency.append(now - t0)
        if got[0] + got[1] >= calls:
            done.set()

    pool = SupervisedMcpPool(urls, clients=clients, per_client=per_client)
    await pool.start(wait=len(urls), timeout=60.0)
    svc = ToolService(pool, out, call_timeout=timeout)
    # warm every client up, so the burst does not time connection set-up
    await asyncio.gather(
        *(pool.call("lookup_reference", {"material": physics.cid_of(i % agents)}) for i in range(clients * 2))
    )
    if barrier is not None:
        await asyncio.to_thread(barrier.wait)
    cpu0, t0 = own_cpu_s(), time.time()
    reqs = [
        (f"b.{i}", "lookup_reference", {"material": physics.cid_of(i % agents)}, 0, t0)
        for i in range(first, first + calls)
    ]
    svc.on_requests(reqs, t0)
    await asyncio.wait_for(done.wait(), timeout + 60.0)
    wall = time.time() - t0
    cpu = own_cpu_s() - cpu0
    stats = pool.stats()
    await pool.close(timeout=5.0)
    m = svc.stats()
    return {
        "ok": got[0],
        "failed": got[1],
        "wall_s": wall,
        "latency": latency,
        "failures": m["failures"][:3],
        "served_per_server": stats["served_per_server"],
        "cpu_s": cpu,
    }


def _service(args: tuple, barrier, results) -> None:
    results.put(asyncio.run(burst(*args, barrier=barrier)))


def run_services(urls: list[str], services: int, calls: int, clients: int, per_client: int, timeout: float,
                 agents: int) -> dict:  # fmt: skip
    """`services` tool-service processes, each with a pool over every server (rotated, so that
    their first clients differ), sharing `calls` lookups; merged."""
    ctx = mp.get_context("spawn")
    barrier, results = ctx.Barrier(services), ctx.Queue()
    share, extra = divmod(calls, services)
    procs, first = [], 0
    for k in range(services):
        n = share + (k < extra)
        rotated = urls[k % len(urls) :] + urls[: k % len(urls)]
        args = (rotated, n, clients, per_client, timeout, agents, first)
        procs.append(ctx.Process(target=_service, args=(args, barrier, results), daemon=True))
        first += n
    for pr in procs:
        pr.start()
    out = [results.get(timeout=timeout + 600) for _ in procs]
    for pr in procs:
        pr.join(10)
    wall = max(r["wall_s"] for r in out)
    latency = array("d")
    for r in out:
        latency.extend(r["latency"])
    cpu = [r["cpu_s"] for r in out]
    ok = sum(r["ok"] for r in out)
    return {
        "ok": ok,
        "failed": sum(r["failed"] for r in out),
        "wall_s": round(wall, 2),
        "lookups_per_s": round(ok / wall, 1),
        "latency_s": percentiles(latency),
        "failures": [f for r in out for f in r["failures"]][:3],
        "served_per_service": [sum(r["served_per_server"].values()) for r in out],
        "toolservice_cpu_s": [round(c, 1) for c in cpu],
        "toolservice_cores": round(sum(cpu) / wall, 2),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--servers", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--services", type=int, nargs="+", default=[1], help="tool-service processes")
    p.add_argument(
        "--clients", type=int, nargs="+", default=[8], help="MCP clients per service (at least one per server)"
    )
    p.add_argument("--per-client", type=int, nargs="+", default=[16])
    p.add_argument("--calls", type=int, default=20000)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--timeout", type=float, default=120.0, help="the tool service's call timeout, seconds")
    p.add_argument("--agents", type=int, default=100000, help="materials to look up (mat-000000 on)")
    p.add_argument("--mcp-latency-ms", type=float, nargs=2, default=Benchmark().mcp_latency_ms)
    p.add_argument("--out", default=None, help="also append each JSON line to this file")
    p.add_argument("--spin", type=int, default=0, help="processes that spin a CPU each throughout, as busy workers")
    a = p.parse_args(argv)
    ctx = mp.get_context("spawn")
    stop_spin = ctx.Event()
    spinners = [ctx.Process(target=_spin, args=(stop_spin,), daemon=True) for _ in range(a.spin)]
    for sp in spinners:
        sp.start()
    try:
        _grid(a)
    finally:
        stop_spin.set()
        for sp in spinners:
            sp.join(5)


def _grid(a) -> None:
    bench = Benchmark(agents=a.agents, mcp_latency_ms=tuple(a.mcp_latency_ms))
    log_dir = tempfile.mkdtemp(prefix="mcp-bench-")
    for n in a.servers:
        procs, urls = start_servers(n, bench, log_dir)
        try:
            for services in a.services:
                for clients in sorted({max(c, n) for c in a.clients}):
                    for per in a.per_client:
                        for rep in range(a.repeat):
                            cpu0 = [cpu_s(pr.pid) for pr in procs]
                            r = run_services(urls, services, a.calls, clients, per, a.timeout, a.agents)
                            cpu1 = [cpu_s(pr.pid) for pr in procs]
                            server_cpu = [round(y - x, 1) for x, y in zip(cpu0, cpu1) if None not in (x, y)]
                            line = {
                                "servers": n, "services": services, "clients_per_service": clients,
                                "per_client": per, "calls": a.calls, "repeat": rep, **r,
                                "server_cpu_s": server_cpu,
                                "server_cores": round(sum(server_cpu) / r["wall_s"], 2) if server_cpu else None,
                                "spinning": a.spin, "node": os.uname().nodename,
                                "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
                            }  # fmt: skip
                            print(json.dumps(line), flush=True)
                            if a.out:
                                with open(a.out, "a") as f:
                                    f.write(json.dumps(line) + "\n")
        finally:
            stop_servers(procs)


if __name__ == "__main__":
    main()

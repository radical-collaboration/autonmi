"""The synthetic reference-data MCP server: one tool, `lookup_reference`, over Streamable HTTP.

    python -m rascal.toolservice.mcp_server --port 21234 --bench '<Benchmark as JSON>'

`start_servers(n, bench, log_dir)` starts `n` such processes on ports of their own, for the tool
services' pools to spread their clients over (MTU-120). On one core of an AMD EPYC 9745 (Zen 5c),
a server process serves about 3,000 lookups per second (0.25 ms of CPU each), and the tool service's
MCP clients spend about three times as much per lookup; a 100K-agent run asks for 100,000 at its start.

Stateless HTTP with JSON responses, so any client in a pool can send any call. Served by uvicorn
with a 600 s keep-alive: at uvicorn's 5 s default the server can close an idle connection just as
a client reuses it (MTU-80). Each call waits a latency drawn from the material, 5-50 ms by default,
as a database or web API would, and returns the reference data of `rascal.workflow.physics.lookup`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from rascal.config import Benchmark
from rascal.workflow import physics


def make_server(bench: Benchmark) -> MCPServer:
    server = MCPServer("rascal-reference-data", log_level="WARNING")

    @server.tool()
    async def lookup_reference(material: str) -> dict:
        """Reference data for a material: a related compound's synthesis conditions and figure of merit."""
        t_start = time.time()
        try:
            index = physics.index_of(material.strip())
        except (ValueError, IndexError):
            raise ValueError(f"unknown material {material!r}; names look like mat-000123") from None
        if not 0 <= index < bench.agents:
            raise ValueError(f"unknown material {material!r}")
        c = physics.candidate(index, bench)
        await asyncio.sleep(physics.mcp_latency_ms(c.cid, 0, bench) / 1000)
        return {**physics.lookup(c, bench), "served_s": round(time.time() - t_start, 4)}

    return server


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


def start_servers(
    n: int, bench: Benchmark, log_dir: str | Path, timeout: float = 60.0
) -> tuple[list[subprocess.Popen], list[str]]:
    """Starts `n` server processes on 127.0.0.1, each logging to `log_dir/mcp-server-<i>.log`, and
    waits until all listen. Returns the processes and their URLs. Stops them all if one fails."""
    log_dir = Path(log_dir)
    procs: list[subprocess.Popen] = []
    ports = free_ports(n)
    try:
        for i, port in enumerate(ports):
            with open(log_dir / f"mcp-server-{i}.log", "w") as log:
                procs.append(
                    subprocess.Popen(
                        [sys.executable, "-m", "rascal.toolservice.mcp_server", "--port", str(port),
                         "--bench", json.dumps(bench.asdict())],
                        stdout=log, stderr=subprocess.STDOUT,
                    )
                )  # fmt: skip
        for proc, port in zip(procs, ports):
            wait_port(port, timeout)
            if proc.poll() is not None:
                raise RuntimeError(f"the MCP server on port {port} exited with {proc.returncode}")
    except BaseException:
        stop_servers(procs)
        raise
    return procs, [f"http://127.0.0.1:{port}/mcp" for port in ports]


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


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--bench", default="{}", help="the run's Benchmark, as JSON")
    p.add_argument("--keep-alive", type=float, default=600.0, help="uvicorn's keep-alive timeout, seconds")
    a = p.parse_args(argv)
    import uvicorn

    server = make_server(Benchmark.from_dict(json.loads(a.bench)))
    app = server.streamable_http_app(stateless_http=True, json_response=True, host=a.host)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", timeout_keep_alive=a.keep_alive, backlog=4096)


if __name__ == "__main__":
    main()

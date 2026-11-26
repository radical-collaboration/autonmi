"""Helpers for an application's MCP server processes: free ports, waiting for a server, stopping them.

An application that has MCP servers starts them in `AgentDefinition.services(run_dir, servers)`,
on ports from `free_ports`, waits for each with `wait_port`, and returns the processes, which the
campaign stops with `stop_servers` (`autonmi.conformance.toy.ToolToy.services` uses all three).
"""

from __future__ import annotations

import socket
import subprocess
import time

__all__ = ["free_ports", "stop_servers", "wait_port"]


def free_ports(n: int) -> list[int]:
    """Return `n` distinct free ports on 127.0.0.1, all held open while chosen, so none repeats."""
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
    """Return once something listens on 127.0.0.1:`port`; raise `TimeoutError` after `timeout` seconds."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"nothing listens on 127.0.0.1:{port} after {timeout} s")


def stop_servers(procs: list[subprocess.Popen], timeout: float = 10.0) -> None:
    """Terminate `procs`, and kill those still running `timeout` seconds later."""
    for proc in procs:
        proc.terminate()
    end = time.monotonic() + timeout
    for proc in procs:
        try:
            proc.wait(max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()

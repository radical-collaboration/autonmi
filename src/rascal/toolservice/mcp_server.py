"""The synthetic reference-data MCP server: one tool, `lookup_reference`, over Streamable HTTP.

    python -m rascal.toolservice.mcp_server --port 21234 --bench '<Benchmark as JSON>'

Stateless HTTP with JSON responses, so any client in a pool can send any call. Served by uvicorn
with a 600 s keep-alive: at uvicorn's 5 s default the server can close an idle connection just as
a client reuses it (MTU-80). Each call waits a latency drawn from the material, 5-50 ms by default,
as a database or web API would, and returns the reference data of `rascal.workflow.physics.lookup`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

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

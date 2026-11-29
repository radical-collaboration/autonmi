"""PROTOTYPE (throwaway branch, never merge): a population whose agents call each other.

A population with `PopulationConfig.a2a` set runs its Flowgentic host as a server, not a batch:

1. Its host (`AgentHost`) is handed to a2a-hpc's `FlowgenticAgents`, inside an a2a-hpc `Endpoint`
   in the population's own process (coupled mode). The endpoint starts the host.
2. The population publishes its endpoint's URL in the campaign's store, and waits until every
   population has (the rendezvous). From those URLs it builds the endpoint table, in population order.
3. It opens one `AgentClient` (with its push receiver) and hands the application a call function
   (`pop.state["a2a_call"]`, a2a-hpc's `call_agent_tool`), which its tools use.
4. It submits its own agents (`host.submit`) and waits for them all.
5. It marks itself done in the store and, with `linger`, keeps serving until every population is
   done, so that agents of populations still running can call its agents.
6. It closes the client and stops the endpoint, which drains and stops the host.

Placement: `"table"` maps an id to the population AUTONMI's in-order split gave it (the campaign puts
the map in the store); `"hash"` is a2a-hpc's own (`blake2b(id) mod P`), and then the campaign splits
the agents by that hash instead of in order.

Everything here is to answer one question: can a2a-hpc run inside AUTONMI's population processes
under Dragon? See prototypes/a2a_populations/README.md.
"""

from __future__ import annotations

import asyncio
import os
import socket
import time
from typing import Any

READY = "a2a/ready/p{:03d}"
DONE = "a2a/done/p{:03d}"
OWNERS = "a2a/owners"


def prepare(parts: list[list], a2a: dict, run_dir: Any, store: Any) -> tuple[list[list], dict]:
    """In the campaign's process, before the populations start: return the parts and the a2a settings.

    `"hash"` placement splits the agents again, by a2a-hpc's slot of each id; `"table"` keeps
    AUTONMI's in-order parts and puts the id -> population map in the store. With TLS or the token,
    mint the job's material once, under `run_dir/a2a/sec`, on the file system the nodes share.
    """
    from a2a_hpc.placement import slot

    a2a = {"tls": True, "jwt": True, "placement": "table", "linger": True, **a2a, "populations": len(parts)}
    if a2a["placement"] == "hash":
        agents = [s for part in parts for s in part]
        parts = [[s for s in agents if slot(s.id, len(parts)) == i] for i in range(len(parts))]
    elif a2a["placement"] == "table":
        store.put(OWNERS, {s.id: i for i, part in enumerate(parts) for s in part})
    else:
        raise ValueError(f"unknown a2a placement {a2a['placement']!r}")
    if a2a["tls"] or a2a["jwt"]:
        from pathlib import Path

        from a2a_hpc.security import mint

        t = time.perf_counter()
        a2a["material_dir"] = str(mint(Path(run_dir) / "a2a" / "sec").dir)
        a2a["mint_s"] = round(time.perf_counter() - t, 4)
    return parts, a2a


def _settings(a2a: dict, index: int):
    from a2a_hpc.config import ClientConfig, EndpointConfig, SecurityConfig, Settings

    host = socket.gethostname()
    security = SecurityConfig(tls=a2a["tls"], jwt=a2a["jwt"], material_dir=a2a.get("material_dir"))
    # collector "default": Flowgentic's host already tunes and freezes the collector in this process
    endpoint = EndpointConfig(
        name=f"p{index:03d}", host="0.0.0.0", public_host=host, port=0, collector="default", **a2a.get("endpoint", {})
    )
    client = ClientConfig(receiver_public_host=host, **a2a.get("client", {}))
    return Settings(security=security, endpoint=endpoint, client=client)


async def _await_all(store: Any, key: str, n: int, timeout_s: float, poll_s: float = 0.05) -> list:
    """Wait until the store holds `key.format(i)` for every i < n; return the values in order."""
    got: dict[int, Any] = {}
    end = time.monotonic() + timeout_s
    while True:
        for i in range(n):
            if i not in got:
                value = store.get(key.format(i), None)
                if value is not None:
                    got[i] = value
        if len(got) == n:
            return [got[i] for i in range(n)]
        if time.monotonic() > end:
            raise TimeoutError(
                f"{key}: {len(got)} of {n} after {timeout_s} s; missing {sorted(set(range(n)) - set(got))[:10]}"
            )
        await asyncio.sleep(poll_s)


def _table_placement(table, owners: dict[str, int]):
    """An a2a-hpc placement that maps an id through AUTONMI's own split instead of its hash."""
    from a2a_hpc.placement import HashPlacement

    class TablePlacement(HashPlacement):
        def index_of(self, agent_id: str) -> int:
            return owners[agent_id]

    return TablePlacement(table)


def _served_agents(host: Any, own: set[str], max_waiting: int | None):
    """a2a-hpc's `FlowgenticAgents`, keeping the host's report: AUTONMI's stats read it."""
    from a2a_hpc.adapters.flowgentic import FlowgenticAgents

    class Agents(FlowgenticAgents):
        report = None

        async def stop(self) -> dict | None:
            if not self._started:
                return None
            self._started = False
            self.report = await self.host.stop(drain=True)
            return {"outcomes": dict(self.report.outcomes), "errors": dict(self.report.errors), "expired": self.expired}

    return Agents(host, accepts=own.__contains__, max_waiting=max_waiting)


async def serve_and_run(
    host: Any, specs: list, index: int, a2a: dict, pop: Any, store: Any, serve_host: Any = None
) -> tuple[Any, dict]:
    """Run the population's agents on `host` as a server behind an a2a-hpc endpoint (the module's docstring).

    With `serve_host`, the endpoint serves calls on that host instead, and the population's own agents
    run on `host` as a batch (`host.run`), so that served runs never wait for a slot behind them.

    Returns the report of the host the own agents ran on, and the a2a section of the population's stats.
    """
    from a2a_hpc.adapters.flowgentic import call_agent_tool
    from a2a_hpc.client import AgentClient
    from a2a_hpc.endpoint.app import Endpoint
    from a2a_hpc.placement import Entry, Table
    from a2a_hpc.security import ClientSecurity

    from flowgentic.host import Agent

    t = {"start": time.time()}
    cpu0 = time.process_time()
    n = a2a["populations"]
    own = {s.id for s in specs}
    settings = _settings(a2a, index)
    agents = _served_agents(serve_host or host, own, a2a.get("max_waiting"))
    ep = Endpoint(settings, agents=agents)
    await ep.start()  # starts the serving host (FlowgenticAgents.start) on this event loop
    t["endpoint_up"] = time.time()
    me = {"name": ep.cfg.name, "http": ep.http_url, "host": socket.gethostname(), "pid": os.getpid()}
    store.put(READY.format(index), me)
    client = None
    own_report = None
    stats: dict = {
        "endpoint": me,
        "placement": a2a["placement"],
        "tls": a2a["tls"],
        "jwt": a2a["jwt"],
        "two_hosts": serve_host is not None,
        "loop": type(asyncio.get_running_loop()).__module__,
        "mint_s": a2a.get("mint_s"),
    }
    try:
        entries = await _await_all(store, READY, n, a2a.get("ready_timeout_s", 300))
        t["all_ready"] = time.time()
        table = Table(Entry(name=e["name"], http=e["http"]) for e in entries)
        security = ClientSecurity.from_settings(
            settings.security.tls, settings.security.jwt, settings.security.material_dir, subject=ep.cfg.name
        )
        client = AgentClient(table, settings.client, security)
        if a2a["placement"] == "table":
            client.placement = _table_placement(table, store.get(OWNERS))
        await client.start()
        stats["receiver"] = client.completions.url if client.completions is not None else None
        pop.state["a2a_call"] = call_agent_tool(client, deadline_s=a2a.get("deadline_s"))
        cpu_ready = time.process_time()
        profile = None
        if a2a.get("profile_dir"):  # cProfile over the agents' phase, one file per population
            import cProfile

            profile = cProfile.Profile()
            profile.enable()
        if serve_host is None:
            await asyncio.gather(*(host.submit(Agent(s.id, s.input)) for s in specs))
        else:
            own_report = await host.run(Agent(s.id, s.input) for s in specs)
        t["own_done"] = time.time()
        cpu_own = time.process_time()
        if profile is not None:
            profile.disable()
            profile.dump_stats(os.path.join(a2a["profile_dir"], f"p{index:03d}.pstats"))
        store.put(DONE.format(index), time.time())
        if a2a.get("linger", True):
            try:
                await _await_all(store, DONE, n, a2a.get("linger_timeout_s", 600))
            except TimeoutError as exc:
                stats["linger_timed_out"] = str(exc)
        t["all_done"] = time.time()
    finally:
        if client is not None:
            stats["client"] = {
                "sent": client.sent,
                "resubmitted": client.resubmitted,
                "busy_retries": client.busy_retries,
                "busy_ended": client.busy_ended,
                "push_rescued": client.push_rescued,
                "push_received": client.completions.received if client.completions is not None else None,
                "push_rejected": client.completions.rejected if client.completions is not None else None,
                "timings": client.timings.summary() if client.timings is not None else None,
            }
            await client.close()
        summary = await ep.stop()  # stops the servers, then drains and stops the host
        t["stopped"] = time.time()
    cpu_end = time.process_time()
    stats["endpoint_summary"] = summary
    stats["times"] = {k: round(v - t["start"], 3) for k, v in t.items()}
    stats["cpu_s"] = {
        "to_ready": round(cpu_ready - cpu0, 3),
        "own_agents": round(cpu_own - cpu_ready, 3),
        "linger_and_stop": round(cpu_end - cpu_own, 3),
        "total": round(cpu_end - cpu0, 3),
    }
    return (own_report if own_report is not None else agents.report), stats

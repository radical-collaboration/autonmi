"""A campaign: an application's agents, in populations, as nodes of the mini-app's AsyncFlow graph.

    campaign = Campaign(flow, definition, CampaignConfig(run_dir=...), app=app)
    await campaign.start_services()     # the application's MCP servers and the tool service
    results = await campaign.run()      # one AsyncFlow block per population on the mini-app's engine
    ok = campaign.check()               # the application's checks, into the run's record
    await campaign.stop_services()

The mini-app's script owns the engine, its telemetry and its `MiniApp` (`app`), as workflow-mini-apps
requires; the campaign only adds nodes to that engine. Each population has its own engine for its
agents' tasks (`autonmi.population`), a part of the run: the campaign hands it a `PartRef` from the
run's `MiniApp`, and the population's own `MiniApp` reports into the run. The campaign also gives the
run's `MiniApp` its parameters, its components (Flowgentic's OpenTelemetry export, the application's
rows) with their verifiers, and its checks (`autonmi.assemble`), so the run's `app.verify()` assembles
and checks the whole run.

Here the services run in the mini-app's process (the tool service in a thread, the MCP servers as
processes on 127.0.0.1), as `rascal`'s local runtime runs them. They become AsyncFlow services of
the mini-app's graph once a backend implements service readiness (RHAPSODY's Concurrent backend
does not).
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from autonmi.agent import AgentDefinition, Check
from autonmi.population import PopulationConfig, PopulationResult, run_population


@dataclass
class CampaignConfig:
    run_dir: str
    populations: int = 1
    population: PopulationConfig = field(default_factory=PopulationConfig)
    mcp_clients: int = 8
    mcp_per_client: int = 16
    service_timeout_s: float = 120.0


class Campaign:
    def __init__(self, flow, definition: AgentDefinition, config: CampaignConfig, *, app=None) -> None:
        self.flow = flow
        self.app = app  # the run's wfMiniAPI MiniApp; None: populations verify alone
        self.definition = definition
        self.config = config
        self.run_dir = Path(config.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.results: list[PopulationResult] = []
        self.checks: list[Check] = []
        self._mcp_procs: list = []
        self._service = None  # (request queue, reply queues, control queue, thread)
        self._store_spec = f"memory:{uuid.uuid4().hex}"
        from rascal.store import open_store  # the framework's store, for now rascal's

        self.store = open_store(self._store_spec)
        (self.run_dir / "campaign.json").write_text(
            json.dumps(
                {
                    "application": definition.name,
                    "knobs": _plain(definition.knobs),
                    "config": asdict(config),
                    "session": getattr(flow, "uid", None),
                },
                indent=1,
                default=str,
            )
            + "\n"
        )
        if app is not None:
            app.parameters(
                {"application": definition.name, "knobs": _plain(definition.knobs), "config": asdict(config)}
            )

    # --- services --------------------------------------------------------------------------------

    async def start_services(self) -> None:
        """Start the application's MCP servers and, if there are any, the tool service."""
        procs, urls = await asyncio.to_thread(self.definition.services, self.run_dir / "services")
        self._mcp_procs = procs
        if not urls:
            return
        from rascal.toolservice.service import service_main

        n = self.config.populations
        req_q, ctrl_q = queue.Queue(8192), queue.Queue(256)
        reply_qs = [queue.Queue(4096) for _ in range(n)]
        svc_cfg = {
            "index": 0,
            "mcp_urls": urls,
            "clients": max(self.config.mcp_clients, len(urls)),
            "per_client": self.config.mcp_per_client,
            "times_path": str(self.run_dir / "services" / "toolservice-0-times.npy"),
        }
        t = threading.Thread(target=service_main, args=(svc_cfg, req_q, reply_qs, ctrl_q), daemon=True)
        t.start()
        self._service = (req_q, reply_qs, ctrl_q, t)
        await self._expect("service-ready")

    async def stop_services(self) -> None:
        if self._service is not None:
            from rascal.toolservice.service import pack

            req_q, _, _, t = self._service
            req_q.put(pack(None))
            try:
                done = await self._expect("service-done")
                (self.run_dir / "services" / "toolservice-0.json").write_text(
                    json.dumps(done[1], indent=1, default=str) + "\n"
                )
            finally:
                await asyncio.to_thread(t.join, 30)
                self._service = None
        if self._mcp_procs:
            from rascal.toolservice.mcp_server import stop_servers

            await asyncio.to_thread(stop_servers, self._mcp_procs)
            self._mcp_procs = []

    async def _expect(self, kind: str) -> tuple:
        ctrl_q = self._service[2]
        end = time.monotonic() + self.config.service_timeout_s
        while True:
            try:
                msg = await asyncio.to_thread(ctrl_q.get, True, 1.0)
            except queue.Empty:
                if time.monotonic() > end:
                    raise TimeoutError(f"the tool service did not report {kind!r}") from None
                continue
            if msg[0].endswith("-failed"):
                raise RuntimeError(f"tool service: {msg}"[:2000])
            if msg[0] == kind:
                return msg

    def _client(self, index: int):
        if self._service is None:
            return None
        from flowgentic.tools.service import ToolServiceClient

        req_q, reply_qs, _, _ = self._service
        return ToolServiceClient(req_q, reply_qs[index], index)

    # --- the populations -------------------------------------------------------------------------

    async def run(self) -> list[PopulationResult]:
        """One AsyncFlow block per population, on the mini-app's engine; every agent to its end."""
        specs = list(self.definition.agents())
        n = self.config.populations
        share, extra = divmod(len(specs), n)
        parts, first = [], 0
        for i in range(n):
            count = share + (i < extra)
            parts.append(specs[first : first + count])
            first += count
        pcfg = self.config.population
        pcfg.share = 1.0 / n
        refs = [self.app.part(f"p{i:03d}") for i in range(n)] if self.app is not None else [None] * n

        @self.flow.block
        async def population(index: int) -> dict:
            client = self._client(index)
            if client is not None:
                client.start()
            try:
                result = await run_population(
                    self.definition,
                    index,
                    parts[index],
                    self.run_dir,
                    pcfg,
                    self.store,
                    self._store_spec,
                    client,
                    part=refs[index],
                )
            finally:
                if client is not None:
                    client.stop()
            self.results.append(result)
            return {"index": index, "agents": result.agents, "telemetry_complete": _complete(result)}

        await asyncio.gather(*(population(i) for i in range(n)))
        self.results.sort(key=lambda r: r.index)
        from autonmi.telemetry import flush

        flush()  # every agent has ended: the OpenTelemetry export now holds the run's final counts
        return self.results

    def rows(self) -> list[dict]:
        return [row for r in self.results for row in r.rows]

    # --- checks ----------------------------------------------------------------------------------

    def check(self) -> bool:
        """The application's checks, and the campaign's own; written to the run and its telemetry."""
        rows = self.rows()
        checks = list(self.definition.verify(rows, self.store))
        expected = sum(1 for _ in self.definition.agents())
        checks.append(Check("every_agent_has_a_row", len(rows) == expected, {"rows": len(rows), "agents": expected}))
        if self.app is None:  # with a MiniApp, the run's verify() checks every population's part
            checks.append(
                Check(
                    "population_telemetry_complete",
                    all(_complete(r) for r in self.results),
                    {r.index: r.telemetry.get("reasons", []) for r in self.results},
                )
            )
        self.checks = checks
        out = [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in checks]
        (self.run_dir / "app").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "app" / "checks.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        _emit_checks(self.flow, checks)
        if self.app is not None:
            self._register_with_the_run(checks)
        return all(c.ok for c in checks)

    def _register_with_the_run(self, checks: list[Check]) -> None:
        """The run's components and checks, for the run's `app.verify()` (see `autonmi.assemble`)."""
        app = self.app
        app.component("flowgentic", self.run_dir / "otel", verify="autonmi.telemetry:verify_export")
        app.component("application", self.run_dir / "app", verify="autonmi.assemble:verify_rows")
        app.check("simulation_tasks_match_the_application", verify="autonmi.assemble:simulations_match")
        app.check("fleet_calls_match_the_rows", verify="autonmi.assemble:fleet_calls_match")
        for c in checks:  # the application's own, computed in the run
            app.check(c.name, ok=c.ok, detail=c.detail)


def _complete(result: PopulationResult) -> bool:
    t = result.telemetry
    return bool(t.get("checked")) and bool(t.get("telemetry_complete"))


def _plain(obj: Any) -> Any:
    try:
        return asdict(obj)
    except TypeError:
        return obj


_CHECK = None


def _emit_checks(flow, checks: list[Check]) -> None:
    """Each check as an `autonmi.Check` event in the mini-app's telemetry, while it still runs."""
    global _CHECK
    telemetry = getattr(flow, "telemetry", None)
    if telemetry is None:
        return
    from rhapsody.telemetry.events import define_event, make_event

    if _CHECK is None:
        _CHECK = define_event("autonmi.Check", check=str, ok=bool, detail=str)
    for c in checks:
        telemetry.emit(
            make_event(
                _CHECK,
                session_id=telemetry.session_id,
                backend="autonmi",
                check=c.name,
                ok=c.ok,
                detail=json.dumps(c.detail, default=str)[:2000],
            )
        )

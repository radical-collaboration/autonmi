"""A campaign's life: what construction refuses and configures, what the tool services write, and what
`close` stops after a failed start."""

import asyncio
import json
import logging
import subprocess
import sys

import pytest

from autonmi import Campaign, CampaignConfig
from autonmi.conformance.toy import Toy


class _Server:
    """An MCP server's process, as `autonmi.mcp.stop_servers` stops it."""

    def __init__(self) -> None:
        self.stopped = 0

    def terminate(self) -> None:
        self.stopped += 1

    def wait(self, timeout=None) -> int:
        return 0

    def kill(self) -> None:
        pass


class _WithServers(Toy):
    """The toy, with one MCP server that no agent calls and that writes nothing into the run."""

    def __init__(self) -> None:
        super().__init__(4)
        self.server = _Server()

    def services(self, run_dir, servers=1):
        return [self.server], ["http://127.0.0.1:9/mcp"]


def _service(ready: bool):
    """A tool service that reports ready, or fails, as it starts; once ready, it stops on request."""

    def main(cfg, req_q, reply_qs, ctrl_q):
        if not ready:
            ctrl_q.put(("service-failed", "no MCP server"))
            return
        ctrl_q.put(("service-ready", {"index": cfg["index"]}))
        req_q.get()  # pack(None)
        ctrl_q.put(("service-done", {"index": cfg["index"]}))

    return main


@pytest.mark.parametrize(
    ("settings", "refused"),
    [({"runtime": "slurm"}, "unknown runtime"), ({"runtime": "dragon", "store_manager_gib": 3.0}, "2 GiB or less")],
)
def test_a_campaign_refuses_settings_it_cannot_run_before_it_writes_campaign_json(tmp_path, settings, refused):
    with pytest.raises(ValueError, match=refused):
        Campaign(None, Toy(4), CampaignConfig(run_dir=str(tmp_path / "run"), **settings))
    assert not (tmp_path / "run" / "campaign.json").exists()


def test_stopped_tool_services_write_their_stats_into_the_run(tmp_path, monkeypatch):
    """Even when the application's MCP servers write nothing into `services/`; a second stop does nothing."""
    from autonmi import _toolservice

    monkeypatch.setattr(_toolservice, "service_main", _service(ready=True))
    definition = _WithServers()
    campaign = Campaign(None, definition, CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None))

    async def life():
        await campaign.start_services()
        await campaign.stop_services()
        await campaign.stop_services()
        await campaign.close()

    asyncio.run(life())
    assert json.loads((tmp_path / "run" / "services" / "toolservice-0.json").read_text()) == {"index": 0}
    assert definition.server.stopped == 1


def test_a_tool_service_that_fails_as_it_starts_fails_start_services(tmp_path, monkeypatch, caplog):
    """`close` then stops the MCP servers, with a warning for the tool service that never reported done."""
    from autonmi import _toolservice

    monkeypatch.setattr(_toolservice, "service_main", _service(ready=False))
    definition = _WithServers()
    cfg = CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, service_timeout_s=0.5)
    campaign = Campaign(None, definition, cfg)

    async def life():
        with pytest.raises(RuntimeError, match="service-failed"):
            await campaign.start_services()
        with caplog.at_level(logging.WARNING, logger="autonmi.campaign"):
            await campaign.close()

    asyncio.run(life())
    assert definition.server.stopped == 1
    assert "did not stop cleanly" in caplog.text


def test_tool_services_not_ready_in_time_fail_start_services(tmp_path, monkeypatch):
    from autonmi import _toolservice

    def never_ready(cfg, req_q, reply_qs, ctrl_q):
        req_q.get()
        ctrl_q.put(("service-done", {"index": cfg["index"]}))

    monkeypatch.setattr(_toolservice, "service_main", never_ready)
    definition = _WithServers()
    cfg = CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, service_timeout_s=0.5)
    campaign = Campaign(None, definition, cfg)

    async def life():
        with pytest.raises(TimeoutError, match="'service-ready'"):
            await campaign.start_services()
        await campaign.close()

    asyncio.run(life())
    assert definition.server.stopped == 1


_TWO_CAMPAIGNS = """
import asyncio, json, sys
from pathlib import Path
from autonmi import Campaign, CampaignConfig
from autonmi.conformance.toy import Toy

where = Path(sys.argv[1])
first = Campaign(None, Toy(4), CampaignConfig(run_dir=str(where / "first")))
assert (where / "first" / "otel" / "metrics.jsonl").exists(), "the first campaign configured no export"
assert json.loads((where / "first" / "campaign.json").read_text())["application"] == "toy"
second = Campaign(None, Toy(4), CampaignConfig(run_dir=str(where / "second")))
asyncio.run(first.close())
asyncio.run(second.close())
"""


def test_a_local_campaign_configures_the_process_s_opentelemetry_once(tmp_path):
    """In a process of its own: OpenTelemetry's SDK, once configured, stays as it is for the process."""
    done = subprocess.run(
        [sys.executable, "-c", _TWO_CAMPAIGNS, str(tmp_path)], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert "already configured" in done.stderr
    assert not (tmp_path / "second" / "otel").exists()

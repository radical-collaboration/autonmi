"""Remote-side agents: the choice in a population's settings, and local-side runs as before.

Only the choice is real yet: a campaign or a population given `remote` stops with
`NotImplementedError` (`autonmi.remote`), and a run without it never reaches the remote seams.
"""

import asyncio

import pytest

import autonmi.remote
from autonmi import Campaign, CampaignConfig, PopulationConfig
from autonmi.conformance.toy import ToolToy
from autonmi.models import ModelSettings
from autonmi.remote import RemoteAgents


def test_a_population_runs_its_agents_on_the_local_side_by_default(tmp_path):
    assert PopulationConfig().remote is None
    assert CampaignConfig(run_dir=str(tmp_path)).population.remote is None


def test_a_population_calls_model_servers_or_sessions_not_both():
    assert PopulationConfig(remote=RemoteAgents(model="m")).remote == RemoteAgents(model="m")
    with pytest.raises(ValueError, match="not both"):
        PopulationConfig(remote=RemoteAgents(model="m"), model=ModelSettings(endpoints=("http://127.0.0.1:1",)))


def test_a_campaign_with_remote_side_agents_stops_before_it_starts_anything(tmp_path):
    """The service is the first thing it would start: no MCP server and no tool service started."""
    remote = PopulationConfig(remote=RemoteAgents(model="m"))
    campaign = Campaign(
        None, ToolToy(4), CampaignConfig(run_dir=str(tmp_path / "run"), population=remote, telemetry=None)
    )

    async def main():
        try:
            with pytest.raises(NotImplementedError, match="RHAPSODY's agent sessions"):
                await campaign.start_services()
        finally:
            await campaign.close()

    asyncio.run(main())
    assert campaign._mcp_procs == [] and campaign._services is None
    assert not (tmp_path / "run" / "services").exists()


def test_a_population_with_remote_side_agents_does_not_run_them_on_the_local_side(population):
    with pytest.raises(NotImplementedError, match="Flowgentic's transport"):
        population(ToolToy(4, lookups=False), remote=RemoteAgents(model="m"))


def test_a_local_side_run_never_reaches_the_remote_seams(tmp_path, monkeypatch, local_campaign):
    """The tool-calling toy, with its MCP lookups and its suspending task, passes every check."""

    def reached(*args, **kwargs):
        raise AssertionError("a local-side run reached a remote seam")

    monkeypatch.setattr(autonmi.remote, "start_service", reached)
    monkeypatch.setattr(autonmi.remote, "transports", reached)
    campaign = local_campaign(ToolToy(6), tmp_path, check=True, populations=2)
    assert campaign.config.population.remote is None
    assert campaign.checks and all(c.ok for c in campaign.checks), campaign.checks
    assert sum(r["finished"] for r in campaign.rows()) == 6

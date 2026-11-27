"""One population on its own, with the conformance kit's toys: what it writes and returns, and the
settings it refuses or warns about."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import uuid

import pytest

from autonmi.conformance.toy import ToolToy, Toy


class Stubs(Toy):
    """The scripted toy, keeping the stub replicas its population asks for."""

    def __init__(self, agents: int) -> None:
        super().__init__(agents)
        self.replicas: list[int] = []

    def stub(self, replica):
        self.replicas.append(replica)
        return super().stub(replica)


def test_a_population_returns_the_rows_and_stats_it_wrote(population, tmp_path):
    result = population(Toy(3))
    rows = [json.loads(line) for line in (tmp_path / "app" / "agents-p000.jsonl").read_text().splitlines()]
    stats = json.loads((tmp_path / "populations" / "p000" / "population.json").read_text())
    assert (result.index, result.agents) == (0, 3)
    assert rows == json.loads(json.dumps(result.rows, default=str))
    assert stats == json.loads(json.dumps(result.stats, default=str))
    assert result.telemetry is result.stats["telemetry"] and result.telemetry["checked"]
    assert (tmp_path / "populations" / "p000" / "rhapsody").is_dir()


def test_one_stub_per_replica(population):
    definition = Stubs(4)
    result = population(definition, stub_replicas=3)
    assert definition.replicas == [0, 1, 2]
    assert all(r["status"] == "done" for r in result.rows)


def test_without_cap_tokens_the_fleet_admits_by_requests(population, monkeypatch):
    from flowgentic.fleet import RequestAdmission, TokenAdmission

    from autonmi import population as module
    from autonmi.population import PopulationConfig

    defaults = PopulationConfig()
    admissions = []

    class Recorded(module.Fleet):
        def __init__(self, replicas, **kwargs) -> None:
            admissions.append(kwargs["admission"])
            super().__init__(replicas, **kwargs)

    monkeypatch.setattr(module, "Fleet", Recorded)
    population(Toy(2), cap_tokens=0, cap_requests=5)
    population(Toy(2))
    assert admissions == [RequestAdmission(5), TokenAdmission(defaults.cap_tokens, defaults.cap_requests)]


def test_max_retries_is_for_scripted_agents_only(population, caplog):
    """A population of tool-calling agents warns and runs without it."""
    with caplog.at_level(logging.WARNING, logger="autonmi.population"):
        result = population(ToolToy(2, lookups=False), max_retries=1)
    assert "max_retries=1 is for scripted agents" in caplog.text
    assert all(r["status"] == "done" for r in result.rows), result.rows


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"executor": "no_colon"}, "executor 'no_colon' is not 'module:function'"),
        ({"retries": -1}, "retries is -1"),
        ({"max_retries": -1}, "max_retries is -1"),
    ],
    ids=["executor", "retries", "max_retries"],
)
def test_a_setting_the_population_cannot_run_with_raises(population, settings, error):
    with pytest.raises(ValueError, match=error):
        population(Toy(1), **settings)


def test_a_part_of_the_run_s_miniapp_needs_rhapsody_telemetry(tmp_path):
    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import forget_store, open_store

    spec = f"memory:test-{uuid.uuid4().hex}"
    cfg = PopulationConfig(rhapsody_telemetry=False)
    try:
        run = run_population(Toy(1), 0, list(Toy(1).agents()), tmp_path, cfg, open_store(spec), spec, part=object())
        with pytest.raises(ValueError, match="needs its RHAPSODY telemetry"):
            asyncio.run(run)
    finally:
        forget_store(spec)


def test_reuse_event_loop_needs_a_rhapsody_that_takes_it(population):
    from rhapsody.backends import ConcurrentExecutionBackend

    if "reuse_event_loop" in inspect.signature(ConcurrentExecutionBackend.__init__).parameters:
        pytest.skip("this RHAPSODY's Concurrent backend takes reuse_event_loop")
    with pytest.raises(TypeError, match="reuse_event_loop"):
        population(Toy(1), reuse_event_loop=True)

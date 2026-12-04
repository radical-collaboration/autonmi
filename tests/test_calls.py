"""Calls between a campaign's agents (`autonmi.calls`), in campaigns in this process.

They need a2a-hpc, which is not on PyPI: without it they skip (requirements-calls.txt installs it).
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("a2a_hpc.api", reason="calls need a2a-hpc: pip install -r requirements-calls.txt")

from autonmi.calls import CallReply, Calls, called
from autonmi.conformance.toy import CallingToolToy, CallingToy


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _made(run: Path) -> list[dict]:
    return [r for p in sorted(run.glob("populations/p*/calls-made.jsonl")) for r in _jsonl(p)]


def _served(run: Path) -> list[dict]:
    return [r for p in sorted(run.glob("app/calls-p*.jsonl")) for r in _jsonl(p)]


@pytest.mark.parametrize("tls", [False, True], ids=["plain", "tls"])
def test_scripted_agents_call_each_other_across_populations(local_campaign, tmp_path, tls):
    toy = CallingToy(8, calls=2)
    campaign = local_campaign(toy, tmp_path, check=True, populations=2, calls=Calls(tls=tls, token=tls))
    run = campaign.run_dir
    assert all(c.ok for c in campaign.checks), [c for c in campaign.checks if not c.ok]
    rows = campaign.rows()
    assert [r["result"] for r in rows] == [toy.expected(i) for i in range(8)]
    assert all(r["calls_answered"] == 2 and r["calls_failed"] == r["calls_refused"] == 0 for r in rows)
    made, served = _made(run), _served(run)
    assert len(made) == 16 and {m["outcome"] for m in made} == {"reply"}
    assert sorted(m["message_id"] for m in made) == sorted(s["message_id"] for s in served)
    assert all(s["status"] == "done" and called(s["run_id"]) == s["agent_id"] for s in served)
    assert all(s["tasks_ok"] == 1 and s["suspensions"] == 1 for s in served)  # each doubled its number, suspended
    stats = json.loads((run / "populations" / "p000" / "population.json").read_text())["calls"]
    assert stats["made"] == {"started": 8, "recorded": 8}
    assert stats["endpoint"]["http"].startswith("https://" if tls else "http://")
    assert not (run / "calls").exists()  # the run's TLS and token material is gone


def test_tool_calling_agents_call_each_other(local_campaign, tmp_path):
    campaign = local_campaign(
        CallingToolToy(6), tmp_path, check=True, populations=3, calls=Calls(tls=False, token=False)
    )
    assert all(c.ok for c in campaign.checks), [c for c in campaign.checks if not c.ok]
    assert [r["result"] for r in campaign.rows()] == [1, 2, 3, 4, 5, 0]
    served = _served(campaign.run_dir)
    assert len(served) == 6 and all(s["model_calls"] == 1 for s in served)
    assert {m["message_id"].split("#")[1] for m in _made(campaign.run_dir)} == {"c0"}  # the model's tool call id


def test_called_runs_get_ids_of_their_own():
    assert called("a3@" + "0" * 32) == "a3"
    assert called("x@y@" + "f" * 32) == "x@y"
    assert called("a3") is None
    assert called("a3@1234") is None
    assert CallReply("refused", why="no").text == ""


# --- what a call can meet --------------------------------------------------------------------------

PLAIN = {"tls": False, "token": False}


def test_called_runs_never_wait_behind_the_population_s_agents(local_campaign, tmp_path):
    """The deadlock that one host per population meets: every agent waiting on its call holds a slot."""
    from autonmi.population import PopulationConfig

    toy = CallingToy(120, calls=1)
    population = PopulationConfig(workers=2, stagger_interval_s=0.0, max_live=20)
    campaign = local_campaign(
        toy, tmp_path, populations=2, population=population, calls=Calls(serving=8, deadline_s=30, **PLAIN)
    )
    assert [r["result"] for r in campaign.rows()] == [toy.expected(i) for i in range(120)]


def test_a_population_calls_itself(local_campaign, tmp_path):
    from calls_toys import ProbeToy

    campaign = local_campaign(ProbeToy(4, target="self"), tmp_path, populations=1, calls=Calls(**PLAIN))
    assert [r["result"] for r in campaign.rows()] == ["0", "2", "4", "6"]


def test_calls_that_cannot_be_made_are_refused_and_recorded(local_campaign, tmp_path):
    from calls_toys import ProbeToy

    campaign = local_campaign(ProbeToy(4, target="nobody"), tmp_path, populations=2, calls=Calls(**PLAIN))
    rows = campaign.rows()
    assert all(r["status"] == "done" and r["result"] == "refused: 'nobody' cannot be called" for r in rows)
    assert all(r["calls_refused"] == 1 and r["calls_answered"] == 0 for r in rows)
    made = _made(campaign.run_dir)
    assert len(made) == 4 and all(m["outcome"] == "refused" and "task_id" not in m for m in made)
    assert _served(campaign.run_dir) == []


def test_a_called_run_cannot_call(local_campaign, tmp_path):
    from calls_toys import ProbeToy

    campaign = local_campaign(ProbeToy(4, nested=True), tmp_path, populations=2, calls=Calls(**PLAIN))
    refused = "refused: a called agent cannot call: calls go one level deep"
    assert [r["result"] for r in campaign.rows()] == [f"{2 * i} {refused}" for i in range(4)]
    served = _served(campaign.run_dir)
    assert all(s["calls_refused"] == 1 for s in served)
    nested = [m for m in _made(campaign.run_dir) if called(m["caller"]) is not None]
    assert len(nested) == 4 and all(m["outcome"] == "refused" for m in nested)


def test_a_call_past_its_deadline_fails_and_its_run_is_cancelled(local_campaign, tmp_path):
    from calls_toys import ProbeToy

    toy = ProbeToy(2, nap_s=3.0, deadline_s=0.5)
    campaign = local_campaign(toy, tmp_path, populations=2, calls=Calls(**PLAIN))
    assert all(r["status"] == "done" and r["result"].startswith("failed: ") for r in campaign.rows())
    assert all(r["calls_failed"] == 1 for r in campaign.rows())
    served = _served(campaign.run_dir)
    assert len(served) == 2 and all(s["status"] == "cancelled" for s in served)


def test_a_population_that_fails_ends_the_run_and_releases_the_others(local_campaign, tmp_path):
    from calls_toys import ProbeToy

    with pytest.raises(RuntimeError, match="population p001 failed"):
        local_campaign(ProbeToy(4, fail_in=1), tmp_path, populations=2, calls=Calls(ready_timeout_s=60, **PLAIN))
    failure = json.loads((tmp_path / "run" / "app" / "failure.json").read_text())
    assert failure["cancelled"] == ["p000"] and list(failure["failed"]) == ["p001"]
    assert not (tmp_path / "run" / "calls").exists()


def test_a_population_that_fails_while_the_others_linger_releases_them(local_campaign, tmp_path, monkeypatch):
    import time

    from autonmi import calls

    linger = calls.PopulationCalls.linger

    async def fail_in_p001(self):
        if self.index == 1:
            raise RuntimeError("p001 fails after its agents")
        await linger(self)

    monkeypatch.setattr(calls.PopulationCalls, "linger", fail_in_p001)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="population p001 failed: RuntimeError: p001 fails after its agents"):
        local_campaign(CallingToy(4), tmp_path, populations=2, calls=Calls(**PLAIN))
    assert time.monotonic() - t0 < 30


def test_the_campaign_fails_when_a_population_never_gets_ready():
    import asyncio

    from autonmi.calls import READY, coordinate
    from autonmi.store import MemoryStore

    store = MemoryStore()
    store.put(READY.format(0), {"name": "p000", "http": "http://x:1"})
    with pytest.raises(TimeoutError, match=r"1 of 2 populations put no 'calls/ready/p000' key in 0.3 s: \['p001'\]"):
        asyncio.run(coordinate(store, 2, Calls(ready_timeout_s=0.3)))


def test_a_campaign_with_calls_needs_can_be_called(tmp_path):
    from autonmi import Campaign, CampaignConfig
    from autonmi.conformance.toy import Toy

    with pytest.raises(ValueError, match="can_be_called"):
        Campaign(None, Toy(2), CampaignConfig(run_dir=str(tmp_path / "run"), calls=Calls()))


def test_without_calls_an_agent_cannot_call(population):
    from autonmi.agent import PopulationContext
    from autonmi.conformance.toy import CallingToolToy

    with pytest.raises(RuntimeError, match="calls are off"):
        PopulationContext(0, [], None, "", Path("."), None).call_tool()
    with pytest.raises(RuntimeError, match="calls are off"):
        population(CallingToolToy(2))
    result = population(CallingToy(2))
    assert {r["status"] for r in result.rows} == {"failed"}
    assert "called another agent with calls off" in result.rows[0]["error"]

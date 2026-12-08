"""Calls between a campaign's agents (`autonmi.calls`), in campaigns in this process.

They need a2a-hpc, which is not on PyPI: without it they skip (requirements-calls.txt installs it).
"""

import json
import os
import shlex
from pathlib import Path

import pytest

pytest.importorskip("a2a_hpc.api", reason="calls need a2a-hpc: pip install -r requirements-calls.txt")

from autonmi.calls import CALL_CHECKS, CallReply, Calls, called, checks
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
    assert set(CALL_CHECKS) <= {c.name for c in campaign.checks}
    where = {s["message_id"]: p.stem.split("-")[1] for p in run.glob("app/calls-p*.jsonl") for s in _jsonl(p)}
    assert all(m["endpoint"] == where[m["message_id"]] for m in made)  # the population a2a-hpc's hash named
    coordinator = json.loads((run / "app" / "calls.json").read_text())
    assert [e["name"] for e in coordinator["endpoints"]] == ["p000", "p001"] and len(coordinator["done"]) == 2


def test_tool_calling_agents_call_each_other(local_campaign, tmp_path):
    campaign = local_campaign(
        CallingToolToy(6), tmp_path, check=True, populations=3, calls=Calls(tls=False, token=False)
    )
    assert all(c.ok for c in campaign.checks), [c for c in campaign.checks if not c.ok]
    assert [r["result"] for r in campaign.rows()] == [1, 2, 3, 4, 5, 0]
    served = _served(campaign.run_dir)
    assert len(served) == 6 and all(s["model_calls"] == 1 for s in served)
    assert {m["message_id"].split("#")[1] for m in _made(campaign.run_dir)} == {"c0"}  # the model's tool call id


def test_runs_served_for_calls_keep_no_conversation(local_campaign, tmp_path, monkeypatch):
    """With `conversations`, a population keeps its own agents' messages, not those of the runs it serves."""
    from autonmi import population
    from autonmi.population import PopulationConfig

    kept = []

    class Kept(population._Conversations):
        def __init__(self, *args):
            super().__init__(*args)
            kept.append(self)

    monkeypatch.setattr(population, "_Conversations", Kept)
    campaign = local_campaign(
        CallingToolToy(6),
        tmp_path,
        check=True,
        populations=3,
        calls=Calls(tls=False, token=False),
        population=PopulationConfig(workers=2, stagger_interval_s=0.0, conversations=True),
    )
    assert all(c.ok for c in campaign.checks), [c for c in campaign.checks if not c.ok]
    served = _served(campaign.run_dir)
    assert len(served) == 6 and all(s["model_calls"] == 1 for s in served)  # through the populations' runners
    assert len(kept) == 3
    assert sorted(a for c in kept for a in c.messages) == sorted(r["agent_id"] for r in campaign.rows())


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

    # the deadline leaves time for a process's first call to reach its endpoint: one that arrives past it
    # never starts a run (the endpoint's `expired`), and this test is about a run that does
    toy = ProbeToy(2, nap_s=5.0, deadline_s=2.0)
    campaign = local_campaign(toy, tmp_path, populations=2, calls=Calls(**PLAIN))
    assert all(r["status"] == "done" and r["result"].startswith("failed: ") for r in campaign.rows())
    assert all(r["calls_failed"] == 1 for r in campaign.rows())
    served = _served(campaign.run_dir)
    expired = [r.stats["calls"]["served"] for r in campaign.results]
    assert len(served) == 2 and all(s["status"] == "cancelled" for s in served), (
        served,
        _made(campaign.run_dir),
        expired,
    )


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


# --- the run's checks of its calls -------------------------------------------------------------------


def test_the_checks_find_calls_made_and_served_that_do_not_match(local_campaign, tmp_path):
    import shutil

    campaign = local_campaign(CallingToy(6, calls=1), tmp_path / "run", populations=2, calls=Calls(**PLAIN))
    run = campaign.run_dir
    assert [(c.name, c.ok) for c in checks(run)] == [(name, True) for name in CALL_CHECKS]

    def doctored(name: str, change) -> dict[str, bool]:
        copy = tmp_path / name
        shutil.copytree(run, copy)
        change(copy)
        return {c.name: c.ok for c in checks(copy)}

    def drop_first(path: Path) -> None:
        path.write_text("".join(path.read_text().splitlines(keepends=True)[1:]))

    def append(path: Path, row: dict) -> None:
        path.write_text(path.read_text() + json.dumps(row) + "\n")

    made0, served0 = run / "populations/p000/calls-made.jsonl", run / "app/calls-p000.jsonl"
    # a call made without its record: its called run matches no call either
    got = doctored("no-record", lambda r: drop_first(r / made0.relative_to(run)))
    assert got == {
        "every_call_ended": False,
        "calls_made_match_calls_served": False,
        "every_called_run_has_a_row": True,
    }
    # a reply whose called run has no row
    got = doctored("no-row", lambda r: drop_first(r / served0.relative_to(run)))
    assert got == {
        "every_call_ended": True,
        "calls_made_match_calls_served": False,
        "every_called_run_has_a_row": False,
    }
    # a called run that no call made
    stray = {**_jsonl(served0)[0], "run_id": "a0@" + "e" * 32, "message_id": "nobody#c0"}
    got = doctored("stray", lambda r: append(r / served0.relative_to(run), stray))
    assert got == {
        "every_call_ended": True,
        "calls_made_match_calls_served": False,
        "every_called_run_has_a_row": False,
    }
    # a call that ran in another population than the one it was sent to
    record = _jsonl(made0)[0]
    moved = {**record, "endpoint": "p001" if record["endpoint"] == "p000" else "p000"}
    got = doctored(
        "moved",
        lambda r: (r / made0.relative_to(run)).write_text(
            "".join(json.dumps(x) + "\n" for x in [moved, *_jsonl(made0)[1:]])
        ),
    )
    assert got["calls_made_match_calls_served"] is False


# --- under Dragon, by hand ---------------------------------------------------------------------------

# several nodes: AUTONMI_DRAGON_LAUNCH="-w slurm -t tcp --network-prefix RE", in a job of several nodes
DRAGON_LAUNCH = os.environ.get("AUTONMI_DRAGON_LAUNCH", "-s")


@pytest.mark.dragon
@pytest.mark.parametrize("mode", ["scripted", "tool"])
def test_under_dragon_agents_call_each_other_across_populations(dragon_report, mode):
    """Each population a Dragon process of its own, with its endpoint and client, TLS and the token on."""
    populations = int(os.environ.get("AUTONMI_DRAGON_POPULATIONS", "4"))
    report = dragon_report(
        "dragon_calls.py",
        mode,
        "16",
        str(populations),
        launch=shlex.split(DRAGON_LAUNCH),
        cwd=Path(__file__).parent,
        timeout_s=1200,
    )
    assert report["ok"], report["checks"]
    calls = 16 * (2 if mode == "scripted" else 1)
    assert report["made"] == {"reply": calls} and report["served"] == {"done": calls}
    pops = report["populations"]
    assert len(pops) == populations and all(p["calls"]["endpoint"]["http"].startswith("https://") for p in pops)
    if len(report["nodes"]) > 1:  # each population's endpoint on its population's node
        assert all(p["calls"]["endpoint"]["node"].split(".")[0] == p["host"].split(".")[0] for p in pops)

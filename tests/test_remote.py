"""Remote-side agents (`autonmi.remote`), on RHAPSODY's echo engine, in campaigns in this process.

They need RHAPSODY's agent contract and its echo engine, which no RHAPSODY release has yet: without
them they skip (requirements-remote.txt installs them). Flowgentic's owner of remote agents is
Flowgentic's own where it has `flowgentic.remote` (requirements-remote.txt installs it too), else the
stand-in in `remote_owner.py`.
"""

import asyncio
import json
import logging
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

pytest.importorskip("rhapsody.backends.agents", reason="needs RHAPSODY's agent contract: requirements-remote.txt")
pytest.importorskip("rhapsody.testing.echo_agent", reason="needs RHAPSODY's echo engine: requirements-remote.txt")

import remote_toys
from remote_toys import Echoes

from autonmi.population import PopulationConfig, PopulationResult
from autonmi.remote import REMOTE_CHECKS, REMOTE_ROW_FIELDS, AgentService, Pipeline, RemoteAgents, RemoteSide, checks

ECHO = "rhapsody.testing.echo_agent:EchoAgentBackend"


@pytest.fixture(autouse=True)
def owner(monkeypatch):
    """Flowgentic's owner of remote agents: Flowgentic's own when it has one, else the stand-in."""
    try:
        import flowgentic.remote as found
    except ImportError:
        import remote_owner as found

        monkeypatch.setitem(sys.modules, "flowgentic.remote", found)
    return found


def _remote(**settings) -> PopulationConfig:
    return PopulationConfig(workers=2, stagger_interval_s=0.0, remote=RemoteAgents(**{"engine": ECHO, **settings}))


def _rows(campaign) -> dict:
    return {r["agent_id"]: r for r in campaign.rows()}


def _population(run, index: int = 0) -> dict:
    return json.loads((run / "populations" / f"p{index:03d}" / "population.json").read_text())


# --- campaigns ---------------------------------------------------------------------------------------


def test_a_remote_side_campaign_runs_every_agent_on_the_engine(local_campaign, tmp_path):
    campaign = local_campaign(Echoes(6), tmp_path, check=True, populations=2, population=_remote())
    assert all(c.ok for c in campaign.checks), [c for c in campaign.checks if not c.ok]
    assert set(REMOTE_CHECKS) <= {c.name for c in campaign.checks}
    rows = _rows(campaign)
    assert {a: r["answer"] for a, r in rows.items()} == {f"a{i}": f"a{i} re: task {i}" for i in range(6)}
    for r in rows.values():
        assert set(REMOTE_ROW_FIELDS) <= set(r)
        assert r["status"] == "done" and r["finished"] and r["suspensions"] == 0
        assert r["turns"] == 1 and r["turns_failed"] == 0 and r["model_calls"] == 1
        assert r["prompt_tokens"] == 1 and r["output_tokens"] == 1 and r["usage_partial"] == 0
        assert r["model_wait_s"] is None and r["model_service_s"] is None
        assert r["pipeline"] == "default" and not r["session_ended"]
        assert r["tasks_ok"] == r["tasks_failed"] == 0
    run = campaign.run_dir
    for index in (0, 1):
        stats = _population(run, index)
        assert stats["fleet_calls"] is None and stats["model_outages"] is None
        assert stats["runner"]["agents_started"] == stats["runner"]["agents_stopped"] == 3
        assert stats["remote"]["turns"] == {"done": 3, "failed": 0} and stats["remote"]["sends"] == 3
        assert stats["remote"]["pipelines"] == {"default": 3} and stats["remote"]["usage"]["model_calls"] == 3
    service = json.loads((run / "remote" / "service.json").read_text())
    assert service == {"engine": ECHO, "backend": "agents", "agents": {"STOPPED": 6}}
    config = json.loads((run / "campaign.json").read_text())["config"]["population"]["remote"]
    assert config["engine"] == ECHO and config["pipeline"] == "default"


def test_an_agent_that_ends_without_its_result_is_nudged_once(local_campaign, tmp_path):
    campaign = local_campaign(Echoes(4, nudge=("a1", "a3")), tmp_path, check=True, population=_remote())
    assert all(c.ok for c in campaign.checks), [c for c in campaign.checks if not c.ok]
    rows = _rows(campaign)
    assert rows["a1"]["answers"] == ["a1 re: task 1", "a1 re: Report now."]
    assert rows["a0"]["answers"] == ["a0 re: task 0"]
    assert {a: r["turns"] for a, r in rows.items()} == {"a0": 1, "a1": 2, "a2": 1, "a3": 2}
    assert {a: r["model_calls"] for a, r in rows.items()} == {"a0": 1, "a1": 2, "a2": 1, "a3": 2}


def test_each_population_or_each_agent_gets_its_pipeline(local_campaign, tmp_path):
    pipelines = (Pipeline("even"), Pipeline("odd"))
    per_population = _remote(pipelines=pipelines, pipeline=("odd", "even"))
    campaign = local_campaign(Echoes(4), tmp_path / "a", check=True, populations=2, population=per_population)
    assert {a: r["pipeline"] for a, r in _rows(campaign).items()} == {
        "a0": "odd",
        "a1": "odd",
        "a2": "even",
        "a3": "even",
    }
    per_agent = _remote(pipelines=pipelines, pipeline="odd", assign="remote_toys:by_parity")
    campaign = local_campaign(Echoes(4), tmp_path / "b", check=True, populations=2, population=per_agent)
    assert {a: r["pipeline"] for a, r in _rows(campaign).items()} == {
        "a0": "even",
        "a1": "odd",
        "a2": "even",
        "a3": "odd",
    }
    assert _population(campaign.run_dir)["remote"]["pipelines"] == {"even": 1, "odd": 1}


@pytest.mark.parametrize(
    "settings, why",
    [
        ({"pipelines": (Pipeline("even"),), "pipeline": "even", "assign": "remote_toys:to_nowhere"}, "nowhere"),
        ({"pipeline": "even", "assign": "remote_toys:broken"}, "LookupError"),
        ({"pipeline": "even", "engine": "remote_toys:refusing"}, "no room for a1"),
    ],
    ids=["unknown-pipeline", "assign-raises", "engine-refuses"],
)
def test_an_agent_that_does_not_start_fails_alone(local_campaign, tmp_path, settings, why):
    campaign = local_campaign(Echoes(3), tmp_path, check=True, population=_remote(**settings))
    rows = _rows(campaign)
    assert rows["a1"]["status"] == "failed" and why in rows["a1"]["error"]
    assert rows["a1"]["turns"] == 0 and rows["a1"]["pipeline"] is None
    assert rows["a0"]["status"] == rows["a2"]["status"] == "done"
    stats = _population(campaign.run_dir)
    runner = stats["runner"]
    assert runner["start_failures"] == 1 and runner["agents_started"] == runner["agents_stopped"] == 2
    assert stats["remote"]["pipelines"] == {"even": 2}
    assert all(c.ok for c in campaign.checks if c.name in REMOTE_CHECKS)


def test_the_spec_carries_the_agent_s_settings(local_campaign, tmp_path):
    remote_toys.ENGINES.clear()
    local_campaign(Echoes(2), tmp_path, population=_remote(engine="remote_toys:recording", turn_timeout_s=42.0))
    (engine,) = remote_toys.ENGINES
    assert sorted(s.agent_id for s in engine.specs) == ["a0", "a1"]
    for spec in engine.specs:
        assert spec.role == "Echo." and spec.max_tool_call_iterations == 5 and spec.turn_timeout == 42.0
        assert spec.tools is None and not spec.mcp_servers and not spec.initial_messages


def test_usage_the_engine_did_not_report_fails_its_check(local_campaign, tmp_path):
    campaign = local_campaign(Echoes(3), tmp_path, check=True, population=_remote(engine="remote_toys:gappy"))
    rows = _rows(campaign)
    assert all(r["status"] == "done" for r in rows.values())
    assert {a: r["usage_partial"] for a, r in rows.items()} == {"a0": 1, "a1": 1, "a2": 0}
    assert {a: r["model_calls"] for a, r in rows.items()} == {"a0": 0, "a1": 1, "a2": 1}
    assert _population(campaign.run_dir)["remote"]["usage_partial"] == 2
    ok = {c.name: c.ok for c in campaign.checks}
    assert not ok["remote_usage_complete"] and ok["remote_agents_stopped"] and ok["remote_turns_reported_once"]


def test_an_agent_whose_session_ended_is_not_nudged(local_campaign, tmp_path):
    population = _remote(engine="remote_toys:ending")
    campaign = local_campaign(Echoes(2, nudge=("a0", "a1")), tmp_path, check=True, population=population)
    rows = _rows(campaign)
    assert rows["a0"]["status"] == "done" and rows["a0"]["session_ended"]
    assert rows["a0"]["answers"] == ["a0 re: task 0"] and rows["a0"]["turns"] == 1
    assert rows["a1"]["turns"] == 2 and not rows["a1"]["session_ended"]
    assert all(c.ok for c in campaign.checks if c.name in REMOTE_CHECKS)


def test_a_failed_turn_or_an_ended_session_fails_its_agent(local_campaign, tmp_path):
    campaign = local_campaign(Echoes(3), tmp_path, check=True, population=_remote(engine="remote_toys:flaky"))
    rows = _rows(campaign)
    assert rows["a0"]["status"] == "done"
    assert rows["a1"]["status"] == "failed" and "TurnFailed" in rows["a1"]["error"] and not rows["a1"]["session_ended"]
    assert rows["a2"]["status"] == "failed" and "SessionEnded" in rows["a2"]["error"] and rows["a2"]["session_ended"]
    assert rows["a1"]["turns"] == 0 and rows["a1"]["turns_failed"] == 1 and rows["a1"]["model_calls"] == 1
    stats = _population(campaign.run_dir)
    assert stats["remote"]["turns"] == {"done": 1, "failed": 2} and stats["remote"]["sessions_ended"] == 1
    assert stats["runner"]["agents_stopped"] == 3
    ok = {c.name: c.ok for c in campaign.checks}
    assert ok["remote_agents_stopped"] and ok["remote_turns_reported_once"] and ok["remote_usage_complete"]


def test_cancelled_populations_stop_their_agents(local_campaign, tmp_path):
    remote_toys.ENGINES.clear()
    population = _remote(engine="remote_toys:held_echo", stop_timeout_s=5.0)
    with pytest.raises(TimeoutError):
        local_campaign(Echoes(3), tmp_path, populations=1, population=population, timeout_s=2.0)
    (engine,) = remote_toys.ENGINES
    assert engine.agents == {"a0": engine.agents["a0"], "a1": engine.agents["a1"], "a2": engine.agents["a2"]}
    assert {s.value for s in engine.agents.values()} == {"STOPPED"}
    assert ("a0", "task 0") in engine.started  # its turn was in flight when the population was cancelled
    service = json.loads((tmp_path / "run" / "remote" / "service.json").read_text())
    assert service["agents"] == {"STOPPED": 3}


def test_a_remote_side_mini_app_passes_its_run_s_checks(tmp_path):
    """The run's `MiniApp`, the campaign's OpenTelemetry export and the run's summary, in a process of its own."""
    pytest.importorskip("wfMiniAPI", reason="needs workflow-mini-apps")
    script = Path(__file__).with_name("remote_miniapp.py")
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "run")], cwd=tmp_path, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-3000:]
    summary = json.loads(done.stdout.strip().splitlines()[-1])
    assert summary["ok"] and summary["agents_by_end"] == {"finished": 6}
    assert summary["model_calls"] == 7  # six turns, and one nudge
    names = {c["name"] for c in summary["checks"]}
    assert set(REMOTE_CHECKS) <= names and "simulation_tasks_match_the_application" in names
    assert "fleet_calls_match_the_rows" not in names  # no fleet makes remote-side agents' model calls


def test_local_only_settings_are_warned_about(local_campaign, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="autonmi.remote"):
        campaign = local_campaign(Echoes(2, local_only=True), tmp_path, check=True, population=_remote())
    assert all(c.ok for c in campaign.checks)
    assert "model_kwargs and on_call not used" in caplog.text


# --- what remote-side populations refuse -------------------------------------------------------------


@pytest.mark.parametrize(
    "settings, refused",
    [
        ({"population": _remote(engine="dragon")}, NotImplementedError),
        ({"population": _remote(), "runtime": "dragon"}, NotImplementedError),
        ({"population": _remote(), "simulation_gpus": [0]}, ValueError),
        ({"population": _remote(pipeline=("a", "b")), "populations": 3}, ValueError),
        ({"population": _remote(max_history_messages=3)}, NotImplementedError),
        ({"population": _remote(start_timeout_s=10.0)}, NotImplementedError),
        ({"population": _remote(pipelines=(Pipeline("default", model={"model_name": "m"}),))}, NotImplementedError),
        ({"population": _remote(pipelines=(Pipeline("default", hardware={"num_gpus": 1}),))}, NotImplementedError),
        (
            {"population": PopulationConfig(backend="dragon", remote=RemoteAgents(engine=ECHO))},
            ValueError,
        ),
    ],
    ids=[
        "dragon-engine",
        "dragon-runtime",
        "simulation-gpus",
        "pipelines-per-population",
        "max-history",
        "start-timeout",
        "pipeline-model",
        "pipeline-hardware",
        "dragon-backend",
    ],
)
def test_a_campaign_refuses_what_remote_side_populations_cannot_run(tmp_path, settings, refused):
    from autonmi import Campaign, CampaignConfig

    with pytest.raises(refused):
        Campaign(object(), Echoes(2), CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, **settings))
    assert not (tmp_path / "run").exists()


def test_the_fleet_s_settings_are_warned_about(tmp_path, caplog):
    from autonmi import CampaignConfig
    from autonmi.remote import FLEET_SETTINGS, check_campaign

    remote = RemoteAgents(engine=ECHO)
    population = PopulationConfig(remote=remote, cap_tokens=1000, stub_replicas=2)
    with caplog.at_level(logging.WARNING, logger="autonmi.remote"):
        check_campaign(remote, CampaignConfig(run_dir=str(tmp_path), telemetry=None, population=population))
    assert "cap_tokens is the fleet's" in caplog.text and "stub_replicas is the fleet's" in caplog.text
    assert "cap_requests" not in caplog.text and set(FLEET_SETTINGS) >= {"cap_tokens", "stub_replicas"}


def test_dragon_s_settings_at_their_defaults_pass(tmp_path):
    from autonmi import CampaignConfig
    from autonmi.remote import check_campaign

    remote = RemoteAgents(engine=ECHO, pipelines=(Pipeline("default"),), start_timeout_s=300, max_history_messages=None)
    check_campaign(
        remote, CampaignConfig(run_dir=str(tmp_path), telemetry=None, population=PopulationConfig(remote=remote))
    )


def test_the_engine_is_required():
    with pytest.raises(TypeError):
        RemoteAgents()  # pyright: ignore[reportCallIssue]


def test_remote_row_fields_are_not_reserved_on_the_local_side():
    from autonmi.agent import ROW_FIELDS

    assert not set(REMOTE_ROW_FIELDS) & set(ROW_FIELDS)


def test_remote_side_agents_make_no_calls(tmp_path):
    from autonmi import Campaign, CampaignConfig
    from autonmi.calls import Calls

    class Callable(Echoes):
        def can_be_called(self, agent_id):
            return True

    config = CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, population=_remote(), calls=Calls())
    with pytest.raises(ValueError, match="do not call each other"):
        Campaign(object(), Callable(2), config)


def test_without_flowgentic_s_owner_a_campaign_says_what_is_missing(tmp_path, monkeypatch):
    from autonmi import Campaign, CampaignConfig

    monkeypatch.setitem(sys.modules, "flowgentic.remote", None)  # an import of it raises ImportError
    with pytest.raises(ImportError, match=r"flowgentic\.remote"):
        Campaign(
            object(), Echoes(2), CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, population=_remote())
        )
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "settings, match",
    [
        ({"engine": "echo"}, "module:name"),
        ({"assign": "by_parity"}, "module:name"),
        ({"pipelines": (Pipeline("a"), Pipeline("a")), "pipeline": "a"}, "share names"),
        ({"pipelines": (Pipeline("a"),), "pipeline": "b"}, "no Pipeline defines"),
        ({"pipeline": ()}, "give a pipeline's name"),
        ({"turn_timeout_s": 0}, "positive"),
        ({"start_timeout_s": True}, "positive"),
        ({"stop_timeout_s": -1}, "zero or more"),
        ({"stop_timeout_s": "5"}, "zero or more"),
        ({"max_history_messages": 0}, "at least 1"),
    ],
)
def test_remote_agents_refuse_settings_that_cannot_hold(settings, match):
    with pytest.raises(ValueError, match=match):
        RemoteAgents(**{"engine": ECHO, **settings})


def test_with_assign_pipeline_may_name_what_pipelines_do_not_define():
    RemoteAgents(engine=ECHO, pipelines=(Pipeline("even"),), pipeline="default", assign="remote_toys:by_parity")


@pytest.mark.parametrize(
    "settings, refused",
    [
        ({"engine": "remote_toys:no_such_factory"}, AttributeError),
        ({"engine": "no_such_module:factory"}, ImportError),
        ({"assign": "remote_toys:no_such_function"}, AttributeError),
        ({"assign": "remote_toys:ENGINES"}, ValueError),
    ],
    ids=["no-factory", "no-module", "no-function", "not-callable"],
)
def test_a_campaign_refuses_references_to_nothing_before_it_writes(tmp_path, settings, refused):
    from autonmi import Campaign, CampaignConfig

    config = CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, population=_remote(**settings))
    with pytest.raises(refused):
        Campaign(object(), Echoes(2), config)
    assert not (tmp_path / "run").exists()


def test_a_population_config_refuses_remote_with_a_model_or_gpus():
    from autonmi.models import ModelSettings

    with pytest.raises(ValueError, match="no model"):
        PopulationConfig(remote=RemoteAgents(engine=ECHO), model=ModelSettings(endpoints=("http://localhost:1",)))
    with pytest.raises(ValueError, match="no gpus"):
        PopulationConfig(remote=RemoteAgents(engine=ECHO), gpus=[0])


@pytest.mark.parametrize(
    "toy, refused",
    [("toy", TypeError), ("tools", NotImplementedError)],
    ids=["scripted-agents", "agents-with-tools"],
)
def test_a_remote_side_population_refuses_agents_it_cannot_run(tmp_path, toy, refused):
    from autonmi.conformance.toy import ToolToy, Toy
    from autonmi.population import run_population
    from autonmi.store import forget_store, open_store

    definition = Toy(2) if toy == "toy" else ToolToy(2)
    spec = f"memory:test-{uuid.uuid4().hex}"

    async def main():
        service = AgentService(RemoteAgents(engine=ECHO), tmp_path / "remote")
        await service.start()
        try:
            cfg = _remote()
            specs = list(definition.agents())
            await run_population(definition, 0, specs, tmp_path, cfg, open_store(spec), spec, agents=service)
        finally:
            await service.stop()

    try:
        with pytest.raises(refused):
            asyncio.run(main())
    finally:
        forget_store(spec)


def test_a_remote_side_population_needs_the_campaign_s_engine(tmp_path):
    from autonmi.population import run_population

    with pytest.raises(ValueError, match="agent backend"):
        asyncio.run(run_population(Echoes(1), 0, [], tmp_path, _remote(), None, "memory:x"))


def test_an_engine_factory_must_give_an_agent_backend(tmp_path):
    service = AgentService(RemoteAgents(engine="remote_toys:not_an_engine"), tmp_path)
    with pytest.raises(TypeError, match="not an AgentBackend"):
        asyncio.run(service.start())


class _Server:
    """An MCP server's process, as `autonmi.mcp.stop_servers` stops it."""

    stopped = 0

    def terminate(self) -> None:
        self.stopped += 1

    def wait(self, timeout=None) -> int:
        return 0

    def kill(self) -> None:
        pass


def test_the_tool_services_stop_when_the_engine_s_stop_fails(tmp_path, monkeypatch):
    from autonmi import Campaign, CampaignConfig, _toolservice

    def service(cfg, req_q, reply_qs, ctrl_q):
        ctrl_q.put(("service-ready", {"index": cfg["index"]}))
        req_q.get()
        ctrl_q.put(("service-done", {"index": cfg["index"]}))

    class Served(Echoes):
        def services(self, run_dir, servers=1):
            return [server], ["http://127.0.0.1:9/mcp"]

    server = _Server()
    monkeypatch.setattr(_toolservice, "service_main", service)
    config = CampaignConfig(
        run_dir=str(tmp_path / "run"), telemetry=None, population=_remote(engine="remote_toys:stop_fails")
    )
    campaign = Campaign(None, Served(2), config)

    async def life():
        await campaign.start_services()
        try:
            with pytest.raises(RuntimeError, match="did not shut down"):
                await campaign.stop_services()
            # stopped by stop_services itself, not left to close
            assert json.loads((tmp_path / "run" / "services" / "toolservice-0.json").read_text()) == {"index": 0}
            assert server.stopped == 1
        finally:
            await campaign.close()

    asyncio.run(life())
    assert server.stopped == 1
    service_json = json.loads((tmp_path / "run" / "remote" / "service.json").read_text())
    assert "did not shut down" in service_json["stop_error"]


def test_a_turn_reported_twice_is_found(tmp_path):
    from types import SimpleNamespace

    from autonmi.agent import ToolAgent

    async def main():
        service = AgentService(RemoteAgents(engine=ECHO), tmp_path)
        await service.start()
        try:
            side = RemoteSide(service, RemoteAgents(engine=ECHO), ToolAgent(system_prompt="Echo.", tools=[]), 0, None)
            usage = {
                "prompt_tokens": 1,
                "output_tokens": 1,
                "cached_prompt_tokens": 0,
                "model_calls": 1,
                "partial": False,
            }
            turn = {"agent_id": "a0", "n": 0, "key": "t/0", "uid": "flowgentic.turn/t/0", "state": "DONE"}
            event = SimpleNamespace(**turn, result=object(), usage=usage, session_ended=False)
            side.on_turn(event)
            side.on_turn(event)
            return side.row("a0"), side.stats()
        finally:
            await service.stop()

    row, stats = asyncio.run(main())
    assert row["turns"] == 2 and row["model_calls"] == 2
    assert stats["keys_done_twice"] == ["t/0"] and stats["keys_done_twice_count"] == 1
    assert stats["sends_reported_twice"] == ["flowgentic.turn/t/0"] and stats["sends_reported_twice_count"] == 1
    runner = {"agents_started": 1, "start_failures": 0, "agents_stopped": 1, "stop_failures": 0, "unstopped": {}}
    runner |= {"turns_sent": 2, "turns_done": 2, "turns_failed": 0}
    found = {c.name: c.ok for c in checks([PopulationResult(0, 1, [], {"runner": runner, "remote": stats})])}
    assert found == {"remote_agents_stopped": True, "remote_turns_reported_once": False, "remote_usage_complete": True}


def test_the_engine_shuts_down_when_its_session_cannot_be_made(tmp_path, monkeypatch):
    import rhapsody.api.session
    from rhapsody.testing.echo_agent import EchoAgentBackend

    shut = []

    async def shutdown(self):
        shut.append(self.name)

    def no_session(*args, **kwargs):
        raise RuntimeError("no session")

    monkeypatch.setattr(EchoAgentBackend, "shutdown", shutdown)
    monkeypatch.setattr(rhapsody.api.session, "Session", no_session)
    service = AgentService(RemoteAgents(engine=ECHO), tmp_path)
    with pytest.raises(RuntimeError, match="no session"):
        asyncio.run(service.start())
    assert len(shut) == 1 and service.session is None


def test_the_service_stops_once(tmp_path):
    async def main():
        service = AgentService(RemoteAgents(engine=ECHO), tmp_path)
        await service.start()
        await service.stop()
        await service.stop()

    asyncio.run(main())
    assert json.loads((tmp_path / "service.json").read_text())["agents"] == {}


# --- the checks --------------------------------------------------------------------------------------


def _result(index: int, runner: dict | None = None, remote: dict | None = None) -> PopulationResult:
    runner = {
        "agents_started": 2,
        "start_failures": 0,
        "agents_stopped": 2,
        "stop_failures": 0,
        "unstopped": {},
        "turns_sent": 2,
        "turns_done": 2,
        "turns_failed": 0,
        **(runner or {}),
    }
    remote = {
        "turns": {"done": 2, "failed": 0},
        "sends": 2,
        "usage_partial": 0,
        "keys_done_twice_count": 0,
        "sends_reported_twice_count": 0,
        **(remote or {}),
    }
    return PopulationResult(index, 2, [], {"runner": runner, "remote": remote})


@pytest.mark.parametrize(
    "runner, remote, failed",
    [
        ({}, {}, set()),
        ({"agents_stopped": 1}, {}, {"remote_agents_stopped"}),
        ({"stop_failures": 1, "unstopped": {"a0": "TimeoutError"}}, {}, {"remote_agents_stopped"}),
        ({}, {"keys_done_twice": ["t/0"], "keys_done_twice_count": 1}, {"remote_turns_reported_once"}),
        ({}, {"sends_reported_twice": ["u"], "sends_reported_twice_count": 1}, {"remote_turns_reported_once"}),
        ({}, {"usage_partial": 2}, {"remote_usage_complete"}),
        ({"agents_started": None, "agents_stopped": None}, {}, {"remote_agents_stopped"}),
        ({"turns_done": 1}, {}, {"remote_turns_reported_once"}),
        ({"turns_sent": 1}, {}, {"remote_turns_reported_once"}),
        ({"turns_sent": None}, {}, {"remote_turns_reported_once"}),
        ({"turns_sent": 3}, {}, set()),
        ({"unstopped": None}, {}, {"remote_agents_stopped"}),
    ],
    ids=[
        "clean",
        "not-stopped",
        "stop-failed",
        "key-twice",
        "send-twice",
        "usage-partial",
        "stops-not-counted",
        "turns-disagree",
        "sends-unreported",
        "sends-not-counted",
        "a-cancelled-send",
        "unstopped-not-reported",
    ],
)
def test_the_remote_checks(runner, remote, failed):
    found = checks([_result(0), _result(1, runner, remote)])
    assert [c.name for c in found] == list(REMOTE_CHECKS)
    assert {c.name for c in found if not c.ok} == failed

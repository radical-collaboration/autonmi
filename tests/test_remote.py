"""Remote-side agents (`autonmi.remote`), on RHAPSODY's echo engine, in campaigns in this process; and on
a stand-in for RHAPSODY's Dragon backends, and on Dragon itself under `AUTONMI_DRAGON_TEST=1`.

They need RHAPSODY's agent contract and its echo engine, and Flowgentic's runner for remote agents and
its tool bridge (`flowgentic.remote`), which no release of either has yet: without them they skip
(requirements-remote.txt installs them).
"""

import asyncio
import dataclasses
import importlib
import inspect
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("rhapsody.backends.agents", reason="needs RHAPSODY's agent contract: requirements-remote.txt")
pytest.importorskip("rhapsody.testing.echo_agent", reason="needs RHAPSODY's echo engine: requirements-remote.txt")
pytest.importorskip("flowgentic.remote", reason="needs Flowgentic's runner for remote agents: requirements-remote.txt")

import flowgentic.remote as _owner
import remote_toys
from remote_toys import Echoes

from autonmi.conformance.toy import ToolToy, wanted
from autonmi.population import PopulationConfig, PopulationResult
from autonmi.remote import (
    REMOTE_CHECKS,
    REMOTE_ROW_FIELDS,
    AgentService,
    Pipeline,
    RemoteAgents,
    RemoteSide,
    checks,
)

if not hasattr(_owner, "ToolBridge"):
    pytest.skip("needs Flowgentic's tool bridge: requirements-remote.txt", allow_module_level=True)

ECHO = "rhapsody.testing.echo_agent:EchoAgentBackend"


def _remote(**settings) -> PopulationConfig:
    return PopulationConfig(workers=2, stagger_interval_s=0.0, remote=RemoteAgents(**{"engine": ECHO, **settings}))


PIPELINES = (
    Pipeline("a", {"model_name": "model-a"}),
    Pipeline("b", {"model_name": "model-b", "use_async_streaming": False}, {"num_gpus": 1}),
)


BRIDGE_TIMEOUT = inspect.signature(_owner.ToolBridge).parameters["server_timeout"].default
"""The MCP timeout Flowgentic's tool bridge gives an agent's server when it is given none: 600 s."""


def _dragon(**settings) -> PopulationConfig:
    """Remote-side populations on Dragon's engine, the first on pipeline `a`, the second on `b`."""
    remote = RemoteAgents(**{"engine": "dragon", "pipelines": PIPELINES, "pipeline": ("a", "b"), **settings})
    return PopulationConfig(workers=2, stagger_interval_s=0.0, remote=remote)


@pytest.fixture
def fake_dragon(monkeypatch):
    """`fake_dragon(**settings)`: RHAPSODY's Dragon backends replaced by a `remote_toys.FakeDragon`."""
    from autonmi import remote

    def use(**settings):
        fake = remote_toys.FakeDragon(**settings)
        monkeypatch.setattr(remote, "_dragon", lambda: fake.ns)
        return fake

    return use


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
        assert stats["remote"]["bridge"] is None  # no tools, no tool bridge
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


def test_partial_or_missing_usage_fails_its_check_on_an_engine_that_reports_usage(local_campaign, tmp_path):
    """On an engine that reports usage, a turn without it counts as partial, with no model calls or tokens,
    and fails the usage check, as a turn with partial usage does; only `"dragon-batch"` may leave it out."""
    campaign = local_campaign(Echoes(3), tmp_path, check=True, population=_remote(engine="remote_toys:gappy"))
    rows = _rows(campaign)
    assert all(r["status"] == "done" for r in rows.values())
    assert {a: r["usage_partial"] for a, r in rows.items()} == {"a0": 1, "a1": 1, "a2": 0}
    assert {a: r["model_calls"] for a, r in rows.items()} == {"a0": 0, "a1": 1, "a2": 1}
    assert (rows["a0"]["prompt_tokens"], rows["a0"]["output_tokens"], rows["a0"]["cached_prompt_tokens"]) == (0, 0, 0)
    stats = _population(campaign.run_dir)["remote"]
    assert (stats["usage_partial"], stats["usage_missing"]) == (2, 0)
    found = {c.name: c for c in campaign.checks}
    assert found["remote_usage_complete"].detail == {"usage_partial": {"p000": 2}, "usage_missing": {"p000": 0}}
    ok = {name: c.ok for name, c in found.items()}
    assert not ok["remote_usage_complete"] and ok["remote_agents_stopped"] and ok["remote_turns_reported_once"]


@pytest.mark.parametrize("engine", ["dragon-batch", "dragon", ECHO])
def test_turns_without_usage_pass_the_usage_check_only_under_dragon_batch(tmp_path, engine):
    """Under `"dragon-batch"`, whose Dragon agents report no usage, a turn without it counts its assistant
    messages as its model calls and passes; on an engine that reports usage, it counts as partial and fails.
    On every engine, a turn with usage counts it, and a turn the engine did not run counts in neither."""
    from types import SimpleNamespace

    from autonmi.agent import ToolAgent

    if engine in ("dragon", "dragon-batch"):
        remote = RemoteAgents(engine=engine, pipelines=(Pipeline("default", {"model_name": "m"}),))
    else:
        remote = RemoteAgents(engine=engine)

    async def main():
        service = AgentService(RemoteAgents(engine=ECHO), tmp_path)
        await service.start()
        try:
            side = RemoteSide(service, remote, ToolAgent(system_prompt="Echo.", tools=[]), 0, None, None)
            messages = [{"role": "assistant", "content": "a"}, {"role": "tool"}, {"role": "assistant", "content": "b"}]
            # as Dragon's: a turn that ends gives its messages, a failed one none
            for n, (state, new) in enumerate((("DONE", messages), ("FAILED", []))):
                turn = {"agent_id": "a0", "n": n, "key": f"t/{n}", "uid": f"u/{n}", "state": state}
                result = SimpleNamespace(new_messages=new)
                side.on_turn(SimpleNamespace(**turn, result=result, usage=None, session_ended=False))
            full = {"prompt_tokens": 3, "output_tokens": 1, "cached_prompt_tokens": 0, "model_calls": 1}
            for n, (state, result, usage) in enumerate(
                (
                    ("FAILED", None, None),  # turns the engine did not run, without usage and with partial usage
                    ("FAILED", None, {"partial": True}),
                    ("DONE", SimpleNamespace(new_messages=messages), full),  # a turn that reports its usage
                ),
                start=2,
            ):
                turn = {"agent_id": "a0", "n": n, "key": f"t/{n}", "uid": f"u/{n}", "state": state}
                side.on_turn(SimpleNamespace(**turn, result=result, usage=usage, session_ended=False))
            return side.row("a0"), side.stats()
        finally:
            await service.stop()

    row, stats = asyncio.run(main())
    runner = {"agents_started": 1, "start_failures": 0, "agents_stopped": 1, "stop_failures": 0, "unstopped": {}}
    found = {c.name: c for c in checks([PopulationResult(0, 1, [], {"runner": runner, "remote": stats})])}
    usage = found["remote_usage_complete"]
    assert stats["engine"] == engine
    assert (row["prompt_tokens"], row["output_tokens"]) == (3, 1)  # the turn with usage, on every engine
    if engine == "dragon-batch":  # the two turns it ran without usage: 2 calls from their messages, and 1
        assert (row["model_calls"], row["usage_partial"]) == (3, 0)
        assert stats["usage_missing"] == 2 and stats["usage_partial"] == 0
        assert usage.ok and usage.detail["usage_missing"] == {"p000": 2}
    else:  # the two turns it ran without usage are partial, with no calls; the ones it did not run, neither
        assert (row["model_calls"], row["usage_partial"]) == (1, 2)
        assert stats["usage_missing"] == 0 and stats["usage_partial"] == 2
        assert not usage.ok and usage.detail["usage_partial"] == {"p000": 2}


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
    assert "a pipeline's chat_template_kwargs reach the model's chat template" in caplog.text


class _Kept(ToolToy):
    """The tool-calling toy, keeping what the store holds under `remote/` when the run verifies."""

    def verify(self, rows, store):
        self.left = sorted(k for k in store.keys() if k.startswith("remote/"))  # noqa: SIM118 - the store's own
        return super().verify(rows, store)


@pytest.mark.parametrize("lookups", [False, True], ids=["task-and-inline-tools", "with-mcp-lookups"])
def test_the_tool_calling_toy_runs_remote_side(local_campaign, tmp_path, lookups):
    """The conformance kit's toy: `double` as tasks of the population's engine, `report` inline, and
    `lookup` through the campaign's tool services; the engine calls them over the tool bridge."""
    remote_toys.ENGINES.clear()
    toy = _Kept(4, lookups=lookups)
    campaign = local_campaign(
        toy, tmp_path, check=True, populations=2, population=_remote(engine="remote_toys:stub_engine")
    )
    assert all(c.ok for c in campaign.checks), [c for c in campaign.checks if not c.ok]
    assert {"every_sum_is_right", "remote_tools_served"} <= {c.name for c in campaign.checks}
    rows = _rows(campaign)
    for i in range(4):
        r = rows[f"a{i}"]
        assert r["status"] == "done" and r["finished"] and r["tasks_ok"] == wanted(i) and r["tasks_failed"] == 0
        assert r["model_calls"] == lookups + wanted(i) + 2  # each tool call, the report, and the answer
        assert r["turns"] == 1 and r["usage_partial"] == 0
    assert toy.left == []  # the runner keeps no agent's state once it has ended
    bridge = _population(campaign.run_dir)["remote"]["bridge"]
    assert bridge["task_calls"] == wanted(0) + wanted(1) and bridge["inline_calls"] == 2
    assert bridge["service_calls"] == (2 if lookups else 0) and bridge["errors"] == bridge["refused"] == 0
    (engine,) = remote_toys.ENGINES
    server = engine.servers["a0"][0]
    assert server.alias == "app" and server.token
    assert server.url.startswith("http://127.0.0.1:") and server.url.endswith("/agents/a0/mcp")  # on bridge_host
    assert server.timeout == 600.0  # turn_timeout_s: Dragon's MCP client waits that long for a tool call


def test_without_a_turn_timeout_a_tool_call_gets_the_bridge_s_default(local_campaign, tmp_path):
    remote_toys.ENGINES.clear()
    campaign = local_campaign(
        _Kept(2, lookups=False),
        tmp_path,
        check=True,
        population=_remote(engine="remote_toys:stub_engine", turn_timeout_s=None),
    )
    assert all(c.ok for c in campaign.checks), [c for c in campaign.checks if not c.ok]
    (engine,) = remote_toys.ENGINES
    assert engine.servers["a0"][0].timeout == BRIDGE_TIMEOUT  # the bridge's server_timeout, not RHAPSODY's 5 s


def test_a_cancelled_population_stops_its_agents_before_its_bridge_closes(local_campaign, tmp_path, monkeypatch):
    """Cancelled while task calls hold, a population stops its agents, then closes its bridge: no call is
    left in flight, and the bridge listens no more."""
    import autonmi.conformance.toy as toy_module

    events, ports, stats, gate = [], [], {}, threading.Event()
    double, aclose, stop = toy_module.double, RemoteSide.aclose, _owner.ToolBridge.stop

    def held(x: float) -> dict:
        gate.wait(10)  # held until the bridge has closed
        return double(x)

    async def closing(self):
        events.append("agents stopped")
        await aclose(self)

    async def stopping(self):
        events.append("bridge closed")
        ports.append(self.port)
        try:
            await stop(self)
        finally:
            gate.set()
            stats.update(self.stats())

    monkeypatch.setattr(toy_module, "double", held)
    monkeypatch.setattr(RemoteSide, "aclose", closing)
    monkeypatch.setattr(_owner.ToolBridge, "stop", stopping)
    population = _remote(engine="remote_toys:stub_engine", stop_timeout_s=5.0)
    try:
        with pytest.raises(TimeoutError):
            local_campaign(ToolToy(2), tmp_path, populations=1, population=population, timeout_s=2.0)
    finally:
        gate.set()
    assert events[:2] == ["agents stopped", "bridge closed"], events
    assert stats["active"] == 0 and stats["task_calls"] >= 1  # a task call held when the run was cancelled
    with socket.socket() as s, pytest.raises(OSError):
        s.settimeout(1.0)
        s.connect(("127.0.0.1", ports[0]))


def test_an_agent_with_tools_needs_the_tool_runtime_and_the_bridge(tmp_path, monkeypatch):
    from autonmi.agent import ToolAgent
    from autonmi.remote import RemoteSide

    async def main():
        service = AgentService(RemoteAgents(engine=ECHO), tmp_path)
        await service.start()
        try:
            agent = ToolAgent(system_prompt="Echo.", tools=[lambda: None])
            with pytest.raises(ValueError, match="tool runtime"):
                RemoteSide(service, RemoteAgents(engine=ECHO), agent, 0, None, None)
            from flowgentic.tools import ToolRuntime

            from autonmi.conformance.toy import LOOKUP

            looks_up = ToolAgent(system_prompt="Echo.", tools=[LOOKUP])
            with pytest.raises(ValueError, match="tool service"):  # the bridge's own refusal
                RemoteSide(service, RemoteAgents(engine=ECHO), looks_up, 0, None, ToolRuntime())
            monkeypatch.delattr(_owner, "ToolBridge")
            with pytest.raises(ImportError, match="tool bridge"):
                RemoteSide(service, RemoteAgents(engine=ECHO), agent, 0, None, runtime=object())
        finally:
            await service.stop()

    asyncio.run(main())


# --- what remote-side populations refuse -------------------------------------------------------------


@pytest.mark.parametrize(
    "settings, refused",
    [
        ({"population": _dragon(), "runtime": "dragon"}, NotImplementedError),
        ({"population": _remote(), "runtime": "dragon"}, NotImplementedError),
        ({"population": _remote(), "simulation_gpus": [0]}, ValueError),
        ({"population": _remote(pipeline=("a", "b")), "populations": 3}, ValueError),
        ({"population": _remote(max_history_messages=3)}, ValueError),
        ({"population": _remote(start_timeout_s=10.0)}, ValueError),
        ({"population": _remote(pipelines=(Pipeline("default", model={"model_name": "m"}),))}, ValueError),
        ({"population": _remote(pipelines=(Pipeline("default", hardware={"num_gpus": 1}),))}, ValueError),
        (
            {"population": _remote(pipelines=(Pipeline("default", chat_template_kwargs={"enable_thinking": False}),))},
            ValueError,
        ),
        ({"population": _remote(batch={"num_nodes": 1})}, ValueError),
        (
            {"population": PopulationConfig(backend="dragon", remote=RemoteAgents(engine=ECHO))},
            ValueError,
        ),
    ],
    ids=[
        "dragon-engine-on-dragon-runtime",
        "dragon-runtime",
        "simulation-gpus",
        "pipelines-per-population",
        "max-history",
        "start-timeout",
        "pipeline-model",
        "pipeline-hardware",
        "pipeline-chat-template-kwargs",
        "batch",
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
        ({"turn_timeout_s": float("inf")}, "finite"),
        ({"start_timeout_s": True}, "positive"),
        ({"start_timeout_s": float("nan")}, "finite"),
        ({"stop_timeout_s": -1}, "zero or more"),
        ({"stop_timeout_s": "5"}, "zero or more"),
        ({"stop_timeout_s": float("inf")}, "finite"),
        ({"max_history_messages": 0}, "at least 1"),
        *(
            ({"bridge_host": host}, "bridge_host")
            for host in ("", "0.0.0.0", "0", "0.0", "000.000.000.000", "::", "[::]", "::0", "0:0:0:0:0:0:0:0")
        ),
        ({"bridge_host": " 127.0.0.1"}, "bridge_host"),
        ({"bridge_host": "127.0.0.1\n"}, "bridge_host"),
        ({"bridge_host": None}, "bridge_host"),
        ({"engine": "dragon"}, "give pipelines"),
        ({"engine": "dragon", "pipelines": (Pipeline("default"),)}, "model_name"),
        ({"engine": "dragon", "pipelines": PIPELINES[:1], "pipeline": "a", "stop_timeout_s": 0}, "more than zero"),
        *(
            ({"bridge_host": host}, "bridge_host")
            for host in ("0.0.0.0:8080", "[::]:80", "127.0.0.1 x", "[127.0.0.1]", "localhost:80", "[::1", "node]")
        ),
    ],
)
def test_remote_agents_refuse_settings_that_cannot_hold(settings, match):
    with pytest.raises(ValueError, match=match):
        RemoteAgents(**{"engine": ECHO, **settings})


@pytest.mark.parametrize(
    "settings, match",
    [
        ({"name": ""}, "non-empty"),
        ({"name": "a", "model": {"model_name": "m", "hf_token": "x"}}, "HF_TOKEN"),
        ({"name": "a", "model": "Qwen/Qwen3-8B"}, "model as a dict"),
        ({"name": "a", "model": {"model_name": "m"}, "hardware": None}, "hardware as a dict"),
        ({"name": "a", "chat_template_kwargs": [("enable_thinking", False)]}, "chat_template_kwargs as a dict"),
    ],
)
def test_a_pipeline_refuses_no_name_settings_not_in_a_dict_and_a_token(settings, match):
    with pytest.raises(ValueError, match=match):
        Pipeline(**settings)


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "::1", "[::1]", "fe80::1%lo0", "10.1.2.3", "localhost", "node-0.cluster"]
)
def test_bridge_host_takes_one_address_or_name(host):
    assert RemoteAgents(engine=ECHO, bridge_host=host).bridge_host == host


@pytest.mark.parametrize(
    "found, refused",
    [
        ([("127.0.0.1", 0)], None),
        ([("10.0.0.5", 0), ("0.0.0.0", 0)], "resolves to every address"),
        ([("::", 0, 0, 0)], "resolves to every address"),
        (OSError("no such name"), "does not resolve"),
        (UnicodeError("label empty or too long"), "bridge_host 'node-0.cluster' does not resolve: label empty"),
    ],
    ids=["an-address", "every-address-among-them", "every-ipv6-address", "no-such-name", "a-name-idna-refuses"],
)
def test_a_campaign_resolves_a_bridge_host_name_before_it_starts(tmp_path, monkeypatch, found, refused):
    import socket

    from autonmi import CampaignConfig
    from autonmi.remote import check_campaign

    def getaddrinfo(host, port, *args, **kwargs):
        assert host == "node-0.cluster"
        if isinstance(found, Exception):
            raise found
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", address) for address in found]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    remote = RemoteAgents(engine=ECHO, bridge_host="node-0.cluster")
    config = CampaignConfig(run_dir=str(tmp_path), telemetry=None, population=PopulationConfig(remote=remote))
    if refused is None:
        check_campaign(remote, config)
    else:
        with pytest.raises(ValueError, match=refused):
            check_campaign(remote, config)


def test_an_address_needs_no_lookup(tmp_path, monkeypatch):
    import socket

    from autonmi import CampaignConfig
    from autonmi.remote import check_campaign

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail("looked up an address"))
    for host in ("127.0.0.1", "::1", "[::1]"):
        remote = RemoteAgents(engine=ECHO, bridge_host=host)
        check_campaign(
            remote, CampaignConfig(run_dir=str(tmp_path), telemetry=None, population=PopulationConfig(remote=remote))
        )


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


def test_a_remote_side_population_refuses_scripted_agents(tmp_path):
    from autonmi.conformance.toy import Toy
    from autonmi.population import run_population
    from autonmi.store import forget_store, open_store

    definition = Toy(2)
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
        with pytest.raises(TypeError):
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
    assert service.session is None and service.backends == []


@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
@pytest.mark.parametrize("fails", [False, True], ids=["shuts-down", "shutdown-fails"])
@pytest.mark.parametrize("awaited", [False, True], ids=["given", "awaited"])
def test_what_an_engine_factory_gives_that_is_no_agent_backend_is_shut_down(
    tmp_path, monkeypatch, caplog, sync, fails, awaited
):
    """The factory may have started it, and nothing else would stop it: it is shut down, then refused."""
    given = remote_toys.Started(sync=sync, fails=fails)

    async def made():
        return given

    monkeypatch.setattr(remote_toys, "not_an_engine", made if awaited else lambda: given)
    service = AgentService(RemoteAgents(engine="remote_toys:not_an_engine"), tmp_path)
    with caplog.at_level(logging.ERROR, logger="autonmi.remote"), pytest.raises(TypeError, match="not an AgentBackend"):
        asyncio.run(service.start())
    assert given.shutdowns == 1
    assert service.session is None and service.backends == []
    assert ("Started did not shut down once refused" in caplog.text) == fails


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
            side = RemoteSide(
                service, RemoteAgents(engine=ECHO), ToolAgent(system_prompt="Echo.", tools=[]), 0, None, None
            )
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
    assert found == {
        "remote_agents_stopped": True,
        "remote_turns_reported_once": False,
        "remote_usage_complete": True,
        "remote_tools_served": True,
    }


def test_the_service_stops_once(tmp_path):
    async def main():
        service = AgentService(RemoteAgents(engine=ECHO), tmp_path)
        await service.start()
        await service.stop()
        await service.stop()

    asyncio.run(main())
    assert json.loads((tmp_path / "service.json").read_text())["agents"] == {}


# --- Dragon's engine --------------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["dragon", "dragon-batch"])
def test_dragon_s_engine_starts_a_batch_runtime_a_pipeline_each_and_the_agents(
    local_campaign, tmp_path, fake_dragon, monkeypatch, engine
):
    """On a stand-in for RHAPSODY's Dragon backends: what the campaign starts, with what, the specs'
    Dragon options, and the order of the stops. Both engines start the same pieces with the same
    settings; `"dragon-batch"` starts RHAPSODY's `DragonBatchAgentBackend` for the agents."""
    from rhapsody.backends.agents.dragon import DragonAgentOptions

    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    fake = fake_dragon()
    population = _dragon(
        engine=engine,
        batch={"num_nodes": 1, "workers_per_node": 4},
        max_history_messages=6,
        start_timeout_s=120.0,
        stop_timeout_s=5.0,
    )
    campaign = local_campaign(Echoes(4, nudge=("a1",)), tmp_path, check=True, populations=2, population=population)
    assert all(c.ok for c in campaign.checks), [c for c in campaign.checks if not c.ok]
    rows = _rows(campaign)
    assert {a: r["pipeline"] for a, r in rows.items()} == {"a0": "a", "a1": "a", "a2": "b", "a3": "b"}
    assert rows["a1"]["answers"] == ["a1 re: task 1", "a1 re: Report now."] and rows["a1"]["turns"] == 2

    batch, pa, pb, agents = fake.made
    batch_class = fake.ns.DragonBatchAgentBackend
    assert isinstance(agents, batch_class) == (engine == "dragon-batch")
    # RHAPSODY's own class takes what the campaign passes the fake
    module, name = {
        "dragon": ("dragon", "DragonAgentBackend"),
        "dragon-batch": ("dragon_batch", "DragonBatchAgentBackend"),
    }[engine]
    real = getattr(importlib.import_module(f"rhapsody.backends.agents.{module}"), name)
    inspect.signature(real).bind("agents", **agents.kwargs)
    assert batch.name == "batch" and batch.batch_kwargs == {"num_nodes": 1, "workers_per_node": 4}
    assert pa.name == "pipeline-a" and pa.use_service is False and pa.hardware is None
    assert vars(pa.model) == {
        "model_name": "model-a",
        "use_async_streaming": True,
        "tp_size": 1,
        "hf_token": "hf-secret",
    }
    assert vars(pa.batching) == {"enabled": False}  # async streaming, which cancels a call a timeout ends
    assert vars(pb.batching) == {"enabled": True, "batch_type": "dynamic"} and vars(pb.hardware) == {"num_gpus": 1}
    assert agents.name == "agents" and agents.kwargs == {
        "execution_backend": batch,
        "inference_backend": pa,
        "io_bound": True,
        "start_timeout": 120.0,
        "stop_timeout": 5.0,
    }
    options = {s.agent_id: s.options for s in fake.specs}
    assert options["a0"] is options["a1"]  # one per pipeline, which its agents share
    assert options["a0"] == DragonAgentOptions(
        inference_queues={"node-0": "queue of pipeline-a"}, pipeline="a", max_history_messages=6
    )
    assert options["a2"] == DragonAgentOptions(
        inference_queues={"node-0": "queue of pipeline-b"}, pipeline="b", max_history_messages=6
    )
    assert fake.shutdowns[:4] == ["agents", "pipeline-a", "pipeline-b", "batch"]  # the agents first, the Batch last
    service = json.loads((campaign.run_dir / "remote" / "service.json").read_text())
    assert service == {
        "engine": engine,
        "backend": "agents",
        "hosts": ["node-0"],
        "pipelines": ["a", "b"],
        "agents": {"STOPPED": 4},
    }
    models = [{"model_name": "model-a"}, {"model_name": "model-b", "use_async_streaming": False}]
    assert [p.model for p in PIPELINES] == models  # the start took a copy of each
    for path in campaign.run_dir.rglob("*"):  # the token is in no file of the run
        assert not path.is_file() or b"hf-secret" not in path.read_bytes(), path


def test_a_pipeline_s_chat_template_kwargs_go_into_its_agents_dragon_options(tmp_path, fake_dragon):
    fake_dragon(chat_template_kwargs=("options", "spec"))
    off = {"enable_thinking": False}
    a = Pipeline("a", {"model_name": "model-a"}, chat_template_kwargs=off)
    service = AgentService(_dragon(pipelines=(a, PIPELINES[1])).remote, tmp_path)

    async def main():
        await service.start()
        try:
            return service.options("a"), service.options("b")
        finally:
            await service.stop()

    options_a, options_b = asyncio.run(main())
    assert options_a.chat_template_kwargs == off and options_a.chat_template_kwargs is not off  # a copy
    assert options_b.chat_template_kwargs is None  # none given: none passed, as a RHAPSODY without the field needs


@pytest.mark.parametrize(
    ("parts", "lacking"),
    [
        (("options", "spec"), None),
        (("spec",), "RHAPSODY's DragonAgentOptions do not"),
        (("options",), "Dragon's AgentSpec do not"),
        ((), "RHAPSODY's DragonAgentOptions and Dragon's AgentSpec do not"),
    ],
)
def test_chat_template_kwargs_need_a_dragon_and_a_rhapsody_that_take_them(tmp_path, fake_dragon, parts, lacking):
    from autonmi import Campaign, CampaignConfig

    @dataclasses.dataclass(frozen=True)
    class Options:  # RHAPSODY's Dragon agent options before they took chat_template_kwargs
        inference_queues: dict | None = None
        pipeline: str = "default"
        max_history_messages: int | None = None

    fake = fake_dragon(chat_template_kwargs=parts)
    if "options" not in parts:
        fake.ns.DragonAgentOptions = Options
    a = Pipeline("a", {"model_name": "m"}, chat_template_kwargs={"enable_thinking": False})
    population = _dragon(pipelines=(a,), pipeline="a")
    config = CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, populations=2, population=population)
    if lacking is None:
        Campaign(None, Echoes(2), config)  # both take them: the campaign is made
        return
    with pytest.raises(ImportError, match=rf"pipelines \['a'\] give chat_template_kwargs, which {lacking} take"):
        Campaign(None, Echoes(2), config)
    assert not (tmp_path / "run").exists()
    b = Pipeline("a", {"model_name": "m"})  # none given: nothing to take, the campaign is made
    Campaign(None, Echoes(2), dataclasses.replace(config, population=_dragon(pipelines=(b,), pipeline="a")))


def _node_local_remote(engine="dragon-batch", **changes):
    settings = {
        "engine": engine,
        "pipelines": (
            Pipeline("a", {"model_name": "same-model"}, {"num_nodes": 1, "node_offset": 1}),
            Pipeline("b", {"model_name": "same-model"}, {"num_nodes": 1, "node_offset": 0}),
        ),
        "pipeline": ("a", "b"),
        "batch": {"num_nodes": 2},
        "bridge_host": "10.1.0.1",
        "node_local_inference": True,
    }
    settings.update(changes)
    return RemoteAgents(**settings)


@pytest.mark.parametrize("engine", ["dragon", "dragon-batch"])
def test_node_local_inference_routes_by_host_and_places_each_queue(tmp_path, fake_dragon, monkeypatch, engine):
    from types import SimpleNamespace

    fake = fake_dragon(hosts=("node-a", "node-z"))
    original = fake.ns.DragonVllmInferenceBackend

    class PlacedPipeline(original):
        def __init__(self, *args, input_queue_host=None, **kwargs):
            self.input_queue_host = input_queue_host
            super().__init__(*args, **kwargs)

        @staticmethod
        def allocation_hosts():
            return ("node-z", "node-a")

    monkeypatch.setattr(fake.ns, "DragonVllmInferenceBackend", PlacedPipeline)
    monkeypatch.setattr(fake.ns, "HardwareConfig", SimpleNamespace)
    # Allocation/node_offset order deliberately differs from sorted agent hosts.

    async def life():
        service = AgentService(_node_local_remote(engine), tmp_path)
        await service.start()
        try:
            assert service.pipeline_hosts == {"a": "node-a", "b": "node-z"}
            queues = {"node-a": "queue of pipeline-a", "node-z": "queue of pipeline-b"}
            assert service.options("a").inference_queues == queues
            assert service.options("b").inference_queues is service.options("a").inference_queues
            assert service.options("a").pipeline == service.options("b").pipeline == "autonmi-node-local"
            pipelines = [b for b in fake.made if b.name.startswith("pipeline-")]
            assert [p.input_queue_host for p in pipelines] == ["node-a", "node-z"]
        finally:
            await service.stop()

    asyncio.run(life())
    record = json.loads((tmp_path / "service.json").read_text())
    assert record["node_local_inference"] is True
    assert record["pipeline_hosts"] == {"a": "node-a", "b": "node-z"}


@pytest.mark.parametrize(
    "changes",
    [
        {"node_local_inference": "yes"},
        {"engine": ECHO},
        {"batch": {"num_nodes": 1}},
        {"pipelines": (Pipeline("a", {"model_name": "same-model"}, {"num_nodes": 2, "node_offset": 0}),)},
        {
            "pipelines": (
                Pipeline("a", {"model_name": "one"}, {"num_nodes": 1, "node_offset": 1}),
                Pipeline("b", {"model_name": "two"}, {"num_nodes": 1, "node_offset": 0}),
            )
        },
        {
            "pipelines": (
                Pipeline("a", {"model_name": "same"}, {"num_nodes": 1, "node_offset": 0}),
                Pipeline("b", {"model_name": "same"}, {"num_nodes": 1, "node_offset": 0}),
            )
        },
    ],
)
def test_node_local_inference_refuses_ambiguous_placement_or_models(changes):
    with pytest.raises(ValueError, match="node_local_inference"):
        _node_local_remote(**changes)


def test_node_local_inference_requires_backend_queue_policy_support(tmp_path, fake_dragon):
    fake = fake_dragon()
    with pytest.raises(ImportError, match="input_queue_host"):
        asyncio.run(AgentService(_node_local_remote(), tmp_path).start())
    assert fake.shutdowns == ["batch"]


@pytest.mark.parametrize("engine", ["dragon", "dragon-batch"])
def test_pipeline_starts_overlap_and_agents_wait_for_every_pipeline(tmp_path, fake_dragon, monkeypatch, engine):
    """Both starts must enter before either can finish; keep configured pipeline order."""
    fake = fake_dragon()
    original = fake.ns.DragonVllmInferenceBackend
    entered, finished = [], []

    async def life():
        both_entered = asyncio.Event()
        b_finished = asyncio.Event()

        class ConcurrentPipeline(original):
            async def _init(self):
                entered.append(self.name)
                if len(entered) == 2:
                    both_entered.set()
                await both_entered.wait()
                if self.name == "pipeline-a":
                    await b_finished.wait()
                result = await super()._init()
                finished.append(self.name)
                if self.name == "pipeline-b":
                    b_finished.set()
                return result

        original_agents = getattr(
            fake.ns, "DragonBatchAgentBackend" if engine == "dragon-batch" else "DragonAgentBackend"
        )

        class AgentsAfterPipelines(original_agents):
            def __init__(self, *args, **kwargs):
                assert finished == ["pipeline-b", "pipeline-a"]
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(fake.ns, "DragonVllmInferenceBackend", ConcurrentPipeline)
        monkeypatch.setattr(
            fake.ns,
            "DragonBatchAgentBackend" if engine == "dragon-batch" else "DragonAgentBackend",
            AgentsAfterPipelines,
        )
        service = AgentService(_dragon(engine=engine).remote, tmp_path)
        await asyncio.wait_for(service.start(), timeout=2)
        try:
            assert [b.name for b in service.backends] == ["agents", "pipeline-a", "pipeline-b", "batch"]
            assert service.options("a").inference_queues == {"node-0": "queue of pipeline-a"}
            assert service.options("b").inference_queues == {"node-0": "queue of pipeline-b"}
        finally:
            await service.stop()

    asyncio.run(life())
    assert entered == ["pipeline-a", "pipeline-b"]


@pytest.mark.parametrize("finishes_on_cancel", [False, True])
def test_failed_pipeline_start_settles_siblings_before_shutting_down_batch(
    tmp_path, fake_dragon, monkeypatch, finishes_on_cancel
):
    """A sibling that finishes during cancellation must also be cleaned up."""
    fake = fake_dragon()
    original = fake.ns.DragonVllmInferenceBackend
    cancelled = []

    async def life():
        c_entered = asyncio.Event()
        never = asyncio.Event()

        class FailingPipeline(original):
            async def _init(self):
                if self.name == "pipeline-b":
                    await c_entered.wait()
                    raise RuntimeError("pipeline-b did not start")
                if self.name == "pipeline-c":
                    c_entered.set()
                    try:
                        await never.wait()
                    except asyncio.CancelledError:
                        cancelled.append(self.name)
                        if not finishes_on_cancel:
                            raise
                return await super()._init()

        monkeypatch.setattr(fake.ns, "DragonVllmInferenceBackend", FailingPipeline)
        remote = _dragon(pipelines=(*PIPELINES, Pipeline("c", {"model_name": "model-c"}))).remote
        service = AgentService(remote, tmp_path)
        with pytest.raises(RuntimeError, match="pipeline-b did not start"):
            await asyncio.wait_for(service.start(), timeout=2)
        assert cancelled == ["pipeline-c"]
        expected = ["pipeline-c", "pipeline-a", "batch"] if finishes_on_cancel else ["pipeline-a", "batch"]
        assert fake.shutdowns == expected
        assert not any(b.name == "agents" for b in fake.made)
        assert service.session is None

    asyncio.run(life())


def test_cancelled_service_start_settles_pipeline_starts_and_shuts_down_batch(tmp_path, fake_dragon, monkeypatch):
    fake = fake_dragon()
    original = fake.ns.DragonVllmInferenceBackend
    cancelled = []

    async def life():
        b_entered = asyncio.Event()
        never = asyncio.Event()

        class WaitingPipeline(original):
            async def _init(self):
                if self.name == "pipeline-b":
                    b_entered.set()
                    try:
                        await never.wait()
                    finally:
                        cancelled.append(self.name)
                return await super()._init()

        monkeypatch.setattr(fake.ns, "DragonVllmInferenceBackend", WaitingPipeline)
        service = AgentService(_dragon().remote, tmp_path)
        start = asyncio.create_task(service.start())
        await asyncio.wait_for(b_entered.wait(), timeout=2)
        start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start
        assert cancelled == ["pipeline-b"]
        assert fake.shutdowns == ["pipeline-a", "batch"]
        assert service.session is None

    asyncio.run(life())


def test_a_dragon_start_that_fails_shuts_down_what_started(tmp_path, fake_dragon):
    fake = fake_dragon(fail_pipeline="b")
    service = AgentService(_dragon().remote, tmp_path)
    with pytest.raises(RuntimeError, match="pipeline-b did not start"):
        asyncio.run(service.start())
    assert fake.shutdowns == ["pipeline-a", "batch"] and service.session is None


def test_a_dragon_start_whose_shutdowns_are_cancelled_raises_the_cancellation(tmp_path, fake_dragon):
    fake = fake_dragon(fail_pipeline="b", cancel_shutdown=("pipeline-a",))
    service = AgentService(_dragon().remote, tmp_path)
    with pytest.raises(asyncio.CancelledError) as raised:
        asyncio.run(service.start())
    assert isinstance(raised.value.__cause__, RuntimeError)  # from what the start raised
    assert fake.shutdowns == ["pipeline-a", "batch"] and service.session is None


@pytest.mark.parametrize("engine", ["dragon", ECHO])
def test_a_session_that_cannot_be_made_shuts_down_every_backend(tmp_path, fake_dragon, monkeypatch, engine):
    import rhapsody.api.session
    from rhapsody.testing.echo_agent import EchoAgentBackend

    def refuse(*args, **kwargs):
        raise OSError("no session")

    echoes_shut = []

    async def shutdown(self):
        echoes_shut.append(self)

    fake = fake_dragon()
    monkeypatch.setattr(rhapsody.api.session, "Session", refuse)
    monkeypatch.setattr(EchoAgentBackend, "shutdown", shutdown)
    remote = _dragon().remote if engine == "dragon" else RemoteAgents(engine=ECHO)
    service = AgentService(remote, tmp_path)
    with pytest.raises(OSError, match="no session"):
        asyncio.run(service.start())
    assert service.session is None and service.backends == []
    if engine == "dragon":
        assert fake.shutdowns == ["agents", "pipeline-a", "pipeline-b", "batch"]
    else:
        assert len(echoes_shut) == 1


def test_dragon_s_stop_goes_past_a_cancelled_shutdown_and_raises_the_cancellation(tmp_path, fake_dragon):
    fake = fake_dragon(cancel_shutdown=("agents",), fail_shutdown=("pipeline-b",))
    service = AgentService(_dragon().remote, tmp_path)

    async def main():
        await service.start()
        with pytest.raises(asyncio.CancelledError):
            await service.stop()
        await service.stop()  # does nothing

    asyncio.run(main())
    assert fake.shutdowns[:4] == ["agents", "pipeline-a", "pipeline-b", "batch"]
    error = json.loads((tmp_path / "service.json").read_text())["stop_error"]
    assert "CancelledError" in error and "pipeline-b did not shut down" in error


def test_dragon_s_stop_goes_past_a_backend_that_fails(tmp_path, fake_dragon):
    fake = fake_dragon(fail_shutdown=("pipeline-a",))
    service = AgentService(_dragon().remote, tmp_path)

    async def main():
        await service.start()
        with pytest.raises(RuntimeError, match="pipeline-a did not shut down"):
            await service.stop()

    asyncio.run(main())
    assert fake.shutdowns[:4] == ["agents", "pipeline-a", "pipeline-b", "batch"]
    assert "pipeline-a did not shut down" in json.loads((tmp_path / "service.json").read_text())["stop_error"]


def test_tools_on_several_hosts_need_a_bridge_host_they_reach(tmp_path, fake_dragon):
    from flowgentic.tools import ToolRuntime

    from autonmi.agent import ToolAgent

    def ping() -> str:
        """Answer pong."""
        return "pong"

    fake_dragon(hosts=("node-0", "node-1"))
    remote = _dragon().remote
    agent = ToolAgent(system_prompt="Ping.", tools=[ping])

    async def main():
        service = AgentService(remote, tmp_path)
        await service.start()
        try:
            for host in ("127.0.0.1", "localhost", "::1", "127.1", "2130706433", "localhost.", "ip6-localhost"):
                with pytest.raises(ValueError, match="cannot reach bridge_host"):
                    RemoteSide(service, dataclasses.replace(remote, bridge_host=host), agent, 0, None, ToolRuntime())
            side = RemoteSide(
                service, dataclasses.replace(remote, bridge_host="10.1.2.3"), agent, 0, None, ToolRuntime()
            )
            assert side.bridge is not None
            RemoteSide(
                service, remote, ToolAgent(system_prompt="Echo.", tools=[]), 0, None, None
            )  # no tools, no bridge
        finally:
            await service.stop()

    asyncio.run(main())


@pytest.mark.parametrize("engine", ["dragon", "dragon-batch"])
def test_native_registry_bypasses_bridge_and_keeps_context(tmp_path, fake_dragon, engine, monkeypatch):
    import flowgentic.remote

    from autonmi.agent import ToolAgent

    fake_dragon()
    remote = _dragon(
        engine=engine, native_tools="native_fixture:registry", native_tool_context={"store": "example"}
    ).remote
    monkeypatch.setattr(flowgentic.remote, "ToolBridge", lambda *a, **k: pytest.fail("native mode created a bridge"))

    async def main():
        service = AgentService(remote, tmp_path)
        await service.start()
        try:
            side = RemoteSide(service, remote, ToolAgent(system_prompt="Native", tools=[]), 0, None, None)
            spec = side.spec(SimpleNamespace(id="a0"))
            assert spec.tools == "native_fixture:registry"
            assert spec.mcp_servers == []
            assert spec.options.tool_context == {"store": "example"}
            assert service.options(side.pipeline).tool_context is None
            assert side.bridge is None
            assert side.stats()["native_tools"] == remote.native_tools

            def ping():
                return "pong"

            for agent in [
                ToolAgent(system_prompt="Mixed", tools=[ping]),
                ToolAgent(system_prompt="Callback", tools=[], on_task=ping),
            ]:
                with pytest.raises(ValueError, match="cannot combine"):
                    RemoteSide(service, remote, agent, 0, None, None)
        finally:
            await service.stop()

    asyncio.run(main())


@pytest.mark.parametrize(
    "settings,match",
    [
        ({"native_tools": "not-a-reference"}, "native_tools"),
        ({"native_tool_context": {"x": 1}}, "requires native_tools"),
        ({"native_tools": "native_fixture:registry", "native_tool_context": []}, "dictionary"),
    ],
)
def test_native_registry_configuration_errors(settings, match):
    with pytest.raises(ValueError, match=match):
        _dragon(**settings)


def test_native_registry_requires_dragon_engine():
    with pytest.raises(ValueError, match="requires a Dragon engine"):
        RemoteAgents(engine="remote_toys:held_echo", native_tools="native_fixture:registry")


def _dragon_tool_spec(tmp_path, turn_timeout_s):
    """The spec of agent `a0`, with a tool, on Dragon's engine (a `fake_dragon`)."""
    from flowgentic.tools import ToolRuntime

    from autonmi.agent import ToolAgent

    def ping() -> str:
        """Answer pong."""
        return "pong"

    remote = _dragon(turn_timeout_s=turn_timeout_s).remote

    async def main():
        service = AgentService(remote, tmp_path)
        await service.start()
        try:
            agent = ToolAgent(system_prompt="Ping.", tools=[ping])
            side = RemoteSide(service, remote, agent, 0, None, ToolRuntime())
            async with side.bridge:
                return side.spec(SimpleNamespace(id="a0"))
        finally:
            await service.stop()

    return asyncio.run(main())


@pytest.mark.parametrize("turn_timeout_s, timeout", [(60.0, 60.0), (None, BRIDGE_TIMEOUT)])
def test_under_dragon_the_bridge_s_server_waits_as_long_as_a_turn(tmp_path, fake_dragon, turn_timeout_s, timeout):
    """The bridge's server has the turn's timeout; without one, the bridge's default."""
    fake = fake_dragon()
    spec = _dragon_tool_spec(tmp_path, turn_timeout_s)
    (server,) = spec.mcp_servers
    assert server.alias == "app" and server.timeout == timeout and spec.turn_timeout == turn_timeout_s
    assert spec.options == fake.ns.DragonAgentOptions(
        inference_queues={"node-0": "queue of pipeline-a"}, pipeline="a", max_history_messages=None
    )


@pytest.mark.parametrize("turn_timeout_s, timeout", [(60.0, 60.0), (None, BRIDGE_TIMEOUT)])
def test_rhapsody_and_dragon_carry_the_timeout_to_dragon_s_mcp_client(tmp_path, fake_dragon, turn_timeout_s, timeout):
    """RHAPSODY's backend makes Dragon's spec from AUTONMI's, and Dragon's runtime makes each agent's MCP
    client from it (`_default_mcp_factory`): the client gets the spec's timeout."""
    pytest.importorskip("dragon.ai.agent.batch", reason="needs Dragon's agent package (dragon.ai.agent.batch)")
    pytest.importorskip("fastmcp", reason="needs fastmcp, Dragon's MCP client")
    from dragon.ai.agent.batch.runtime import _default_mcp_factory
    from rhapsody.backends.agents.dragon import DragonAgentBackend

    fake = fake_dragon()
    spec = _dragon_tool_spec(tmp_path, turn_timeout_s)
    backend = SimpleNamespace(_hosts=fake.hosts, _default_queues=None)  # what the conversion reads of the backend
    dragon_spec = DragonAgentBackend._to_dragon_spec(backend, spec)  # pyright: ignore[reportArgumentType]
    (server,) = dragon_spec.mcp_servers
    assert _default_mcp_factory(server).timeout == timeout
    assert dragon_spec.pipeline == "a" and dragon_spec.inference_queues == {"node-0": "queue of pipeline-a"}


@pytest.mark.parametrize("real", [False, True], ids=["a-stand-in", "dragon-s-own"])
@pytest.mark.parametrize(
    "pipeline, match",
    [
        (Pipeline("a", {"model_name": "m", "no_such_field": 1}), "no_such_field"),
        (Pipeline("a", {"model_name": "m"}, {"gpus": 1}), "gpus"),
    ],
)
def test_dragon_s_configs_refuse_fields_they_do_not_have(tmp_path, fake_dragon, real, pipeline, match):
    from autonmi import Campaign, CampaignConfig

    if real:
        pytest.importorskip("dragon.ai.agent.batch", reason="needs Dragon's agent package (dragon.ai.agent.batch)")
        pytest.importorskip("dragon.ai.inference.config", reason="needs Dragon's inference package")
    else:
        fake_dragon()
    population = _dragon(pipelines=(pipeline,), pipeline="a")
    config = CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, populations=2, population=population)
    with pytest.raises(ValueError, match=match):
        Campaign(None, Echoes(2), config)
    assert not (tmp_path / "run").exists()


def test_dragon_s_engine_needs_dragon_s_agent_package(tmp_path):
    from autonmi import Campaign, CampaignConfig
    from autonmi.remote import _dragon as dragon_backends

    try:
        if dragon_backends().DragonAgentBackend.is_available():
            pytest.skip("Dragon's agent package is installed")
    except ImportError:
        pass  # RHAPSODY's Dragon backends cannot import either
    config = CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, populations=2, population=_dragon())
    with pytest.raises(ImportError, match=r"dragon\.ai\.agent\.batch|install aiohttp, not RHAPSODY's ai"):
        Campaign(None, Echoes(2), config)
    assert not (tmp_path / "run").exists()


def test_engine_dragon_batch_needs_a_rhapsody_with_its_backend(tmp_path, fake_dragon):
    from autonmi import Campaign, CampaignConfig

    fake_dragon(batch_backend=False)
    population = _dragon(engine="dragon-batch")
    config = CampaignConfig(run_dir=str(tmp_path / "run"), telemetry=None, populations=2, population=population)
    with pytest.raises(ImportError, match="DragonBatchAgentBackend"):
        Campaign(None, Echoes(2), config)
    assert not (tmp_path / "run").exists()
    # engine "dragon" still runs on such a RHAPSODY
    Campaign(None, Echoes(2), dataclasses.replace(config, run_dir=str(tmp_path / "run-dragon"), population=_dragon()))


@pytest.mark.parametrize("short_timeout", [False, True], ids=["the-spec-s-timeout", "a-shorter-timeout"])
def test_dragon_s_mcp_client_waits_as_long_as_a_turn_for_a_tool_call(local_campaign, tmp_path, short_timeout):
    """Dragon's MCP client waits its server's `timeout` for every request, a tool call included: with
    the spec's (`turn_timeout_s`) a call longer than 5 s ends; with a timeout of 5 s, it fails."""
    pytest.importorskip("dragon.ai.agent.tools.mcp_tool", reason="needs Dragon's agent package (dragon.ai.agent)")
    pytest.importorskip("fastmcp", reason="needs fastmcp, Dragon's MCP client")
    engine = "remote_toys:dragon_client_engine" + ("_short" if short_timeout else "")
    campaign = local_campaign(remote_toys.Naps(1), tmp_path, population=_remote(engine=engine, turn_timeout_s=60.0))
    row = _rows(campaign)["a0"]
    if short_timeout:
        assert row["status"] == "failed" and row["turns_failed"] == 1, row
        assert "'tools/call' timed out" in row["error"], row
    else:
        assert row["status"] == "done" and json.loads(row["answer"]) == {"slept": remote_toys.NAP_S}, row


@pytest.mark.dragon
@pytest.mark.parametrize("engine", ["dragon", "dragon-batch"])
def test_under_dragon_remote_side_agents_run_on_dragon_s_engine(dragon_report, monkeypatch, engine):
    """Dragon's agents in a Batch runtime, on one node, with two of RHAPSODY's fake inference pipelines in
    place of vLLM, one per population: every agent's turns end once, each pipeline answers its own
    agents' calls, and nothing is left on the node. Under `"dragon"` the usage adds up with the
    pipelines'; under `"dragon-batch"`, which reports no token counts, the rows count the calls from
    the turns' messages."""
    pytest.importorskip("dragon.ai.agent.batch", reason="needs Dragon's agent package (dragon.ai.agent.batch)")
    if engine == "dragon-batch":
        pytest.importorskip("rhapsody.backends.agents.dragon_batch", reason="needs RHAPSODY's DragonBatchAgentBackend")
    fakes = os.environ.get("AUTONMI_RHAPSODY_FAKES", "")
    if not (Path(fakes) / "fake_agent_pipeline.py").is_file():
        pytest.skip(
            "needs RHAPSODY's fake inference pipeline: set AUTONMI_RHAPSODY_FAKES to RHAPSODY's tests/integration"
        )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([fakes, os.environ.get("PYTHONPATH", "")]))
    report = dragon_report("dragon_agents.py", "echoes", engine)
    assert all(c["ok"] for c in report["checks"]), [c for c in report["checks"] if not c["ok"]]
    rows = {r["agent_id"]: r for r in report["rows"]}
    per_call = report["per_call"]
    for i in range(8):
        r = rows[f"a{i}"]
        answers = [f"answer:task {i}|users=1"]
        if f"a{i}" in report["nudged"]:
            answers.append("answer:Report now.|users=2")
        assert r["status"] == "done" and r["answers"] == answers, r
        calls = len(answers)  # one model call a turn, its one assistant message
        assert (r["turns"], r["turns_failed"], r["model_calls"], r["usage_partial"]) == (calls, 0, calls, 0), r
        if engine == "dragon":
            assert r["output_tokens"] == per_call["output"] * calls
            assert r["cached_prompt_tokens"] == per_call["cached"] * calls
        else:  # none reported
            assert (r["prompt_tokens"], r["output_tokens"], r["cached_prompt_tokens"]) == (0, 0, 0), r
    assert {a: r["pipeline"] for a, r in rows.items()} == {f"a{i}": "a" if i < 4 else "b" for i in range(8)}
    usage = ("prompt_tokens", "output_tokens", "cached_prompt_tokens")
    assert sorted(report["pipelines"]) == ["a", "b"]
    for name, pipeline in report["pipelines"].items():  # each pipeline answered its own agents' calls, and no others
        mine = [r for r in rows.values() if r["pipeline"] == name]
        assert pipeline["rejected"] == [] and pipeline["handled"] == sum(r["model_calls"] for r in mine) > 0
        if engine == "dragon":
            assert pipeline["usage"] == {k: sum(r[k] for r in mine) for k in usage}  # what the pipeline counted
    missing = sum(p["remote"]["usage_missing"] for p in report["populations"])
    assert missing == (0 if engine == "dragon" else sum(r["turns"] for r in rows.values()))
    assert report["service"]["engine"] == engine
    assert report["service"]["agents"] == {"STOPPED": 8} and "stop_error" not in report["service"]
    for stats in report["populations"]:
        assert stats["runner"]["agents_started"] == stats["runner"]["agents_stopped"] == 4
    assert report["left"] == {"processes": {}, "shm": []}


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
        ({}, {"usage_missing": 2}, set()),
        ({"agents_started": None, "agents_stopped": None}, {}, {"remote_agents_stopped"}),
        ({"turns_done": 1}, {}, {"remote_turns_reported_once"}),
        ({"turns_sent": 1}, {}, {"remote_turns_reported_once"}),
        ({"turns_sent": None}, {}, {"remote_turns_reported_once"}),
        ({"turns_sent": 3}, {}, set()),
        ({}, {"bridge": {"setup_errors": 0, "unauthorized": 0, "active": 0, "errors": 3}}, set()),
        ({}, {"bridge": {"setup_errors": 1, "unauthorized": 0, "active": 0}}, {"remote_tools_served"}),
        ({}, {"bridge": {"setup_errors": 0, "unauthorized": 2, "active": 0}}, {"remote_tools_served"}),
        ({}, {"bridge": {"setup_errors": 0, "unauthorized": 0, "active": 1}}, {"remote_tools_served"}),
        ({"unstopped": None}, {}, {"remote_agents_stopped"}),
    ],
    ids=[
        "clean",
        "not-stopped",
        "stop-failed",
        "key-twice",
        "send-twice",
        "usage-partial",
        "usage-missing",
        "stops-not-counted",
        "turns-disagree",
        "sends-unreported",
        "sends-not-counted",
        "a-cancelled-send",
        "tool-errors-are-the-model-s",
        "bridge-set-up-wrong",
        "bridge-refused-a-request",
        "a-call-left-in-flight",
        "unstopped-not-reported",
    ],
)
def test_the_remote_checks(runner, remote, failed):
    found = checks([_result(0), _result(1, runner, remote)])
    assert [c.name for c in found] == list(REMOTE_CHECKS)
    assert {c.name for c in found if not c.ok} == failed

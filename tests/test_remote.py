"""Remote-side agents (experimental): the choice in a population's settings, the session runner, and
local-side runs as before.

A fake agent-sessions service drives a population, and a campaign, end to end through the session
runner: its sessions open, take one turn and close. A failed turn, an error from the service, and a
session or turn that outlasts its time each fail only their agent, and a session closes however its
agent ends, cancellation included.
"""

import asyncio
import contextlib
import json

import pytest
from flowgentic.host import Agent

import autonmi.remote
from autonmi import CampaignConfig, PopulationConfig, ToolAgent
from autonmi.conformance.toy import ToolToy, Toy
from autonmi.models import ModelSettings
from autonmi.remote import RemoteAgents, SessionRunner, Turn, start_service


class FakeSessions:
    """An agent-sessions service in memory. Each turn doubles a number with one tool call, then answers.

    Agents in `fail` get a failed turn, in `broken` an error from the service, in `stuck` no result,
    in `slow` its own timeout, and in `unopened` a session that never opens.
    """

    def __init__(self, fail=(), broken=(), stuck=(), slow=(), unopened=()):
        self.fail, self.broken, self.stuck = set(fail), set(broken), set(stuck)
        self.slow, self.unopened = set(slow), set(unopened)
        self.opened: dict[str, dict] = {}  # session -> how it was opened
        self.sent: dict[str, str] = {}  # session -> its message
        self.closed: list[str] = []
        self.live = self.most_live = 0

    async def open(self, agent_id, *, pipeline, system_prompt, mcp_servers, max_rounds, timeout_s):
        if agent_id in self.unopened:
            await asyncio.Event().wait()
        session = f"session-{agent_id}"
        self.opened[session] = {
            "agent_id": agent_id,
            "pipeline": pipeline,
            "system_prompt": system_prompt,
            "mcp_servers": mcp_servers,
            "max_rounds": max_rounds,
            "timeout_s": timeout_s,
        }
        self.live += 1
        self.most_live = max(self.most_live, self.live)
        return session

    async def send(self, session, message):
        agent_id = self.opened[session]["agent_id"]
        self.sent[session] = message
        await asyncio.sleep(0.01)  # so that the sessions overlap
        if agent_id in self.stuck:
            await asyncio.Event().wait()
        if agent_id in self.broken:
            raise ConnectionError("the service went away")
        if agent_id in self.slow:
            raise TimeoutError("the service's own read timed out")
        if agent_id in self.fail:
            return Turn(answer=None, error="the model's reply was not valid JSON")
        call = {"id": "c0", "type": "function", "function": {"name": "double", "arguments": '{"x": 1}'}}
        messages = [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c0", "content": "2"},
            {"role": "assistant", "content": f"{agent_id}: 2"},
        ]
        return Turn(answer=f"{agent_id}: 2", messages=messages, elapsed_s=0.01)

    async def close(self, session):
        self.closed.append(session)
        self.live -= 1


class SlowToClose(FakeSessions):
    """Sessions that take 0.2 s to close; `all_closing` is set once `closing` of them are closing."""

    def __init__(self, closing=1, **kwargs):
        super().__init__(**kwargs)
        self.closing, self.all_closing = closing, asyncio.Event()

    async def close(self, session):
        self.closing -= 1
        if self.closing <= 0:
            self.all_closing.set()
        await asyncio.sleep(0.2)
        await super().close(session)


def _outcomes(rows) -> dict[str, tuple]:
    return {r["agent_id"]: (r["status"], r["error"]) for r in rows}


def _runner(sessions, **settings) -> SessionRunner:
    return SessionRunner(RemoteAgents(sessions, **settings), ToolAgent(system_prompt="Answer.", tools=[]))


def test_a_population_runs_its_agents_on_the_local_side_by_default(tmp_path):
    assert PopulationConfig().remote is None
    assert CampaignConfig(run_dir=str(tmp_path)).population.remote is None


def test_a_population_calls_model_servers_or_sessions_not_both():
    remote = RemoteAgents(FakeSessions())
    assert PopulationConfig(remote=remote).remote is remote
    with pytest.raises(ValueError, match="not both"):
        PopulationConfig(remote=remote, model=ModelSettings(endpoints=("http://127.0.0.1:1",)))


def test_the_settings_and_a_turn_are_checked():
    with pytest.raises(ValueError, match="positive"):
        RemoteAgents(FakeSessions(), timeout_s=0)
    with pytest.raises(TypeError, match="not one string"):
        RemoteAgents(FakeSessions(), mcp_servers="http://node1:8000/mcp")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="an answer or an error"):
        Turn(answer=None)


def test_rhapsodys_agent_sessions_are_not_wired_yet():
    with pytest.raises(NotImplementedError, match=r"dragon\.ai\.agent\.batch"):
        asyncio.run(start_service(None))


def test_a_population_runs_each_agent_as_one_turn_of_a_session_of_its_own(population):
    """The host caps the live agents, so the open sessions too; every session closes."""
    sessions = FakeSessions()
    remote = RemoteAgents(sessions, pipeline="qwen", mcp_servers=("http://node1:8000/mcp",), timeout_s=30)
    result = population(ToolToy(6, lookups=False), remote=remote, max_live=2)
    assert _outcomes(result.rows) == {f"a{i}": ("done", None) for i in range(6)}
    assert sorted(sessions.closed) == sorted(sessions.opened) and len(sessions.opened) == 6
    assert sessions.most_live <= 2
    opened = sessions.opened["session-a3"]
    assert opened == {
        "agent_id": "a3",
        "pipeline": "qwen",
        "system_prompt": "Double numbers with `double`, then report their sum with `report`.",
        "mcp_servers": ["http://node1:8000/mcp"],
        "max_rounds": 10,
        "timeout_s": 30,
    }
    assert sessions.sent["session-a3"].startswith("You are agent a3.")
    assert result.stats["runner"] == {
        "sessions_opened": 6,
        "sessions_closed": 6,
        "close_errors": 0,
        "turns": 6,
        "turn_errors": 0,
        "timeouts": 0,
        "service_errors": 0,
        "model_calls": 12,
        "tool_calls": 6,
    }
    # a row counts the population fleet's calls and the engine's tasks: remote-side agents make neither
    assert all(r["model_calls"] == 0 and r["tasks_ok"] == 0 for r in result.rows)


def test_each_failure_fails_only_its_agent_and_every_open_session_closes(population):
    sessions = FakeSessions(fail={"a1"}, broken={"a2"}, stuck={"a3"}, slow={"a4"}, unopened={"a5"})
    result = population(ToolToy(7, lookups=False), remote=RemoteAgents(sessions, timeout_s=0.5))
    outcomes = _outcomes(result.rows)
    assert outcomes["a0"] == outcomes["a6"] == ("done", None)
    failed = "RuntimeError: the turn of agent 'a1' failed: the model's reply was not valid JSON"
    assert outcomes["a1"] == ("failed", failed)
    assert outcomes["a2"] == ("failed", "ConnectionError: the service went away")
    assert outcomes["a3"] == ("failed", "TimeoutError: the turn of agent 'a3' gave no result in 0.5 s")
    assert outcomes["a4"] == ("failed", "TimeoutError: the service's own read timed out")
    assert outcomes["a5"] == ("failed", "TimeoutError: the session of agent 'a5' did not open in 0.5 s")
    assert sorted(sessions.closed) == sorted(sessions.opened) and len(sessions.closed) == 6
    stats = result.stats["runner"]
    assert stats["sessions_opened"] == stats["sessions_closed"] == 6
    assert (stats["turns"], stats["turn_errors"], stats["timeouts"], stats["service_errors"]) == (3, 1, 2, 2)


def test_a_session_that_does_not_close_does_not_change_its_agents_end(population):
    class Unclosable(FakeSessions):
        async def close(self, session):
            raise ConnectionError("gone")

    result = population(ToolToy(2, lookups=False), remote=RemoteAgents(Unclosable()))
    assert _outcomes(result.rows) == {"a0": ("done", None), "a1": ("done", None)}
    stats = result.stats["runner"]
    assert (stats["sessions_closed"], stats["close_errors"], stats["turns"]) == (0, 2, 2)


def test_a_cancelled_agent_still_closes_its_session():
    """Cancelled during its turn, or while its session closes: the session closes all the same."""

    async def cancelled(sessions, after_s):
        runner = _runner(sessions)
        task = asyncio.create_task(runner.start(Agent("a0", "hi")))
        await asyncio.sleep(after_s)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await runner.aclose()  # the close goes on after the cancel; this waits for it
        return runner.stats()

    stuck = FakeSessions(stuck={"a0"})
    stats = asyncio.run(cancelled(stuck, 0.05))
    assert stuck.closed == ["session-a0"] and (stats["sessions_closed"], stats["turns"]) == (1, 0)
    slow = SlowToClose()
    stats = asyncio.run(cancelled(slow, 0.1))  # the turn has returned; its session is closing
    assert slow.closed == ["session-a0"] and (stats["sessions_closed"], stats["turns"]) == (1, 1)


def test_a_cancelled_population_waits_for_its_sessions_to_close(tmp_path):
    from autonmi.population import run_population
    from autonmi.store import forget_store, open_store

    sessions = SlowToClose(closing=3)
    cfg = PopulationConfig(stagger_interval_s=0.0, remote=RemoteAgents(sessions))
    definition, spec = ToolToy(3, lookups=False), "memory:test-remote-cancelled-population"

    async def main():
        specs = list(definition.agents())
        run = asyncio.create_task(run_population(definition, 0, specs, tmp_path, cfg, open_store(spec), spec))
        await sessions.all_closing.wait()  # every turn has returned; every session is closing
        run.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await run

    try:
        asyncio.run(main())  # ends the loop, and so any close still running, once the population ends
    finally:
        forget_store(spec)
    assert sorted(sessions.closed) == sorted(sessions.opened) and len(sessions.closed) == 3


def test_a_remote_side_agent_takes_one_user_message_as_its_input():
    sessions = FakeSessions()
    runner = _runner(sessions)
    for given in ("hi", {"role": "user", "content": "hi"}, [{"role": "user", "content": "hi"}]):
        step = asyncio.run(runner.start(Agent("a0", given)))
        assert step.output.answer == "a0: 2" and sessions.sent["session-a0"] == "hi"
    two = [{"role": "user", "content": "hi"}, {"role": "user", "content": "again"}]
    with pytest.raises(ValueError, match="one user message"):
        asyncio.run(runner.start(Agent("a1", two)))
    assert "session-a1" not in sessions.opened


def test_remote_side_agents_are_tool_calling_agents(population):
    with pytest.raises(TypeError, match="tool-calling agents"):
        population(Toy(2), remote=RemoteAgents(FakeSessions()))


def test_a_campaign_runs_remote_side_agents_and_records_their_settings(tmp_path, local_campaign):
    remote = RemoteAgents(FakeSessions(), pipeline="qwen", timeout_s=30)
    population = PopulationConfig(workers=2, stagger_interval_s=0.0, remote=remote)
    campaign = local_campaign(ToolToy(4, lookups=False), tmp_path, populations=2, population=population)
    assert _outcomes(campaign.rows()) == {f"a{i}": ("done", None) for i in range(4)}
    recorded = json.loads((tmp_path / "run" / "campaign.json").read_text())["config"]["population"]["remote"]
    assert (recorded["pipeline"], recorded["timeout_s"], recorded["mcp_servers"]) == ("qwen", 30, [])
    assert "FakeSessions" in recorded["sessions"]


def test_a_local_side_run_never_reaches_the_remote_seams(tmp_path, monkeypatch, local_campaign):
    """The tool-calling toy, with its MCP lookups and its suspending task, passes every check."""

    def reached(*args, **kwargs):
        raise AssertionError("a local-side run reached a remote seam")

    monkeypatch.setattr(autonmi.remote, "runner", reached)
    monkeypatch.setattr(autonmi.remote.SessionRunner, "__init__", reached)
    campaign = local_campaign(ToolToy(6), tmp_path, check=True, populations=2)
    assert campaign.config.population.remote is None
    assert campaign.checks and all(c.ok for c in campaign.checks), campaign.checks
    assert sum(r["finished"] for r in campaign.rows()) == 6

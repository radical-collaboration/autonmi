"""AUTONMI's framework, piece by piece: the model servers' helpers, the checks across components,
what a campaign refuses, and a population that fails while it starts.

Skipped where the framework's dependencies are missing (Flowgentic 0.6.0, AsyncFlow, wfMiniAPI), as
in the `unit` CI job on Flowgentic 0.5.1; the `framework` job runs them.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import threading
import time
from types import SimpleNamespace

import pytest


def _missing(*modules: str) -> list[str]:
    out = []
    for m in modules:
        try:
            if importlib.util.find_spec(m) is None:
                out.append(m)
        except ModuleNotFoundError:
            out.append(m)
    return out


NEEDS = _missing("flowgentic.loop", "flowgentic.telemetry", "wfMiniAPI.api", "radical.asyncflow")
pytestmark = pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}")


# --- the model servers ---------------------------------------------------------------------------


def test_read_endpoints(tmp_path):
    from autonmi.models import read_endpoints

    f = tmp_path / "endpoints"
    assert read_endpoints(f) == [] and read_endpoints("") == [] and read_endpoints(tmp_path) == []
    f.write_text("http://a:1\n\n  http://b:2  \n")
    assert read_endpoints(f) == ["http://a:1", "http://b:2"]


def test_model_transports_have_the_demos_settings(tmp_path):
    from autonmi.models import model_transports

    (tmp_path / "endpoints").write_text("http://a:1/\nhttp://b:2\n")
    (tmp_path / "api-key").write_text("secret\n")
    model = {
        "endpoints_file": str(tmp_path / "endpoints"),
        "api_key_file": str(tmp_path / "api-key"),
        "name": "Qwen3-8B",
        "max_tokens": 512,
    }
    a, b = model_transports(model)
    assert (a.base_url, b.base_url) == ("http://a:1/v1", "http://b:2/v1")
    assert a.model == "Qwen3-8B"
    assert a.params == {
        "temperature": 0,
        "max_tokens": 512,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert "secret" not in json.dumps(model)  # the key stays in its file
    with pytest.raises(ValueError):
        model_transports({"endpoints": []})


def test_wait_for_servers(tmp_path):
    from fake_vllm import FakeVllm

    from autonmi.apps.screening.stub import ScreeningStub
    from autonmi.models import wait_for_servers
    from rascal.config import Benchmark

    f = tmp_path / "endpoints"
    with pytest.raises(TimeoutError):  # no file yet
        asyncio.run(wait_for_servers(f, wait_s=0.2, poll_s=0.05))
    with FakeVllm(ScreeningStub(Benchmark(agents=1))) as server:
        f.write_text(server.url + "\n")
        model = asyncio.run(wait_for_servers(f, tmp_path / "api-key", wait_s=5, poll_s=0.05))
    assert model["endpoints"] == [server.url]
    assert model["api_key_file"] == str(tmp_path / "api-key") and "api_key" not in model
    assert model["thinking_off"] == {"enable_thinking": False} and model["max_tokens"] == 512


def test_server_recovery_follows_a_requeued_model_job(tmp_path):
    """A replica is back once its server answers; after a requeue (new ports, a new key) its
    transport is rebuilt from the model job's files."""
    from autonmi.models import ServerRecovery, model_recovery, model_transports

    endpoints, key = tmp_path / "endpoints", tmp_path / "api-key"
    endpoints.write_text("http://a:1\nhttp://b:2\n")
    key.write_text("k1\n")
    model = {"endpoints_file": str(endpoints), "api_key_file": str(key)}
    up: set[str] = set()
    transports = model_transports(model)
    rec = ServerRecovery(model, transports, health=lambda url: url in up)
    assert asyncio.run(rec.check(0)) is None  # not answering yet
    up.add("http://a:1")
    assert asyncio.run(rec.check(0)) is transports[0]  # back in place: the same transport
    endpoints.write_text("http://a:9\n")  # a requeued job, still writing its files
    assert asyncio.run(rec.check(0)) is None
    endpoints.write_text("http://a:9\nhttp://b:8\n")
    key.write_text("k2\n")
    up.add("http://a:9")
    new = asyncio.run(rec.check(0))
    assert new is not transports[0] and new.base_url == "http://a:9/v1"
    assert model_recovery({**model, "outage_s": 0}, transports) is None
    assert model_recovery(model, transports).outage_s == 1800.0  # the demo's


# --- the checks across components ----------------------------------------------------------------


def _vllm(tmp_path, series: dict) -> None:
    (tmp_path / "vllm.json").write_text(json.dumps({"interval_s": 1, "errors": 0, "series": series}))


def test_verify_vllm_sums_the_servers_over_the_run(tmp_path):
    from autonmi.assemble import verify_vllm

    one = {"t": [0, 1, 2], "prompt_tokens_total": [10, 60, 110], "generation_tokens_total": [1, 5, 11]}
    one["request_success_total"] = [2, 4, 6]
    two = {"t": [0, 2], "prompt_tokens_total": [0, 40], "generation_tokens_total": [0, 4]}
    two["request_success_total"] = [None, 3]  # a missed sample is skipped
    _vllm(tmp_path, {"http://a": one, "http://b": two})
    report = verify_vllm(tmp_path)
    assert report.complete
    assert report.counts["prompt_tokens"] == 140 and report.counts["generation_tokens"] == 14
    assert report.counts["requests"] == 4 and report.counts["servers"] == 2


def test_verify_vllm_fails_when_a_server_restarted(tmp_path):
    from autonmi.assemble import verify_vllm

    restarted = {"t": [0, 1], "prompt_tokens_total": [100, 5], "generation_tokens_total": [1, 2]}
    _vllm(tmp_path, {"http://a": restarted, "http://b": {"t": [0]}})
    report = verify_vllm(tmp_path)
    assert not report.complete
    assert any("went down" in r for r in report.reasons) and any("fewer than two" in r for r in report.reasons)
    assert not verify_vllm(tmp_path / "nowhere").complete


def test_fleet_calls_count_a_call_once_however_many_requests_it_took():
    from autonmi.assemble import fleet_calls_match

    fg = {"fleet_calls": 225, "failed_calls": 3, "requests": 228, "retries": 3}
    run = SimpleNamespace(components={"flowgentic": {"counts": fg}, "application": {"counts": {"model_calls": 222}}})
    ok, detail = fleet_calls_match(run)
    assert ok and detail["otel"] == 222  # the rows count successful calls
    fg["failed_calls"] = 0
    assert not fleet_calls_match(run)[0]


def test_simulations_count_every_task_a_population_completed():
    """A population's engine runs only its agents' task tools, whatever their functions' names."""
    from autonmi.assemble import simulations_match

    parts = {"p000": {"completed_by_executable": {"simulate_md": 4, "analyse": 2}}, "p001": {}}
    app = {"p000": 6, "p001": 0}
    run = SimpleNamespace(parts=parts, components={"application": {"counts": {"simulations": app}}})
    assert simulations_match(run)[0]
    app["p000"] = 4
    assert not simulations_match(run)[0]


# --- what a campaign refuses ---------------------------------------------------------------------


def _toy():
    from test_scripted import Toy

    return Toy(4, asks=True, suspend=False)


def test_a_campaign_refuses_a_key_in_its_settings_and_a_used_run_directory(tmp_path):
    from autonmi import Campaign, CampaignConfig
    from autonmi.models import api_key
    from autonmi.population import PopulationConfig

    keyed = PopulationConfig(model={"endpoints": ["http://a:1"], "api_key": "secret"})
    with pytest.raises(ValueError, match="api_key_file"):
        Campaign(None, _toy(), CampaignConfig(run_dir=str(tmp_path / "a"), population=keyed))
    with pytest.raises(ValueError, match="api_key_file"):
        api_key({"api_key": "secret"})
    assert not (tmp_path / "a" / "campaign.json").exists()
    (tmp_path / "b" / "populations").mkdir(parents=True)
    with pytest.raises(ValueError, match="already holds a run"):
        Campaign(None, _toy(), CampaignConfig(run_dir=str(tmp_path / "b"), runtime="dragon"))


class _App:
    """What the campaign registers with the run's MiniApp."""

    def __init__(self) -> None:
        self.components, self.checks = {}, []

    def parameters(self, values) -> None:
        pass

    def component(self, name, files, *, verify) -> None:
        self.components[name] = verify

    def check(self, name, *, verify=None, ok=None, detail=None) -> None:
        self.checks.append(name)


def test_a_run_without_flowgentic_s_export_does_not_check_one(tmp_path):
    """Under Dragon with `telemetry=None` the populations export nothing: the run registers neither
    the export nor the checks that read it. With an export, both."""
    from autonmi import Campaign, CampaignConfig
    from autonmi.telemetry import Telemetry

    app = _App()
    cfg = CampaignConfig(run_dir=str(tmp_path / "a"), runtime="dragon", telemetry=None)
    Campaign(None, _toy(), cfg, app=app)._register_with_the_run([])
    assert "flowgentic" not in app.components and "fleet_calls_match_the_rows" not in app.checks
    assert "application" in app.components and "simulation_tasks_match_the_application" in app.checks
    app = _App()
    cfg = CampaignConfig(run_dir=str(tmp_path / "b"), runtime="dragon", telemetry=Telemetry())
    Campaign(None, _toy(), cfg, app=app)._register_with_the_run([])
    assert app.components["flowgentic"] == "autonmi.telemetry:verify_sampled_export"
    assert "fleet_calls_match_the_rows" in app.checks


def test_under_dragon_a_campaign_sizes_its_store_and_runs_on_one_node(tmp_path, monkeypatch):
    import autonmi.campaign
    from autonmi import Campaign, CampaignConfig

    cfg = CampaignConfig(run_dir=str(tmp_path), runtime="dragon", store_managers=8, store_manager_gib=1.5)
    campaign = Campaign(None, _toy(), cfg)
    assert (campaign.runtime.managers, campaign.runtime.manager_gib) == (8, 1.5)
    monkeypatch.setattr(autonmi.campaign, "_dragon_nodes", lambda: 2)
    with pytest.raises(RuntimeError, match="one node"):
        asyncio.run(campaign.start_services())


# --- a population's process ----------------------------------------------------------------------


class _Queue:
    """A stand-in for a Dragon queue handed to a population's process: it records its close."""

    def __init__(self) -> None:
        import queue

        self.q, self.closed = queue.Queue(), False

    def get(self, *args, **kwargs):
        return self.q.get(*args, **kwargs)

    def put(self, *args, **kwargs):
        return self.q.put(*args, **kwargs)

    def close(self) -> None:
        self.closed = True


def test_a_population_that_fails_while_it_starts_still_closes_its_queues(tmp_path):
    """Its process must be able to exit: whatever fails in its setup, the queues it was handed close."""
    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import forget_store, open_store

    requests, replies = _Queue(), _Queue()
    spec = "memory:fails-while-it-starts"
    try:
        with pytest.raises(ValueError, match="unknown population backend"):
            asyncio.run(
                run_population(
                    _toy(),
                    0,
                    list(_toy().agents()),
                    tmp_path,
                    PopulationConfig(backend="nowhere"),
                    open_store(spec),
                    spec,
                    service=(requests, replies, 0),
                )
            )
    finally:
        forget_store(spec)
    assert requests.closed and replies.closed


def test_close_queues_closes_and_does_not_hang():
    from autonmi.population import _close_queues

    class Queue:
        def __init__(self, wait: float = 0.0) -> None:
            self.wait, self.closed = wait, threading.Event()

        def close(self) -> None:
            time.sleep(self.wait)
            self.closed.set()

    fine, stuck = Queue(), Queue(wait=30)
    t = time.monotonic()
    _close_queues((fine, stuck, object()), timeout=0.2)  # one without close() is skipped
    assert time.monotonic() - t < 5
    assert fine.closed.is_set() and not stuck.closed.is_set()


# --- the nudge -----------------------------------------------------------------------------------


class _Forgetful:
    """A model that ends some agents without calling `report`: even agents the first time (they
    report once nudged), and a2 always (it ignores the nudge too)."""

    model = "forgetful"

    async def complete(self, messages, tools=None, **kwargs):
        from flowgentic.fleet import Reply, ToolCall, Usage
        from flowgentic.host import current_agent

        agent = current_agent()
        usage = Usage(prompt_tokens=10, completion_tokens=2)
        if any(m.get("role") == "tool" for m in messages):
            return Reply(content="DONE", usage=usage)
        nudged = messages[-1].get("role") == "user" and messages[-1].get("content") == "Report now."
        if agent == "a2" or (int(agent[1:]) % 2 == 0 and not nudged):
            return Reply(content="I think I am done.", usage=usage)  # no tool call: the agent ends
        return Reply(content="", tool_calls=(ToolCall(id="c1", name="report", args={}),), usage=usage)


class _Reports:
    """A tool-calling application whose agents only report, and are nudged once if they don't."""

    name = "reports"

    def __init__(self, nudge: bool = True) -> None:
        self.nudge, self.reported, self.nudges = nudge, set(), {}
        self.knobs: dict = {}

    def agents(self):
        from autonmi.agent import AgentSpec

        return [AgentSpec(f"a{i}", "Report.") for i in range(4)]

    def services(self, run_dir, servers=1):
        return [], []

    def stub(self, replica):
        return _Forgetful()

    def build(self, pop):
        from flowgentic.host import current_agent

        from autonmi.agent import ToolAgent

        async def report() -> str:
            """Report the result."""
            self.reported.add(current_agent())
            return "saved"

        def nudge(agent_id: str):
            if agent_id in self.reported:
                return None
            self.nudges[agent_id] = self.nudges.get(agent_id, 0) + 1
            return "Report now."

        return ToolAgent(system_prompt="Report.", tools=[report], nudge=nudge if self.nudge else None)

    def rows(self, pop):
        return [
            {"agent_id": a, "finished": a in self.reported, "simulations": 0, "nudges": self.nudges.get(a, 0)}
            for a in pop.agent_ids
        ]

    def verify(self, rows, store):
        return []


def _reports(tmp_path, nudge: bool):
    from autonmi.population import PopulationConfig, run_population
    from rascal.store import forget_store, open_store

    app = _Reports(nudge)
    spec = f"memory:nudge-{nudge}"
    try:
        result = asyncio.run(
            run_population(
                app,
                0,
                app.agents(),
                tmp_path,
                PopulationConfig(workers=2, stagger_interval_s=0.0),
                open_store(spec),
                spec,
            )
        )
    finally:
        forget_store(spec)
    return {r["agent_id"]: r for r in result.rows}


def test_an_agent_that_ends_without_its_result_is_nudged_once(tmp_path):
    rows = _reports(tmp_path, nudge=True)
    assert {a: r["finished"] for a, r in rows.items()} == {"a0": True, "a1": True, "a2": False, "a3": True}
    assert {a: r["nudges"] for a, r in rows.items()} == {"a0": 1, "a1": 0, "a2": 1, "a3": 0}  # once at most
    assert {a: r["model_calls"] for a, r in rows.items()} == {"a0": 3, "a1": 2, "a2": 2, "a3": 2}
    assert all(r["status"] == "done" for r in rows.values())


def test_without_a_nudge_such_an_agent_ends_as_it_did(tmp_path):
    rows = _reports(tmp_path / "off", nudge=False)
    assert {a: r["finished"] for a, r in rows.items()} == {"a0": False, "a1": True, "a2": False, "a3": True}
    assert all(r["model_calls"] == 1 for a, r in rows.items() if a in ("a0", "a2"))

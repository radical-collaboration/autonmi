"""The whole system with the stub model: launcher, store, MCP server, tool service, two agent
processes, simulations through RHAPSODY, verification and ranking.

Locally (CI) everything runs in threads of this process, with a thread pool in place of RHAPSODY's
native backend. On a cluster, `AUTONMI_DRAGON_TEST=1 dragon -s -m pytest -m dragon` runs the same
campaign under Dragon (see `jobs/`).
"""

import asyncio
import json
import os

import pytest

from autonmi.demo.config import Benchmark, ModelConfig
from autonmi.demo.launch.campaign import LaunchConfig, run
from autonmi.demo.workflow import physics


def bench_for(agents: int, **bench) -> Benchmark:
    return Benchmark(
        agents=agents, sim_median_s=bench.pop("sim_median_s", 0.02), sim_burn=bench.pop("sim_burn", False), **bench
    )


def campaign(
    tmp_path, runtime: str, agents: int, launch: dict | None = None, model: dict | None = None, **bench
) -> dict:
    b = bench_for(agents, **bench)
    cfg = LaunchConfig(
        run_id="test", run_dir=str(tmp_path / "run"), runtime=runtime, bench=b,
        model=ModelConfig(kind="stub", stub_replicas=2, **(model or {})),
        processes=2, workers=8 if runtime == "local" else 4, managers=2, manager_gib=1.0, start_batch=25, start_interval_s=0.05,
        timeout_s=600, **(launch or {}),
    )  # fmt: skip
    return asyncio.run(run(cfg))


def check(summary: dict, agents: int, bench: Benchmark) -> None:
    assert summary["checks"] == dict.fromkeys(summary["checks"], True), summary["checks"]
    assert summary["ok"]
    assert Benchmark.from_dict(summary["params"]["benchmark"]) == bench  # the parameters, recorded
    v = summary["verification"]
    assert v["verified"] == agents, v
    expected = {}
    for i in range(agents):
        n = physics.expected_sims(physics.candidate(i, bench), bench)
        expected[n] = expected.get(n, 0) + 1
    assert {int(k): c for k, c in v["simulations_per_agent"].items()} == expected
    r = summary["results"]
    assert r["simulations"] == sum(n * c for n, c in expected.items())
    # lookup, then (simulate, analyze) per simulation, then report and the final answer
    assert (
        r["model_calls"]
        == r["model_calls_scripted"]
        == sum(bench.model_calls_per_agent(n) * c for n, c in expected.items())
    )
    suspended = sum(
        physics.suspends(physics.cid_of(i), k, bench)
        for i in range(agents)
        for k in range(1, physics.expected_sims(physics.candidate(i, bench), bench) + 1)
    )
    assert r["suspensions"] == r["resumes_from_store"] == suspended
    assert r["deviations"] == {}
    assert summary["toolservice"]["ok"] == (
        {"lookup_reference": agents * bench.lookup_calls} if bench.lookup_calls else {}
    )
    lookups = summary["toolservice"]["lookups"]
    assert lookups["calls"] == agents * bench.lookup_calls
    if bench.lookup_calls:
        assert lookups["failed"] == 0 and 0 <= lookups["first_asked_s"] <= lookups["last_answered_s"]
        assert sum(lookups["over_time"]["asked_per_s"]) * summary["params"].get("step_s", 5.0) == pytest.approx(
            lookups["calls"]
        )
    assert len(summary["ranking_top10"]) == min(10, agents)
    states = summary["agent_states_over_time"]
    assert set(states) >= {"t_s", "working", "waiting", "model_request"}
    assert sum(r["agent_share_by_category"].values()) == pytest.approx(1.0, abs=1e-3)


def test_local_campaign(tmp_path):
    agents = 100
    summary = campaign(tmp_path, "local", agents)
    check(summary, agents, bench_for(agents))
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["ok"]
    assert summary["results"]["thinking"] is None  # no reasoning knob
    rb = summary["read_back"]
    assert rb["reports_source"] == "store_original_client"  # a memory store: no fresh client
    assert rb["errors"] == [] and rb["reports_differing_from_agents_records"] == 0


def test_local_campaign_when_the_store_cant_be_read_back(tmp_path, monkeypatch):
    """The read-back times out. The summary is still written, verified from
    the agents' own records, and says so: `ok` is false only through the read-back check."""
    import autonmi.demo.launch.campaign as campaign_module

    def broken(store, n):
        raise TimeoutError("DRAGON_TIMEOUT")

    monkeypatch.setattr(campaign_module, "read_reports", broken)
    agents = 50
    summary = campaign(tmp_path, "local", agents)
    rb = summary["read_back"]
    assert rb["reports_source"] == "agents_records"
    assert rb["reports_differing_from_agents_records"] is None
    assert rb["errors"] and "DRAGON_TIMEOUT" in rb["errors"][0]
    assert summary["verification"]["verified"] == agents
    assert summary["checks"].pop("reports_read_back_from_store") is False
    assert all(summary["checks"].values()), summary["checks"]
    assert not summary["ok"]
    assert not json.loads((tmp_path / "run" / "summary.json").read_text())["ok"]


def test_read_back_tries_a_fresh_client_first_on_radex(monkeypatch):
    import autonmi.demo.launch.campaign as campaign_module

    class Store:
        def __init__(self, fail):
            self.fail = fail

        def get(self, key, default=None):
            if self.fail:
                raise TimeoutError("stale")
            return {"key": key}

    opened = []
    monkeypatch.setattr(campaign_module, "forget_store", lambda spec: None)
    monkeypatch.setattr(campaign_module, "open_store", lambda spec: opened.append(spec) or Store(False))
    reports, source, errors = campaign_module.read_back("radex:x", Store(True), 3, 10)
    assert source == "store_fresh_client" and errors == [] and opened == ["radex:x"]
    assert reports[physics.cid_of(0)] == {"key": f"report/{physics.cid_of(0)}"}
    monkeypatch.setattr(campaign_module, "open_store", lambda spec: Store(True))
    reports, source, errors = campaign_module.read_back("radex:x", Store(False), 3, 10)
    assert source == "store_original_client" and len(errors) == 1 and errors[0].startswith("store_fresh_client")


def test_with_deadline_leaves_a_stuck_call_behind():
    import time

    from autonmi.demo.launch.campaign import with_deadline

    t = time.monotonic()
    with pytest.raises(TimeoutError):
        with_deadline(lambda: time.sleep(30), 0.2)
    assert time.monotonic() - t < 5
    assert with_deadline(lambda: 7, 5) == 7
    with pytest.raises(ValueError):
        with_deadline(lambda: int("x"), 5)


def test_reports_from_rows():
    from autonmi.demo.launch.verify import differing_reports, reports_from_rows

    rows = [{"cid": physics.cid_of(0), "report": {"t": 1}}, {"cid": physics.cid_of(2), "report": None}]
    reports = reports_from_rows(rows, 3)
    assert reports == {physics.cid_of(0): {"t": 1}, physics.cid_of(1): None, physics.cid_of(2): None}
    assert differing_reports({physics.cid_of(0): {"t": 2}, physics.cid_of(1): None}, rows) == 1
    assert differing_reports(reports, rows) == 0


@pytest.mark.parametrize("lookups", [1, 0])
def test_local_campaign_with_the_reasoning_knob(tmp_path, lookups):
    agents = 60
    knob = {"think_budget": 512, "think_policy": "proportional", "sim_cost_sigma": 0.5, "think_gain": 2.0}
    # the stub thinks for the whole budget, so the tokens used are the budget, and the counts are known
    model = {"stub_decode_tps": 1e5, "stub_think_median": 0}
    summary = campaign(tmp_path, "local", agents, model=model, lookup_calls=lookups, **knob)
    bench = bench_for(agents, lookup_calls=lookups, **knob)
    check(summary, agents, bench)  # the gain changes how many simulations each agent runs, and all verify
    plain = bench_for(agents, lookup_calls=lookups)
    before = sum(physics.expected_sims(physics.candidate(i, plain), plain) for i in range(agents))
    assert summary["results"]["simulations"] < before
    # every decision call (after the lookup, or the first without one, and after each analysis) thinks for its budget
    t = summary["results"]["thinking"]
    sims = {i: physics.expected_sims(physics.candidate(i, bench), bench) for i in range(agents)}
    assert summary["results"]["decision_calls"] == sum(1 + n for n in sims.values())
    assert t["thinking_per_decision_call"]["count"] == sum(1 + n for n in sims.values())
    assert t["thinking_tokens"] == sum(physics.think_budget(i, bench) * (1 + n) for i, n in sims.items())
    assert summary["results"]["decision_calls_without_tool_call"] == 0 and t["over_budget_calls"] == 0
    assert "decision_calls" not in t  # counted once, in results
    assert t["policy"] == "proportional" and t["agent_budget"]["count"] == agents
    rows = [json.loads(line) for line in (tmp_path / "run" / "raw" / "agents-0.jsonl").read_text().splitlines()]
    for r in rows:
        i = physics.index_of(r["cid"])
        assert r["think_budget"] == physics.think_budget(i, bench) and r["thinking_tokens"] == r["think_budget"] * (
            1 + len(r["sims"])
        )
        assert set(r["sim_budgets"].values()) == {
            r["think_budget"]
        }  # each simulation was chosen with the agent's budget


@pytest.mark.parametrize(
    "shape",
    [
        # no suspension: agents wait for their simulations in memory
        {"suspend_fraction": 0.0},
        # another shape of the benchmark: four simulations each, two MCP calls, uniform durations,
        # suspending before half of the simulations
        {"sims_per_agent": 4, "lookup_calls": 2, "suspend_fraction": 0.5, "sim_distribution": "uniform",
         "sim_range_s": (0.01, 0.04), "mcp_latency_ms": (1.0, 2.0)},
        # no MCP call (the task gives the starting conditions) and one simulation each
        {"sims_per_agent": 1, "lookup_calls": 0},
    ],
    ids=["no-suspension", "four-sims-two-lookups-half-suspend", "one-sim-no-lookup"],
)  # fmt: skip
def test_local_campaign_shapes(tmp_path, shape):
    agents = 40
    summary = campaign(tmp_path, "local", agents, **dict(shape))
    check(summary, agents, bench_for(agents, **dict(shape)))


def test_local_campaign_with_several_mcp_servers_and_tool_services(tmp_path):
    agents = 60
    # one call per client at a time, so that the calls spread over the servers even at this light load
    launch = {"mcp_servers": 3, "toolservices": 2, "mcp_clients": 2, "mcp_per_client": 1}
    summary = campaign(tmp_path, "local", agents, launch=launch)
    check(summary, agents, bench_for(agents))
    ts = summary["toolservice"]
    assert ts["services"] == 2 and [s["received"] for s in ts["per_service"]] == [30, 30]
    pools = [s["pool"] for s in ts["per_service"]]
    assert all(pool["servers"] == 3 and pool["clients"] == 3 for pool in pools)  # at least one client per server
    served: dict[str, int] = {}
    for pool in pools:
        for url, n in pool["served_per_server"].items():
            served[url] = served.get(url, 0) + n
    assert len(served) == 3 and sum(served.values()) == agents and all(served.values())
    assert len(ts["mcp_servers_cpu_s"]) == 3


@pytest.mark.dragon
@pytest.mark.skipif(
    not os.environ.get("AUTONMI_DRAGON_TEST"), reason="needs a Dragon runtime: set AUTONMI_DRAGON_TEST=1 under dragon"
)
def test_dragon_campaign(tmp_path):
    agents = int(os.environ.get("AUTONMI_DRAGON_AGENTS", "100"))
    summary = campaign(tmp_path, "dragon", agents, sim_median_s=0.5, sim_burn=True)
    check(summary, agents, bench_for(agents, sim_median_s=0.5, sim_burn=True))


def test_local_campaign_with_the_gain_on_the_tokens_used(tmp_path):
    agents = 60
    knob = {"think_budget": 512, "think_policy": "proportional", "sim_cost_sigma": 0.5, "think_gain": 2.0}
    model = {"stub_decode_tps": 1e5, "stub_think_median": 150.0, "stub_think_sigma": 0.5}
    summary = campaign(tmp_path, "local", agents, model=model, **knob)
    bench = bench_for(agents, **knob)
    assert summary["ok"] and summary["verification"]["verified"] == agents
    assert summary["verification"]["simulations_known_in_advance"] is False
    plain = bench_for(agents)
    rows = [
        json.loads(line)
        for f in ("agents-0.jsonl", "agents-1.jsonl")
        for line in (tmp_path / "run" / "raw" / f).read_text().splitlines()
    ]
    for r in rows:
        c = physics.candidate(physics.index_of(r["cid"]), bench)
        # less gain than with the whole budget, no less than without the knob
        assert physics.expected_sims(c, bench) <= len(r["sims"]) <= physics.expected_sims(c, plain)
        assert all(b <= r["think_budget"] for b in r["sim_budgets"].values())
    t = summary["results"]["thinking"]
    assert t["over_budget_calls"] == 0 and summary["results"]["decision_calls_without_tool_call"] == 0
    assert t["thinking_per_decision_call"]["p50"] < 300  # the stub's natural length, not the budgets

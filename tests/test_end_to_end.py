"""The whole system with the stub model: launcher, store, MCP server, tool service, two agent
processes, simulations through RHAPSODY, verification and ranking.

Locally (CI) everything runs in threads of this process, with a thread pool in place of RHAPSODY's
native backend. On a cluster, `RASCAL_DRAGON_TEST=1 dragon -s -m pytest -m dragon` runs the same
campaign under Dragon (see `jobs/`).
"""

import asyncio
import json
import os

import pytest

from rascal.config import Benchmark, ModelConfig
from rascal.launch.campaign import LaunchConfig, run
from rascal.workflow import physics


def campaign(tmp_path, runtime: str, agents: int, **bench) -> dict:
    b = Benchmark(
        agents=agents, sim_median_s=bench.pop("sim_median_s", 0.02), sim_burn=bench.pop("sim_burn", False), **bench
    )
    cfg = LaunchConfig(
        run_id="test", run_dir=str(tmp_path / "run"), runtime=runtime, bench=b, model=ModelConfig(kind="stub", stub_replicas=2),
        processes=2, workers=8 if runtime == "local" else 4, managers=2, manager_gib=1.0, start_batch=25, start_interval_s=0.05,
        timeout_s=600,
    )  # fmt: skip
    return asyncio.run(run(cfg))


def check(summary: dict, agents: int, bench: Benchmark) -> None:
    assert summary["checks"] == {k: True for k in summary["checks"]}, summary["checks"]
    assert summary["ok"]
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
    assert r["model_calls"] == sum((2 * n + 3) * c for n, c in expected.items())
    assert r["suspensions"] == r["simulations"] == r["resumes_from_store"]
    assert r["deviations"] == {}
    assert summary["toolservice"]["ok"] == {"lookup_reference": agents}
    assert len(summary["ranking_top10"]) == min(10, agents)
    states = summary["agent_states_over_time"]
    assert set(states) >= {"t_s", "working", "waiting", "model_request"}
    assert sum(r["agent_share_by_category"].values()) == pytest.approx(1.0, abs=1e-3)


def test_local_campaign(tmp_path):
    agents = 100
    summary = campaign(tmp_path, "local", agents)
    check(summary, agents, Benchmark(agents=agents))
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["ok"]


def test_local_campaign_without_suspension(tmp_path):
    summary = campaign(tmp_path, "local", 20, suspend=False)
    assert summary["ok"], summary["checks"]
    assert summary["results"]["suspensions"] == 0


@pytest.mark.dragon
@pytest.mark.skipif(
    not os.environ.get("RASCAL_DRAGON_TEST"), reason="needs a Dragon runtime: set RASCAL_DRAGON_TEST=1 under dragon"
)
def test_dragon_campaign(tmp_path):
    agents = int(os.environ.get("RASCAL_DRAGON_AGENTS", "100"))
    summary = campaign(tmp_path, "dragon", agents, sim_median_s=0.5, sim_burn=True)
    check(summary, agents, Benchmark(agents=agents))

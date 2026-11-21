"""Named settings of the benchmark: the fusion-shaped placeholder."""

import asyncio
import dataclasses
import json

import pytest

from rascal.config import SETTINGS, Benchmark, ModelConfig
from rascal.launch.campaign import LaunchConfig, run
from rascal.launch.cli import parse


def test_every_setting_names_the_benchmarks_parameters():
    names = {f.name for f in dataclasses.fields(Benchmark)}
    for name, values in SETTINGS.items():
        assert set(values) <= names, name
        Benchmark(**values)  # valid


def test_a_setting_sets_its_parameters_through_the_flags():
    for name, values in SETTINGS.items():
        cfg = parse(["--setting", name])
        assert cfg.bench == Benchmark(**values) and cfg.setting == name


def test_the_fusion_setting():
    b = parse(["--setting", "fusion"]).bench
    assert b.agents < Benchmark().agents * 100  # fewer agents than the 100K campaigns
    assert (b.sim_distribution, b.sim_range_s, b.sim_mean_s) == ("uniform", (30.0, 300.0), 165.0)  # 30 s to 5 min
    assert b.think_budget > 0 and b.think_gain > 0  # the reasoning knob on


def test_flags_given_with_a_setting_override_it():
    cfg = parse(["--setting", "fusion", "--agents", "64", "--think-budget", "256", "--sim-range", "1", "2"])
    b = cfg.bench
    assert (b.agents, b.think_budget, b.sim_range_s) == (64, 256, (1.0, 2.0))
    assert (b.sim_distribution, b.think_gain) == ("uniform", 1.0)  # the rest from the setting
    # in any order
    assert parse(["--agents", "64", "--setting", "fusion"]).bench.agents == 64


def test_without_a_setting_nothing_changes():
    cfg = parse([])
    assert cfg.bench == Benchmark() and cfg.setting == ""
    with pytest.raises(SystemExit):
        parse(["--setting", "no-such-setting"])


def test_the_fusion_setting_runs_with_the_stub_and_records_its_name(tmp_path):
    """The setting, with its simulations a thousand times shorter, end to end in local mode."""
    values = dict(SETTINGS["fusion"], agents=40, sim_range_s=(0.03, 0.3), sim_burn=False)
    cfg = LaunchConfig(
        run_id="fusion", run_dir=str(tmp_path / "run"), runtime="local", bench=Benchmark(**values),
        model=ModelConfig(kind="stub", stub_replicas=2, stub_decode_tps=1e5), processes=2, workers=8,
        managers=2, manager_gib=1.0, start_batch=20, start_interval_s=0.05, timeout_s=600, setting="fusion",
    )  # fmt: skip
    summary = asyncio.run(run(cfg))
    assert summary["ok"] and summary["verification"]["verified"] == 40
    assert summary["setting"] == "fusion"
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["setting"] == "fusion"
    r = summary["results"]
    assert r["decision_calls"] > 0 and r["decision_calls_without_tool_call"] == 0  # counted once, in results
    assert r["thinking"]["over_budget_calls"] == 0
    # every simulation drew a duration within the range (the setting's, scaled)
    assert 0.03 * r["simulations"] <= r["simulation_core_s"] <= 0.3 * r["simulations"]

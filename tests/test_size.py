"""Sizing a campaign from measured rates: GPUs and cores for A agents in time T."""

import json

import pytest

from autonmi.demo.config import Benchmark
from autonmi.demo.launch import size


def summary(path, agents, calls, sims, core_s, calls_per_s, replicas):
    path.write_text(
        json.dumps(
            {
                "run_id": path.parent.name,
                "params": {"benchmark": Benchmark(agents=agents).asdict()},
                "results": {
                    "model_calls": calls, "simulations": sims, "simulation_core_s": core_s,
                    "prompt_tokens": calls * 1500, "completion_tokens": calls * 90, "model_calls_per_s": calls_per_s,
                },
                "hosts": [{"fleet": {"replicas": replicas}}],
            }
        )
    )  # fmt: skip


def test_gpus_and_cores_follow_from_the_work_and_the_rates(tmp_path):
    (tmp_path / "m3").mkdir()
    # today's setting at 100K: 857,000 calls, 2.78 simulations of 11.3 s per agent, 58.6 calls/s on 2 GPUs
    summary(tmp_path / "m3" / "summary.json", 100_000, 857_000, 278_000, 278_000 * 11.33, 58.6, 2)
    probe = {"label": "probe", "points": [
        {"n": 64, "mode": "evicted", "think_budget": 0, "calls_per_s": 6.0},
        {"n": 128, "mode": "evicted", "think_budget": 0, "calls_per_s": 7.5},
    ]}  # fmt: skip
    (tmp_path / "rate.json").write_text(json.dumps(probe))
    spec = {
        "settings": {
            "sim-heavy": {"summary": "m3/summary.json"},
            "gpu-heavy": {"calls_per_agent": 15.3, "sims_per_agent": 2.78, "sim_mean_s": 11.33, "source": "s2"},
        },
        "rates": [
            {"setting": "sim-heavy", "model": "Qwen3-8B", "campaign": "m3/summary.json"},
            {"setting": "gpu-heavy", "model": "Qwen3-8B", "probe": "rate.json", "n": 128, "mode": "evicted"},
            {"setting": "gpu-heavy", "model": "Qwen3-32B", "gpus_per_replica": 2, "calls_per_s": 4.0, "source": "tp2"},
        ],
    }
    (tmp_path / "sizing.json").write_text(json.dumps(spec))
    rows = size.size(spec, tmp_path, 100_000, [3600.0, 1800.0])
    sim, heavy, tp = rows
    assert sim["calls_per_s_per_replica"] == pytest.approx(29.3)
    assert sim["gpus_3600s"] == 9 and sim["gpus_1800s"] == 17  # 857,000 / (3600 * 29.3) = 8.1
    assert sim["cores_3600s"] == 875 and sim["cores_1800s"] == 1750  # 3.15 M core-seconds
    assert heavy["calls_per_s_per_replica"] == 7.5 and heavy["gpus_3600s"] == 57  # 1.53 M / (3600 * 7.5) = 56.7
    assert tp["gpus_3600s"] == 2 * 107  # 1.53 M / (3600 * 4) = 106.3 replicas of 2 GPUs
    assert heavy["rate_source"] == "probe, evicted, N=128"
    assert size.main([str(tmp_path / "sizing.json"), "--out", str(tmp_path / "table.md")]) == 0
    table = (tmp_path / "table.md").read_text()
    assert "| GPUs in 1 h | cores in 1 h | GPUs in 30 min | cores in 30 min |" in table
    with pytest.raises(ValueError, match="0 points match"):
        size.rate_of({"probe": "rate.json", "n": 32}, tmp_path)


def test_a_campaigns_rate_with_replicas_over_two_gpus(tmp_path):
    (tmp_path / "tp2").mkdir()
    # one replica over two GPUs served 11.25 calls/s; the campaign's own work sets the setting
    summary(tmp_path / "tp2" / "summary.json", 1000, 8_567, 2_783, 2_783 * 2.2, 11.25, 1)
    spec = {
        "settings": {"default": {"summary": "tp2/summary.json", "sim_mean_s": 11.33}},
        "rates": [{"setting": "default", "model": "Qwen3-32B", "gpus_per_replica": 2, "campaign": "tp2/summary.json"}],
    }
    (row,) = size.size(spec, tmp_path, 100_000, [3600.0])
    assert row["calls_per_s_per_replica"] == 11.25 and row["gpus_per_replica"] == 2
    assert row["model_calls"] == 856_700 and row["gpus_3600s"] == 2 * 22  # 856,700 / (3600 * 11.25) = 21.2 replicas
    assert row["gpu_hours"] == pytest.approx(856_700 / 11.25 * 2 / 3600, abs=0.05)
    assert row["cores_3600s"] == 876  # the setting's simulations, at the 11.33 s it is rescaled to
    assert row["rate_source"] == "tp2"


def test_a_probe_point_whose_window_was_cut_off_needs_the_rate_after_the_warm_up(tmp_path):
    (tmp_path / "s").mkdir()
    summary(tmp_path / "s" / "summary.json", 1000, 16_000, 2_800, 2_800 * 2.2, 3.0, 1)
    probe = {"label": "slow", "points": [
        {"n": 128, "mode": "evicted", "think_budget": 0, "calls_per_s": 0.68, "window_opened": False,
         "window_complete": False, "calls_per_s_after_warmup": 0.78},
        {"n": 64, "mode": "cached", "think_budget": 0, "calls_per_s": 1.2, "window_opened": True,
         "window_complete": False, "calls_per_s_after_warmup": None},
        {"n": 32, "mode": "cached", "think_budget": 0, "calls_per_s": 2.0, "window_opened": True,
         "window_complete": True},
    ]}  # fmt: skip
    (tmp_path / "rate.json").write_text(json.dumps(probe))

    def rows(**entry):
        spec = {"settings": {"s": {"summary": "s/summary.json"}},
                "rates": [{"setting": "s", "model": "m", "probe": "rate.json", **entry}]}  # fmt: skip
        return size.size(spec, tmp_path, 100_000, [3600.0])

    with pytest.raises(ValueError, match="never opened"):
        rows(n=128, mode="evicted")
    (r,) = rows(n=128, mode="evicted", rate="after_warmup")
    assert r["calls_per_s_per_replica"] == 0.78 and r["rate_source"] == "slow, evicted, N=128, after warm-up"
    with pytest.raises(ValueError, match="cut off at max_s"):
        rows(n=64, mode="cached")
    with pytest.raises(ValueError, match="no rate after the warm-up"):
        rows(n=64, mode="cached", rate="after_warmup")
    (r,) = rows(n=32, mode="cached")  # a complete window: G2's rate
    assert r["calls_per_s_per_replica"] == 2.0

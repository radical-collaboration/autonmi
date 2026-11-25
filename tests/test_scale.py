"""`jobs/scale`: the jobs it submits for each rung (on a fake Slurm), and what it reads from a run."""

import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

LOCAL_ENV = """
AUTONMI_VENV=/nonexistent/venv
AUTONMI_RUNS={runs}
AUTONMI_MODEL=/models/m
AUTONMI_DRAGON_ARGS=(-t tcp --network-prefix '^eth')
AUTONMI_NODE_MEM=300G
AUTONMI_CAP_TOKENS=900000
AUTONMI_QOS_CAMPAIGN=campaign-qos
SLURM_ACCOUNT=acct
SLURM_CPU_PARTITION=cpus
SLURM_GPU_PARTITION=gpus
SLURM_GPU_GRES=gpu:some_type:1
"""

# Logs its arguments, one line per call, and prints the next job id; refuses the call REFUSE names
SBATCH = """#!/bin/bash
n=$(($(wc -l < "$FAKE_LOG" 2> /dev/null || echo 0) + 1))
echo "$*" >> "$FAKE_LOG"
if [ "${REFUSE:-}" = "$n" ]; then echo "refused" >&2; exit 1; fi
echo "$((100 + n));cluster"
"""


@pytest.fixture
def scale(tmp_path):
    """Runs `jobs/scale` from a copy of jobs/, with a fake Slurm; its `sbatch` calls are in `.calls()`."""
    repo, bin_, runs = tmp_path / "repo", tmp_path / "bin", tmp_path / "runs"
    shutil.copytree(REPO / "jobs", repo / "jobs", ignore=shutil.ignore_patterns("local.env", "__pycache__"))
    (repo / "jobs" / "local.env").write_text(LOCAL_ENV.format(runs=runs))
    bin_.mkdir()
    for name, text in (
        ("sbatch", SBATCH),
        ("scancel", '#!/bin/bash\necho "$*" >> "$FAKE_LOG.cancelled"\n'),
        ("sacct", "#!/bin/bash\necho JOBS\n"),
    ):
        (bin_ / name).write_text(text)
        (bin_ / name).chmod(0o755)
    log = tmp_path / "sbatch.log"
    inherited = {k: v for k, v in os.environ.items() if not k.startswith(("AUTONMI_", "RASCAL_", "SLURM_"))}

    def run(*args, **env):
        full = {**inherited, "PATH": f"{bin_}:{os.environ['PATH']}", "FAKE_LOG": str(log), **env}
        return subprocess.run(
            ["bash", str(repo / "jobs" / "scale"), *args], capture_output=True, text=True, env=full, check=False
        )

    run.calls = lambda: log.read_text().splitlines() if log.exists() else []
    run.cancelled = lambda: Path(f"{log}.cancelled").read_text().split() if Path(f"{log}.cancelled").exists() else []
    run.runs, run.local_env = runs, repo / "jobs" / "local.env"
    return run


def test_the_300k_rung_is_one_chain(scale):
    out = scale("submit", "300k")
    assert out.returncode == 0, out.stderr
    test, model, campaign, stop = scale.calls()
    assert "test.sh" in test
    assert "--gres=gpu:some_type:8 --cpus-per-task=96 --mem=880G --time=08:00:00 -d afterok:101" in model
    assert "-q campaign-qos" in campaign and "-d after:102" in campaign
    assert "-N30 --exclusive --ntasks-per-node=1 --mem=300G --time=02:00:00" in campaign
    assert "--agents 300000 --processes 60 --workers 44 --model openai" in campaign
    assert "--cap 960 --cap-tokens 900000 --mcp-servers 8 --timeout 4800" in campaign
    assert "-d afterany:103" in stop and "scancel 102" in stop
    state = (scale.runs / "scale-300k.jobs").read_text()
    assert "test=101\nmodel=102\ncampaign=103\nstop=104\n" in state


@pytest.mark.parametrize(
    "rung, nodes, processes, agents", [("1k", 1, 2, 1000), ("10k", 2, 4, 10000), ("100k", 10, 20, 100000)]
)
def test_each_rung_has_its_size(scale, rung, nodes, processes, agents):
    assert scale("submit", rung).returncode == 0
    campaign = scale.calls()[2]
    assert f"-N{nodes} " in campaign and f"--agents {agents} --processes {processes} " in campaign


def test_the_stub_needs_no_gpu_job(scale):
    out = scale("submit", "10k", "stub")
    assert out.returncode == 0, out.stderr
    assert len(scale.calls()) == 2
    assert "--model stub" in scale.calls()[1] and "-d afterok:101" in scale.calls()[1]
    assert "status 10k stub" in out.stdout


def test_a_dry_run_submits_nothing(scale):
    out = scale("dry-run", "300k", GPUS="4", TIME="03:00:00")
    assert out.returncode == 0, out.stderr
    assert scale.calls() == [] and not scale.runs.exists()
    assert "gpu:some_type:4" in out.stdout and "--time=03:00:00" in out.stdout and "nothing submitted" in out.stdout


def test_a_second_submit_is_refused(scale):
    scale("submit", "1k")
    out = scale("submit", "1k")
    assert out.returncode == 1 and "already submitted" in out.stderr and len(scale.calls()) == 4


def test_a_refused_job_cancels_the_ones_before_it(scale):
    out = scale("submit", "100k", REFUSE="3")
    assert out.returncode == 1 and "Slurm refused a job" in out.stderr
    assert scale.cancelled() == ["101", "102"]
    assert not (scale.runs / "scale-100k.jobs").exists()


@pytest.mark.parametrize(
    "drop, says", [("AUTONMI_DRAGON_ARGS", "AUTONMI_DRAGON_ARGS"), ("AUTONMI_NODE_MEM", "AUTONMI_NODE_MEM is not set")]
)
def test_a_missing_setting_is_named(scale, drop, says):
    text = scale.local_env.read_text()
    scale.local_env.write_text("".join(x for x in text.splitlines(True) if not x.startswith(drop)))
    out = scale("submit", "10k")
    assert out.returncode == 1 and says in out.stderr and scale.calls() == []


def test_the_old_dragon_settings_still_work(scale):
    text = scale.local_env.read_text().replace("AUTONMI_DRAGON_ARGS", "RASCAL_DRAGON_ARGS")
    scale.local_env.write_text(text)
    assert scale("submit", "10k").returncode == 0


def test_status_and_cancel(scale):
    assert "not submitted yet" in scale("status", "1k").stdout
    scale("submit", "1k")
    out = scale("status", "1k")
    assert out.returncode == 0, out.stderr
    assert "JOBS" in out.stdout and "no summary.json yet" in out.stdout
    assert scale("cancel", "1k").returncode == 0
    assert sorted(scale.cancelled()) == ["101", "102", "103", "104"]


@pytest.mark.parametrize("args", [(), ("submit",), ("submit", "5k"), ("submit", "1k", "other")])
def test_anything_else_prints_the_usage(scale, args):
    out = scale(*args)
    assert out.returncode == 2 and "jobs/scale submit" in out.stdout and scale.calls() == []


@pytest.fixture
def report():
    spec = importlib.util.spec_from_file_location("scale_report", REPO / "jobs" / "scale_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_recover_counts_the_processes_that_wrote_records(report, tmp_path):
    from autonmi.demo.workflow import physics

    run = tmp_path / "run"
    (run / "raw").mkdir(parents=True)
    for process, agents in ((0, (0, 1)), (2, (4, 5))):  # process 1 stalled: agents 2 and 3 have no records
        rows = [
            {
                "cid": physics.cid_of(i), "t_start": 10.0, "t_end": 20.0 + i, "finished": True, "error": None,
                "report": None, "sims": [1, 2], "model_calls": 8, "sim_drawn_s": 22.0, "suspensions": 2,
                "resumes_from_store": 2,
            }
            for i in agents
        ]  # fmt: skip
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (run / "raw" / f"agents-{process}.jsonl").write_text(text + ('{"cid": "mat-' if process == 2 else ""))
    out = report.recover(run, agents=6, processes=3, workers=4)
    assert out["processes_without_records"] == [1] and out["unreadable_records"] == 1
    assert out["results"]["workers"] == 8  # two processes ran
    assert out["results"]["lower_bound_simulations_s"] == 11.0  # 4 agents x 22 core-s over 8 workers
    assert out["results"]["wall_s"] == 15.0 and out["results"]["model_calls_per_agent"] == 8.0
    assert out["verification_offline"]["reasons"]["no agent record"] == 2
    lines = report.show(run, 6, 3, 4)
    assert "recover" in lines[0] and any("without records: [1]" in x for x in lines)


def test_recover_leaves_a_run_with_a_summary_alone(report, tmp_path, capsys):
    (tmp_path / "summary.json").write_text(json.dumps({"ok": True, "checks": {"a": True, "b": False}}))
    code = report.main(["recover", str(tmp_path), "--agents", "6", "--processes", "3", "--workers", "4"])
    assert code == 0 and "nothing to recover" in capsys.readouterr().out
    assert not (tmp_path / "summary-offline.json").exists()


def test_show_prints_a_summary(report, tmp_path):
    summary = {
        "ok": False,
        "checks": {"a": True, "b": False},
        "verification": {"verified": 9, "agents": 10},
        "results": {"wall_s": 110.0, "lower_bound_simulations_s": 100.0, "workers": 8},
        "hosts": [{"node": "x", "compute": {"workers": 4}}, {"node": "y", "compute": {"workers": 4}}],
        "nodes": ["x", "y"],
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    text = "\n".join(report.show(tmp_path, 10, 2, 4))
    assert "verified 9 of 10" in text and "1.10 times the bound" in text and "checks failing: b" in text
    assert "nodes 2: 2 with 1 processes and 4 workers" in text

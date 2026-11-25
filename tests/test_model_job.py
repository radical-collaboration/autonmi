"""The model job's tensor parallelism: the job's GPUs in groups of AUTONMI_TP, one vLLM server per group.

`jobs/model.sh` runs as it would in a job, with stand-ins for the commands it calls (the GPU tool,
vLLM, curl), so the test needs only bash 4.4 or later, for the job's empty arrays under `set -u`.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _bash() -> str | None:
    for b in (shutil.which("bash"), "/opt/homebrew/bin/bash", "/usr/local/bin/bash", "/bin/bash"):
        if b and os.path.exists(b):
            v = subprocess.run(
                [b, "-c", 'echo "${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"'], capture_output=True, text=True
            )
            major, minor = (int(x) for x in v.stdout.split())
            if (major, minor) >= (4, 4):
                return b
    return None


BASH = _bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash 4.4 or later")

STANDINS = {
    # the GPU tool: an inventory line, or a sample every second with -l
    "nvidia-smi": 'case " $* " in *" -l "*) while :; do echo "2026/11/21 00:00:00.000, 0, 0, 0"; sleep 1; done;;'
    ' *) echo "0, Fake GPU, 1000 MiB";; esac',
    # vLLM: say which GPUs and options it got, then serve until stopped
    "vllm": 'echo "$CUDA_VISIBLE_DEVICES|$*" >> "$STANDIN_LOG"; exec sleep 300',
    "curl": "exit 0",  # every server is healthy at once
}


def job_env(tmp: Path, devices: str, tp: str | None) -> tuple[dict, Path]:
    """This repository's job scripts but `env.sh` (which needs a cluster's settings), and the stand-ins."""
    repo, bin_ = tmp / "repo", tmp / "bin"
    (repo / "jobs").mkdir(parents=True)
    bin_.mkdir()
    for f in (REPO / "jobs").iterdir():
        if f.name != "env.sh":
            (repo / "jobs" / f.name).symlink_to(f)
    (repo / "jobs" / "env.sh").write_text("AUTONMI_COMMIT=test\nexport AUTONMI_COMMIT\n")
    for name, body in STANDINS.items():
        (bin_ / name).write_text(f"#!/bin/sh\n{body}\n")
        (bin_ / name).chmod(0o755)
    (bin_ / "python").symlink_to(sys.executable)
    log = tmp / "vllm-calls.log"
    env = {
        "PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(tmp), "AUTONMI_REPO": str(repo), "AUTONMI_MODEL": "/models/fake",
        "CUDA_VISIBLE_DEVICES": devices, "SLURM_JOB_ID": "1", "STANDIN_LOG": str(log),
    }  # fmt: skip
    if tp is not None:
        env["AUTONMI_TP"] = tp
    return env, log


def start(tmp: Path, devices: str, tp: str | None) -> tuple[subprocess.Popen, Path, Path]:
    env, log = job_env(tmp, devices, tp)
    fleet = tmp / "fleet"
    fleet.mkdir()
    proc = subprocess.Popen(
        [BASH, str(REPO / "jobs" / "model.sh"), str(fleet)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )  # fmt: skip
    return proc, fleet, log


def until_ready(proc: subprocess.Popen, fleet: Path) -> None:
    deadline = time.time() + 60
    while not (fleet / "endpoints").exists():
        assert proc.poll() is None, proc.stdout.read()
        assert time.time() < deadline, "the model job did not write its endpoints"
        time.sleep(0.2)


def stop(proc: subprocess.Popen, fleet: Path) -> str:
    (fleet / "stop").touch()
    out, _ = proc.communicate(timeout=60)
    return out


def test_the_job_groups_its_gpus_by_autonmi_tp(tmp_path):
    tp2, fleet2, log2 = start(tmp_path / "tp2", "0,1,2,3", "2")
    tp1, fleet1, log1 = start(tmp_path / "tp1", "4,5", None)
    try:
        until_ready(tp2, fleet2)
        until_ready(tp1, fleet1)
    finally:
        out2, out1 = stop(tp2, fleet2), stop(tp1, fleet1)
    assert "servers: 2, GPUs per server: 2 (0,1 2,3)" in out2
    calls = sorted(log2.read_text().splitlines())
    assert [c.split("|")[0] for c in calls] == ["0,1", "2,3"]
    assert all("--tensor-parallel-size 2" in c for c in calls)
    assert len((fleet2 / "endpoints").read_text().split()) == 2  # one replica per group
    # without AUTONMI_TP, one server per GPU, as before
    assert "servers: 2, GPUs per server: 1 (4 5)" in out1
    calls = sorted(log1.read_text().splitlines())
    assert [c.split("|")[0] for c in calls] == ["4", "5"] and not any("tensor-parallel" in c for c in calls)


def test_a_group_size_that_does_not_divide_the_gpus_stops_the_job(tmp_path):
    proc, fleet, log = start(tmp_path, "0,1,2,3", "3")
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 1 and "AUTONMI_TP=3 does not divide the job's 4 GPUs" in out
    assert not log.exists() and not (fleet / "endpoints").exists()

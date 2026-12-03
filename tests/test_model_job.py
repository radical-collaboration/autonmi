"""The model jobs: GPUs in groups of AUTONMI_TP, the servers' environment, and the job for AMD GPUs.

`jobs/model.sh` and `jobs/model-rocm.sh` run as they would in a job, with stand-ins for the commands they call
(the GPU tools, vLLM, apptainer, curl), so the tests need only bash 4.4 or later, for the jobs' empty arrays
under `set -u`.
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
    "vllm": 'echo "$CUDA_VISIBLE_DEVICES|$*|${VLLM_FAKE_SETTING:-}" >> "$STANDIN_LOG"; exec sleep 300',
    # the AMD job's GPU tool and container runtime; apptainer says what it was given
    "rocm-smi": "echo device,value; echo card0,0",
    "apptainer": 'echo "$*" >> "$STANDIN_LOG"; exec sleep 300',
    "curl": "exit 0",  # every server is healthy at once
}


def job_env(tmp: Path, devices: str, tp: str | None, more: dict | None = None) -> tuple[dict, Path]:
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
    return env | (more or {}), log


def start(
    tmp: Path, devices: str, tp: str | None, more: dict | None = None, job: str = "model.sh"
) -> tuple[subprocess.Popen, Path, Path]:
    env, log = job_env(tmp, devices, tp, more)
    fleet = tmp / "fleet"
    fleet.mkdir()
    proc = subprocess.Popen(
        [BASH, str(REPO / "jobs" / job), str(fleet)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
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


def test_autonmi_vllm_env_reaches_every_server(tmp_path):
    proc, fleet, log = start(tmp_path, "0,1", None, {"AUTONMI_VLLM_ENV": "VLLM_FAKE_SETTING=on OTHER=1"})
    try:
        until_ready(proc, fleet)
    finally:
        stop(proc, fleet)
    calls = sorted(log.read_text().splitlines())
    assert [c.split("|")[0] for c in calls] == ["0", "1"] and all(c.endswith("|on") for c in calls)


def test_the_amd_job_pins_each_server_and_names_the_attention_backend(tmp_path):
    more = {"AUTONMI_SIF": "/images/vllm.sif", "AUTONMI_SERVERS": "2", "AUTONMI_BIND": "/data", "TMPDIR": str(tmp_path)}
    tuned, fleet, log = start(tmp_path / "tuned", "", None, more, "model-rocm.sh")
    plain = {**more, "AUTONMI_VLLM_ENV": "", "AUTONMI_ATTENTION": "", "AUTONMI_VLLM_ARGS": "--max-model-len 131072"}
    other, fleet0, log0 = start(tmp_path / "plain", "", None, plain, "model-rocm.sh")
    try:
        until_ready(tuned, fleet)
        until_ready(other, fleet0)
    finally:
        out, _ = stop(tuned, fleet), stop(other, fleet0)
    calls = sorted(log.read_text().splitlines())
    assert "servers: 2, GPUs per server: 1" in out and len(calls) == 2
    for i, c in enumerate(calls):
        assert f"--env HIP_VISIBLE_DEVICES={i} " in c and "--bind /data " in c
        assert "--env VLLM_ROCM_USE_AITER=1 /images/vllm.sif vllm serve /models/fake" in c
        assert "--attention-backend ROCM_AITER_UNIFIED_ATTN" in c
    # emptied, the two settings are left to vLLM; AUTONMI_VLLM_ARGS comes last, so its context length wins
    for c in log0.read_text().splitlines():
        assert "AITER" not in c and "--attention-backend" not in c
        assert c.index("--max-model-len 32768") < c.index("--max-model-len 131072")

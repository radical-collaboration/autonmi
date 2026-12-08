"""The model jobs: GPUs in groups of AUTONMI_TP, the servers' environment, and the job for AMD GPUs.

`jobs/model.sh`, `jobs/model-rocm.sh` and `jobs/with-models.sh` run as they would in a job, with stand-ins for the
commands they call (the GPU tools, vLLM, apptainer, curl, Slurm's), so the tests need only bash 4.4 or later, for
the jobs' empty arrays under `set -u`.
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
    # the AMD job's GPU tool and container runtime. apptainer says what it was given, on its command line and in
    # APPTAINERENV_ variables, prints the backend line it is told to, and leaves a child as vLLM leaves its engine
    "rocm-smi": "echo device,value; echo card0,0",
    "apptainer": 'sleep 300 & echo "$$ $!" >> "$STANDIN_LOG.pids";'
    ' echo "$*|$(env | grep ^APPTAINERENV_ | sort | tr "\\n" " ")" >> "$STANDIN_LOG";'
    ' [ -n "${APPTAINERENV_FAKE_BACKEND:-}" ] && echo "Overriding with $APPTAINERENV_FAKE_BACKEND for now";'
    " exec sleep 300",
    # Slurm, for a job of one node: the step runs here
    "srun": 'while [ "${1#--}" != "$1" ]; do shift; done; exec "$@"',
    "scontrol": "hostname -s",
    # every server is healthy at once, unless the test says otherwise: none is, or none once a second one has started
    "curl": 'sleep 0.3; [ ! -e "$STANDIN_LOG.unhealthy" ] || exit 1;'  # the pause: a server logs before it is healthy
    ' [ ! -e "$STANDIN_LOG.hold" ] || [ "$(wc -l < "$STANDIN_LOG")" -lt 2 ]',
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
    for python in ("python", "python3"):
        (bin_ / python).symlink_to(sys.executable)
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


def test_a_word_of_autonmi_vllm_env_that_is_not_name_value_stops_the_job(tmp_path):
    # a word without a value, and one whose name `export` refuses
    for word in ("sleep", "A-B=1"):
        for job, more in (("model.sh", {}), ("model-rocm.sh", {"AUTONMI_SIF": "/images/vllm.sif"})):
            where = tmp_path / f"{job}-{word}"
            proc, fleet, log = start(where, "0", None, more | {"AUTONMI_VLLM_ENV": f"A=1 {word}"}, job)
            out, _ = proc.communicate(timeout=60)
            assert proc.returncode == 1 and f"AUTONMI_VLLM_ENV: {word} is not NAME=VALUE" in out, out
            assert not log.exists() and not (fleet / "endpoints").exists()


AMD = {"AUTONMI_SIF": "/images/vllm.sif", "AUTONMI_BIND": "/data"}


def amd(tmp: Path, more: dict) -> tuple[subprocess.Popen, Path, Path]:
    tmp.mkdir()
    return start(tmp, "", None, AMD | {"TMPDIR": str(tmp)} | more, "model-rocm.sh")


def served(log: Path) -> list[tuple[str, dict]]:
    """Each server's command line and the environment apptainer passes on, in the order of the GPUs."""
    calls = []
    for line in log.read_text().splitlines():
        command, _, env = line.partition("|")
        calls.append((command, dict(e.removeprefix("APPTAINERENV_").split("=", 1) for e in env.split())))
    return sorted(calls, key=lambda c: c[1]["ROCR_VISIBLE_DEVICES"])


def test_the_amd_job_gives_each_server_one_gpu_of_the_job_and_names_the_attention_backend(tmp_path):
    # the job's GPUs are 2 and 3 of the node's, as Slurm lists them on a shared node
    tuned, fleet, log = amd(tmp_path / "tuned", {"ROCR_VISIBLE_DEVICES": "2,3"})
    plain = {
        "SLURM_GPUS_ON_NODE": "2", "AUTONMI_ATTENTION": "", "AUTONMI_VLLM_ARGS": "--max-model-len 131072",
        "AUTONMI_VLLM_ENV": "VLLM_ROCM_USE_AITER=0 FAKE_BACKEND=ROCM_ATTN PROBE=a=b:c,d*",
    }  # fmt: skip
    other, fleet0, log0 = amd(tmp_path / "plain", plain)
    try:
        until_ready(tuned, fleet)
        until_ready(other, fleet0)
    finally:
        out, out0 = stop(tuned, fleet), stop(other, fleet0)
    calls = served(log)
    key = (fleet / "api-key").read_text().strip()
    scratch = tmp_path / "tuned" / "autonmi-model-1"
    assert "servers: 2, GPUs per server: 1 (2 3)" in out and len(calls) == 2
    for gpu, (command, env) in zip(("2", "3"), calls, strict=True):
        assert env["ROCR_VISIBLE_DEVICES"] == gpu and env["HIP_VISIBLE_DEVICES"] == "0"
        assert env["VLLM_ROCM_USE_AITER"] == "1" and env["VLLM_API_KEY"] == key and key not in command
        assert env["VLLM_CACHE_ROOT"] == f"{scratch}/vllm-cache"  # one compile cache for the job's servers
        assert f"--bind {scratch} --bind /data /images/vllm.sif vllm serve /models/fake" in command
        assert "--attention-backend ROCM_AITER_UNIFIED_ATTN" in command and "--no-home" not in command
    assert out.count("attention backend not reported") == 2  # the stand-in logs no backend
    assert not scratch.exists()
    # without Slurm's list, GPUs from 0. AUTONMI_VLLM_ENV comes after the default and replaces it, its values
    # arrive whole, and with AUTONMI_ATTENTION empty the job reports the backend vLLM chose for itself.
    calls = served(log0)
    assert "servers: 2, GPUs per server: 1 (0 1)" in out0
    assert [env["ROCR_VISIBLE_DEVICES"] for _, env in calls] == ["0", "1"]
    for command, env in calls:
        assert env["VLLM_ROCM_USE_AITER"] == "0" and env["PROBE"] == "a=b:c,d*"
        assert "--attention-backend" not in command
        # AUTONMI_VLLM_ARGS comes last, so its context length wins
        assert command.index("--max-model-len 32768") < command.index("--max-model-len 131072")
    assert out0.count("Overriding with ROCM_ATTN") == 2 and "not reported" not in out0


def test_the_amd_job_refuses_more_servers_than_gpus_and_autonmi_tp(tmp_path):
    for name, more, said in (
        ("servers", {"ROCR_VISIBLE_DEVICES": "2,3", "AUTONMI_SERVERS": "3"}, "3 servers do not fit the job's 2 GPUs"),
        ("tp", {"AUTONMI_TP": "2"}, "AUTONMI_TP is set"),
    ):
        proc, fleet, log = amd(tmp_path / name, more)
        out, _ = proc.communicate(timeout=60)
        assert proc.returncode == 1 and said in out
        assert not log.exists() and not (fleet / "endpoints").exists()


def test_the_amd_job_gives_aiter_a_build_directory_per_image(tmp_path):
    proc, fleet, log = amd(tmp_path / "job", {"AUTONMI_AITER_DIR": str(tmp_path / "aiter"), "AUTONMI_SERVERS": "1"})
    try:
        until_ready(proc, fleet)
    finally:
        out = stop(proc, fleet)
    [(command, env)] = served(log)
    jit = tmp_path / "aiter" / "vllm"
    assert "servers: 1, GPUs per server: 1 (0)" in out  # the one GPU the stand-in rocm-smi lists
    assert env["AITER_JIT_DIR"] == str(jit) and f"--bind {jit} " in command and jit.is_dir()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def until(done, what: str) -> None:
    deadline = time.time() + 60
    while not done():
        assert time.time() < deadline, what
        time.sleep(0.2)


def test_the_amd_job_clears_what_a_killed_server_left_and_cleans_up_on_sigterm(tmp_path):
    proc, fleet, log = amd(tmp_path / "job", {"AUTONMI_SERVERS": "1"})
    pids = Path(f"{log}.pids")
    try:
        until_ready(proc, fleet)
        server, engine = (int(x) for x in pids.read_text().split())
        os.kill(server, 9)  # the engine outlives its server, as vLLM's does
        until(lambda: len(pids.read_text().splitlines()) == 2, "the job did not restart the server")
        until(lambda: not alive(engine), "the job left the killed server's engine")
        proc.terminate()  # as Slurm ends a job
        out, _ = proc.communicate(timeout=60)
    finally:
        proc.kill()
    assert proc.returncode == 143 and "stopping on a signal" in out
    assert not (tmp_path / "job" / "autonmi-model-1").exists()
    until(lambda: not any(alive(int(p)) for p in pids.read_text().split()), "the job left processes")


def test_the_amd_job_stops_while_a_server_starts(tmp_path):
    (tmp_path / "job").mkdir()
    (tmp_path / "job" / "vllm-calls.log.unhealthy").touch()  # no server gets ready
    proc, fleet, log = start(tmp_path / "job", "", None, AMD | {"TMPDIR": str(tmp_path)}, "model-rocm.sh")
    until(log.exists, "the job did not start a server")
    out = stop(proc, fleet)
    assert proc.returncode == 0 and "before every server was ready" in out and not (fleet / "endpoints").exists()


def test_the_amd_job_starts_its_first_server_alone_and_the_others_together(tmp_path):
    (tmp_path / "job").mkdir()
    unhealthy, hold = (tmp_path / "job" / f"vllm-calls.log.{x}" for x in ("unhealthy", "hold"))
    unhealthy.touch()
    hold.touch()
    proc, fleet, log = start(
        tmp_path / "job", "", None, AMD | {"TMPDIR": str(tmp_path), "ROCR_VISIBLE_DEVICES": "0,1,2"}, "model-rocm.sh"
    )
    try:
        until(log.exists, "the job did not start a server")
        time.sleep(1)
        assert len(log.read_text().splitlines()) == 1  # the others wait for the first
        unhealthy.unlink()
        # the second server does not answer, and the third starts all the same
        until(lambda: len(log.read_text().splitlines()) == 3, "the job did not start the other servers together")
        assert not (fleet / "endpoints").exists()
        hold.unlink()
        until_ready(proc, fleet)
        ports = [line.rsplit(":", 1)[1] for line in (fleet / "endpoints").read_text().splitlines()]
        calls = log.read_text()
    finally:
        out = stop(proc, fleet)
    # each server's port, and the ports vLLM takes for itself from the next one up, are its own and below the
    # range the kernel gives out
    low = int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    assert len({int(p) // 100 for p in ports}) == 3 and all(int(p) < low for p in ports)
    assert sorted(f"APPTAINERENV_VLLM_PORT={int(p) + 1}" for p in ports) == sorted(
        word for word in calls.split() if word.startswith("APPTAINERENV_VLLM_PORT=")
    )
    assert [out.index(f"vLLM {i} (GPU {i}) ready") for i in range(3)] == sorted(
        out.index(f"vLLM {i} (") for i in range(3)
    )


def with_models(tmp: Path, more: dict, command: str) -> tuple[subprocess.CompletedProcess, Path]:
    tmp.mkdir(exist_ok=True)
    slurm = {"SLURM_JOB_NODELIST": "node", "SLURM_JOB_NUM_NODES": "1", "SLURM_CPUS_ON_NODE": "4"}
    env, _ = job_env(tmp, "", None, AMD | slurm | {"TMPDIR": str(tmp), "SLURM_GPUS_PER_NODE": "2"} | more)
    fleet = tmp / "fleet"
    job = [BASH, str(REPO / "jobs" / "with-models.sh"), str(fleet), "sh", "-c", command, str(fleet)]
    return subprocess.run(job, env=env, capture_output=True, text=True, timeout=120), fleet


def test_a_command_runs_with_servers_on_its_own_nodes(tmp_path):
    command = 'cat "$0/endpoints"; echo "gpus ${SLURM_GPUS_PER_NODE:-unset}, repo $AUTONMI_REPO"; exit 7'
    done, fleet = with_models(tmp_path / "job", {"ROCR_VISIBLE_DEVICES": "0,1"}, command)
    node = fleet / subprocess.run(["hostname", "-s"], capture_output=True, text=True).stdout.strip()
    assert done.returncode == 7, done.stdout + done.stderr  # the command's status
    assert "2 servers ready" in done.stdout and "model servers stopped" in done.stdout
    # the command saw every server, and not the GPUs that the servers' step holds
    assert done.stdout.count("http://") == 2 and f"gpus unset, repo {tmp_path}/job/repo" in done.stdout
    assert (fleet / "endpoints").read_text() == (node / "endpoints").read_text()
    assert (node / "api-key").read_text() == (fleet / "api-key").read_text()
    assert (fleet / "api-key").stat().st_mode & 0o777 == 0o600 and (node / "stop").exists()
    assert "servers: 2, GPUs per server: 1 (0 1)" in (fleet / "model.out").read_text()


def test_a_command_does_not_run_when_the_servers_do_not_start(tmp_path):
    done, _ = with_models(tmp_path / "job", {"AUTONMI_TP": "2"}, "echo ran")
    assert done.returncode == 1 and "ended before every server was ready" in done.stdout
    assert "AUTONMI_TP is set" in done.stdout and "ran" not in done.stdout.split()


def test_a_requeued_job_lists_only_its_own_servers(tmp_path):
    # the first start of the job ended while it collected the nodes' endpoints, and the job was requeued
    fleet = tmp_path / "job" / "fleet"
    fleet.mkdir(parents=True)
    (fleet / "endpoints.tmp").write_text("http://stale:10000\n")
    done, fleet = with_models(tmp_path / "job", {"ROCR_VISIBLE_DEVICES": "0,1"}, 'cat "$0/endpoints"')
    assert done.returncode == 0, done.stdout + done.stderr
    assert "2 servers ready" in done.stdout and done.stdout.count("http://") == 2 and "stale" not in done.stdout


def test_a_node_whose_servers_give_up_leaves_the_command_running(tmp_path):
    # the node's one server dies, and its model job gives up at once: the command carries on, and is told
    command = (
        'kill "$(cut -d" " -f1 "$STANDIN_LOG.pids")"; until [ -e "$0/$(hostname -s)/exit" ]; do sleep 1; done;'
        " sleep 6; echo carried on; exit 3"
    )
    more = {"ROCR_VISIBLE_DEVICES": "0", "AUTONMI_VLLM_RESTARTS": "0"}
    done, fleet = with_models(tmp_path / "job", more, command)
    node = subprocess.run(["hostname", "-s"], capture_output=True, text=True).stdout.strip()
    assert done.returncode == 3, done.stdout + done.stderr
    assert "carried on" in done.stdout and f"the model servers on {node} ended at " in done.stdout
    assert "with status 1" in done.stdout and (fleet / node / "exit").read_text().strip() == "1"
    assert "died too often" in (fleet / "model.out").read_text()


def test_the_amd_job_stops_cleanly_without_room_for_its_ports(tmp_path):
    # the kernel gives out ports from 10150 up: no room below it for two servers 100 ports apart
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        "import builtins, io\n"
        "real = builtins.open\n"
        "def fake(f, *args, **kwargs):\n"
        "    if f == '/proc/sys/net/ipv4/ip_local_port_range':\n"
        "        return io.StringIO('10150\\t60999\\n')\n"
        "    return real(f, *args, **kwargs)\n"
        "builtins.open = fake\n"
    )
    proc, fleet, log = amd(tmp_path / "job", {"ROCR_VISIBLE_DEVICES": "0,1", "PYTHONPATH": str(site)})
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 1 and "no room for 2 servers 100 ports apart between 10000 and 10150" in out
    assert "no ports for the servers; stopping" in out and "unbound variable" not in out
    assert not log.exists() and not (fleet / "endpoints").exists()
    assert not (tmp_path / "job" / "autonmi-model-1").exists()  # the job's cleanup ran


def test_autonmi_vllm_env_cannot_move_a_server_off_its_gpu_or_port(tmp_path):
    pairs = "ROCR_VISIBLE_DEVICES=7 HIP_VISIBLE_DEVICES=3 VLLM_PORT=1 HF_HUB_OFFLINE=0 OTHER=x"
    proc, fleet, log = amd(tmp_path / "job", {"ROCR_VISIBLE_DEVICES": "2,3", "AUTONMI_VLLM_ENV": pairs})
    try:
        until_ready(proc, fleet)
        ports = sorted(int(line.rsplit(":", 1)[1]) for line in (fleet / "endpoints").read_text().splitlines())
    finally:
        out = stop(proc, fleet)
    calls = served(log)
    assert [env["ROCR_VISIBLE_DEVICES"] for _, env in calls] == ["2", "3"]
    assert all(env["HIP_VISIBLE_DEVICES"] == "0" and env["HF_HUB_OFFLINE"] == "1" for _, env in calls)
    assert sorted(int(env["VLLM_PORT"]) for _, env in calls) == [p + 1 for p in ports]
    assert all(env["OTHER"] == "x" for _, env in calls)
    for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "VLLM_PORT", "HF_HUB_OFFLINE"):
        assert f"AUTONMI_VLLM_ENV: the job sets {name} itself" in out
    assert "OTHER itself" not in out

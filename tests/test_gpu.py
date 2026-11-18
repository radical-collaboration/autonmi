"""The model job's GPU vendors (jobs/gpu.sh) and the GPU log the campaign reads.

There is no AMD GPU here: the AMD samples are copied from AMD's documentation, and the vendor's
tools are stand-ins on PATH that print them. The NVIDIA samples are nvidia-smi's own, from a model
job on an RTX PRO 6000 Blackwell.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from rascal.launch.campaign import gpu_summary
from rascal.telemetry.gpu import read_gpu_log

REPO = Path(__file__).resolve().parents[1]
GPU_SH = REPO / "jobs" / "gpu.sh"
BASH = shutil.which("bash")


def _bash_ok() -> bool:
    if BASH is None:
        return False
    out = subprocess.run([BASH, "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True, check=False)
    return out.returncode == 0 and int(out.stdout.strip() or 0) >= 4


needs_bash = pytest.mark.skipif(not _bash_ok(), reason="needs bash 4 or later")


def fake_tools(tmp_path: Path, **tools: str) -> Path:
    """A directory of stand-in commands: name -> what it prints."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, output in tools.items():
        (bin_dir / f"{name}.out").write_text(output)
        script = bin_dir / name
        script.write_text(f'#!/bin/sh\necho "$0 $*" >> "{bin_dir}/calls"\ncat "{bin_dir}/{name}.out"\n')
        script.chmod(0o755)
    return bin_dir


def gpu_sh(bin_dir: Path, script: str, **env: str) -> str:
    """Run `script` after sourcing jobs/gpu.sh, with only `bin_dir` and the system's tools on PATH."""
    base = {k: v for k, v in os.environ.items() if not k.endswith("VISIBLE_DEVICES") and not k.startswith("RASCAL_GPU")}
    base["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    out = subprocess.run(
        [BASH, "-c", f'set -u; source "{GPU_SH}"; {script}'],
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout


@needs_bash
def test_nvidia_is_found_and_each_server_gets_its_gpus_in_cuda_visible_devices(tmp_path):
    b = fake_tools(tmp_path, **{"nvidia-smi": "0, NVIDIA RTX PRO 6000 Blackwell, 97887 MiB\n"})
    out = gpu_sh(b, 'echo "$RASCAL_GPU_VENDOR"; gpu_devices; gpu_visible 1; gpu_inventory', CUDA_VISIBLE_DEVICES="0,1")
    assert out.splitlines() == [
        "nvidia",
        "0,1",
        "CUDA_VISIBLE_DEVICES=1",
        "0, NVIDIA RTX PRO 6000 Blackwell, 97887 MiB",
    ]
    # the inventory asks nvidia-smi exactly what the model job asked before
    calls = (b / "calls").read_text()
    assert "--query-gpu=index,name,memory.total --format=csv,noheader" in calls


@needs_bash
def test_nvidia_wins_when_both_vendors_tools_are_present_unless_told(tmp_path):
    b = fake_tools(tmp_path, **{"nvidia-smi": "", "amd-smi": ""})
    assert gpu_sh(b, 'echo "$RASCAL_GPU_VENDOR"') == "nvidia\n"
    assert gpu_sh(b, 'echo "$RASCAL_GPU_VENDOR"', RASCAL_GPU_VENDOR="amd") == "amd\n"


@needs_bash
def test_amd_takes_the_jobs_gpus_from_rocr_visible_devices(tmp_path):
    b = fake_tools(tmp_path, **{"amd-smi": ""})
    out = gpu_sh(
        b,
        'echo "$RASCAL_GPU_VENDOR $RASCAL_GPU_SMI"; gpu_devices',
        ROCR_VISIBLE_DEVICES="4,5",
        CUDA_VISIBLE_DEVICES="0,1",
    )
    assert out.splitlines() == ["amd amd-smi", "4,5"]
    # without ROCR_VISIBLE_DEVICES, HIP's variable, then CUDA's (which HIP also reads), then GPU 0
    assert gpu_sh(b, "gpu_devices", HIP_VISIBLE_DEVICES="2,3", CUDA_VISIBLE_DEVICES="0") == "2,3\n"
    assert gpu_sh(b, "gpu_devices", CUDA_VISIBLE_DEVICES="1") == "1\n"
    assert gpu_sh(b, "gpu_devices") == "0\n"


@needs_bash
def test_an_amd_server_gets_its_gpus_in_rocr_and_sees_them_from_zero_in_hip_and_cuda(tmp_path):
    b = fake_tools(tmp_path, **{"amd-smi": ""})
    assert gpu_sh(b, "gpu_visible 5").split() == [
        "ROCR_VISIBLE_DEVICES=5", "HIP_VISIBLE_DEVICES=0", "CUDA_VISIBLE_DEVICES=0"
    ]  # fmt: skip
    assert gpu_sh(b, "gpu_visible 4,5").split() == [
        "ROCR_VISIBLE_DEVICES=4,5", "HIP_VISIBLE_DEVICES=0,1", "CUDA_VISIBLE_DEVICES=0,1"
    ]  # fmt: skip


@needs_bash
def test_rocm_smi_when_amd_smi_is_missing(tmp_path):
    b = fake_tools(tmp_path, **{"rocm-smi": ""})
    assert gpu_sh(b, 'echo "$RASCAL_GPU_VENDOR $RASCAL_GPU_SMI"') == "amd rocm-smi\n"


@needs_bash
def test_the_model_job_uses_the_switch_and_names_no_vendor_itself():
    model = (REPO / "jobs" / "model.sh").read_text()
    code = "\n".join(line for line in model.splitlines() if not line.lstrip().startswith("#"))
    assert "jobs/gpu.sh" in code
    for vendor_specific in ("nvidia-smi", "amd-smi", "rocm-smi", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        assert vendor_specific not in code, vendor_specific
    subprocess.run([BASH, "-n", str(REPO / "jobs" / "model.sh")], check=True)
    subprocess.run([BASH, "-n", str(GPU_SH)], check=True)


# nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1,
# from a model job on one RTX PRO 6000 Blackwell (Qwen3-8B on vLLM 0.19.1)
NVIDIA_LOG = """\
2026/11/18 01:36:40.471, 0, 0, 3
2026/11/18 01:36:41.472, 0, 100, 86269
2026/11/18 01:36:42.472, 0, 0, 86269
2026/11/18 01:36:43.472, 0, 79, 86483
2026/11/18 01:36:54.474, 0, 99, 88677
"""


def _gpu_summary_before(path, t0, t1):
    """gpu_summary as it was, reading nvidia-smi's log only: the NVIDIA path must give the same."""
    from datetime import datetime

    util, mem = {}, {}
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            gpu, u, m = parts[1], float(parts[2]), float(parts[3])
        except ValueError:
            continue
        if t0 <= ts <= t1:
            util.setdefault(gpu, []).append(u)
            mem.setdefault(gpu, []).append(m)
    return {
        gpu: {
            "samples": len(us),
            "utilization_mean_percent": round(sum(us) / len(us), 1),
            "utilization_p50_percent": sorted(us)[len(us) // 2],
            "busy_share": round(sum(1 for u in us if u > 0) / len(us), 3),
            "memory_used_max_mib": max(mem[gpu]),
        }
        for gpu, us in util.items()
        if us
    }


def test_nvidia_smis_log_reads_as_before(tmp_path):
    log = tmp_path / "gpu.csv"
    log.write_text(NVIDIA_LOG + "a line cut sho\n2026/11/18 01:36:55.474, 1, 50, 1000\n")
    samples = read_gpu_log(log)
    assert [(g, u, m) for _, g, u, m in samples[:2]] == [("0", 0.0, 3.0), ("0", 100.0, 86269.0)]
    assert len(samples) == 6
    t0, t1 = samples[1][0], samples[-1][0]
    assert gpu_summary(str(log), t0, t1) == _gpu_summary_before(log, t0, t1)
    s = gpu_summary(str(log), t0, t1)
    assert s["0"] == {
        "samples": 4, "utilization_mean_percent": 69.5, "utilization_p50_percent": 99.0, "busy_share": 0.75,
        "memory_used_max_mib": 88677.0,
    }  # fmt: skip
    assert gpu_summary(str(tmp_path / "missing.csv"), t0, t1) is None and gpu_summary(None, t0, t1) is None

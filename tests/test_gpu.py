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
from rascal.telemetry.gpu import parse_gpu_log as parse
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


# AMD. AMD's documentation shows `amd-smi monitor` only as a table. This one is verbatim from the
# amd-smi changelog (ROCm 6.1.0, `amd-smi monitor -ptumv`, eight MI300X):
# https://rocm.docs.amd.com/projects/amdsmi/en/latest/reference/changelog.html
AMD_SMI_DOC_TABLE = """\
GPU  POWER  GPU_TEMP  MEM_TEMP  GFX_UTIL  GFX_CLOCK  MEM_UTIL  MEM_CLOCK  VRAM_USED  VRAM_TOTAL
  0  171 W     32 °C     33 °C       0 %    114 MHz       0 %    900 MHz     283 MB   196300 MB
  1  175 W     33 °C     34 °C       0 %    113 MHz       0 %    900 MHz     283 MB   196300 MB
  2  177 W     31 °C     33 °C       0 %    113 MHz       0 %    900 MHz     283 MB   196300 MB
  3  172 W     33 °C     32 °C       0 %    113 MHz       0 %    900 MHz     283 MB   196300 MB
  4  178 W     32 °C     32 °C       0 %    113 MHz       0 %    900 MHz     284 MB   196300 MB
  5  176 W     33 °C     35 °C       0 %    113 MHz       0 %    900 MHz     283 MB   196300 MB
  6  176 W     32 °C     32 °C       0 %    113 MHz       0 %    900 MHz     283 MB   196300 MB
  7  175 W     34 °C     32 °C       0 %    113 MHz       0 %    900 MHz     283 MB   196300 MB
"""
# The job asks for CSV (`amd-smi monitor --gfx --vram-usage --csv --watch 1`), of which AMD's
# documentation has no sample. These carry the table's values (GFX_UTIL, GFX_CLOCK, VRAM_USED,
# VRAM_TOTAL) under the CSV keys in AMD's source (amdsmi_cli, amdsmi_commands.py and
# amdsmi_logger.py): ROCm 6.2 writes `gpu,gfx,gfx_clock,vram_used,vram_total`; ROCm 7.2 in watch
# mode writes `timestamp` (epoch seconds) first, an `xcp` column, `gfx_clk`, and with
# `--vram-usage` also `vram_free` and `vram_percent`, its header again every second, CR LF line
# ends, a blank line after each block, and a first line asking for Ctrl-C. Whether the CSV's values
# carry units is not documented, so both forms are here.
_ROWS = [(g, 114 if g == 0 else 113, 284 if g == 4 else 283) for g in range(8)]
AMD_SMI_CSV_62 = "gpu,gfx,gfx_clock,vram_used,vram_total\n" + "".join(
    f"{g},0,{clk},{used},196300\n" for g, clk, used in _ROWS
)
AMD_SMI_CSV_62_UNITS = "gpu,gfx,gfx_clock,vram_used,vram_total\n" + "".join(
    f"{g},0 %,{clk} MHz,{used} MB,196300 MB\n" for g, clk, used in _ROWS
)


def amd_smi_watch_72(times: list[int]) -> str:
    out = "'CTRL' + 'C' to stop watching output:\r\n"
    for t in times:
        out += "timestamp,gpu,xcp,gfx,gfx_clk,vram_used,vram_free,vram_total,vram_percent\r\n"
        for g, clk, used in _ROWS:
            out += f"{t},{g},0,0,{clk},{used},{196300 - used},196300,{round(used / 196300 * 100, 2)}\r\n"
        out += "\r\n"
    return out


# rocm-smi --showuse --showmemuse --showmeminfo vram --csv: AMD documents no sample either. The
# column labels are rocm_smi.py's (header `device,...`, rows `card<N>,...`, memory in bytes); the
# values are the table's, in bytes.
ROCM_SMI_CSV = (
    "device,GPU use (%),GPU Memory Allocated (VRAM%),GPU Memory Read/Write Activity (%),"
    "VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
    + "".join(f"card{g},0,0,0,{196300 * 2**20},{used * 2**20}\n" for g, _, used in _ROWS)
)


def stamped(text: str, when: str = "2026/11/18 06:00:00") -> str:
    """What the job's sampler writes: each non-empty line stamped with the time it was read."""
    return "".join(f"{when}, {line}\n" for line in text.replace("\r\n", "\n").splitlines() if line)


def _expect_eight(samples):
    assert [(g, u, m) for _, g, u, m in samples] == [(str(g), 0.0, float(used)) for g, _, used in _ROWS]


def test_amd_smi_csv_reads_with_or_without_units():
    _expect_eight(parse(stamped(AMD_SMI_CSV_62)))
    _expect_eight(parse(stamped(AMD_SMI_CSV_62_UNITS)))


def test_amd_smi_watch_mode_uses_its_own_time_and_its_repeated_headers():
    samples = parse(stamped(amd_smi_watch_72([1763445600, 1763445601])))
    assert len(samples) == 16
    _expect_eight(samples[:8])
    assert {t for t, *_ in samples[:8]} == {1763445600.0} and {t for t, *_ in samples[8:]} == {1763445601.0}


def test_rocm_smis_csv_reads_in_mib():
    _expect_eight(parse(stamped(ROCM_SMI_CSV)))


def test_the_table_and_na_lines_are_skipped_not_misread():
    assert parse(stamped(AMD_SMI_DOC_TABLE)) == []
    # partitions without their own counters (CPX mode) show N/A, as in AMD's MI300X sample
    na = "gpu,gfx,gfx_clock,vram_used,vram_total\n0,0,1427,307,196608\n1,N/A,N/A,512,49152\n"
    assert [(g, u, m) for _, g, u, m in parse(stamped(na))] == [("0", 0.0, 307.0)]


def test_units_in_the_value_or_the_header_are_converted_to_mib():
    log = "gpu,gfx,vram_used\n0,50 %,1.5 GB\n1,25,2048 MiB\n"
    assert [(g, u, m) for _, g, u, m in parse(stamped(log))] == [("0", 50.0, 1536.0), ("1", 25.0, 2048.0)]


@needs_bash
def test_the_amd_sampler_stamps_amd_smis_watch_output_and_the_summary_reads_it(tmp_path):
    b = fake_tools(tmp_path, **{"amd-smi": amd_smi_watch_72([1763445600, 1763445601, 1763445602])})
    log = tmp_path / "gpu.csv"
    log.write_text(gpu_sh(b, "gpu_sampler"))
    lines = log.read_text().splitlines()
    assert all("\r" not in line for line in lines) and lines[1].endswith(
        ", timestamp,gpu,xcp,gfx,gfx_clk,vram_used,vram_free,vram_total,vram_percent"
    )
    calls = (b / "calls").read_text()
    assert "monitor --gfx --vram-usage --csv --watch 1" in calls
    s = gpu_summary(str(log), 1763445600, 1763445602)
    assert sorted(s) == [str(g) for g in range(8)]
    assert s["4"] == {
        "samples": 3, "utilization_mean_percent": 0.0, "utilization_p50_percent": 0.0, "busy_share": 0.0,
        "memory_used_max_mib": 284.0,
    }  # fmt: skip
    assert gpu_summary(str(log), 1763445601, 1763445601)["0"]["samples"] == 1  # the window, by amd-smi's time


def submit(tmp_path: Path, local_env: str, *args: str) -> list[str]:
    """`jobs/submit ARGS` with a stand-in sbatch that prints its arguments, one per line."""
    jobs = tmp_path / "repo" / "jobs"
    shutil.copytree(REPO / "jobs", jobs)
    (jobs / "local.env").write_text(local_env)
    b = tmp_path / "sbin"
    b.mkdir()
    (b / "sbatch").write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done\n')
    (b / "sbatch").chmod(0o755)
    # GNU realpath's -m, which the clusters have and macOS lacks; the paths given here are absolute
    (b / "realpath").write_text('#!/bin/sh\n[ "$1" = -m ] && shift\necho "$1"\n')
    (b / "realpath").chmod(0o755)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}"}
    out = subprocess.run([BASH, str(jobs / "submit"), *args], env=env, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


LOCAL_ENV = "SLURM_ACCOUNT=acct\nSLURM_CPU_PARTITION=cpu\nSLURM_GPU_PARTITION=gpu\nSLURM_GPU_GRES=gpu:1\n"


@needs_bash
def test_submit_node_runs_the_servers_and_a_campaign_in_one_gpu_job(tmp_path):
    a = submit(
        tmp_path, LOCAL_ENV, "node", str(tmp_path / "run"), str(tmp_path / "fleet"), "-c", "64", "--", "--agents", "9"
    )
    assert a[:4] == ["-A", "acct", "-p", "gpu"] and "--gres=gpu:1" in a and "-c" in a
    i = next(k for k, v in enumerate(a) if v.endswith("jobs/node.sh"))
    assert a[i + 1 :] == [str(tmp_path / "run"), str(tmp_path / "fleet"), "--agents", "9"]
    assert (tmp_path / "run").is_dir() and (tmp_path / "fleet").is_dir()


@needs_bash
def test_submit_takes_gpus_in_place_of_the_default_gres_or_none_at_all(tmp_path):
    a = submit(tmp_path, LOCAL_ENV, "model", str(tmp_path / "fleet"), "--gpus=8")
    assert "--gpus=8" in a and not any(v.startswith("--gres") for v in a)
    (tmp_path / "repo").rename(tmp_path / "repo-1")
    (tmp_path / "sbin").rename(tmp_path / "sbin-1")
    a = submit(tmp_path, LOCAL_ENV.replace("gpu:1", ""), "model", str(tmp_path / "fleet"))
    assert not any(v.startswith("--gres") for v in a)

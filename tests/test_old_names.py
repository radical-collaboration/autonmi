"""The demo's old names still work, with a warning: the `rascal` package (now `autonmi.demo`),
`rascal-launch` and `jobs/rascal_launch.py` (now `autonmi-launch` and `jobs/autonmi_launch.py`), and the
`RASCAL_*` variables (now `AUTONMI_*`), read when the new ones are unset."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _python(code: str, env: dict | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), **(env or {})}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)


def test_import_rascal_gives_the_demos_modules_themselves():
    out = _python(
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    import rascal.store, rascal.config\n"
        "    from rascal.launch import runtime\n"
        "import autonmi.demo.store, autonmi.demo.config, autonmi.demo.launch.runtime\n"
        "assert rascal.store is autonmi.demo.store and rascal.config is autonmi.demo.config\n"
        "assert runtime is autonmi.demo.launch.runtime\n"
        "assert rascal.config.Benchmark is autonmi.demo.config.Benchmark\n"
        "assert rascal.store.__name__ == 'autonmi.demo.store'\n"
        "print(sum(issubclass(x.category, FutureWarning) and 'autonmi.demo' in str(x.message) for x in w))\n"
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.strip() == "1"  # one warning, at the first import


def test_python_m_runs_a_module_by_its_old_name():
    out = subprocess.run(
        [sys.executable, "-m", "rascal.launch", "--help"],
        capture_output=True, text=True, check=False, env={**os.environ, "PYTHONPATH": str(REPO / "src")},
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-3000:]
    assert "usage" in out.stdout.lower()


def test_old_variables_are_read_when_the_new_ones_are_unset():
    from autonmi.demo import adopt_old_names

    env = {"RASCAL_RUNS": "/old", "RASCAL_COMMIT": "abc", "AUTONMI_COMMIT": "def"}
    assert adopt_old_names(env) == ["RASCAL_RUNS"]
    assert env["AUTONMI_RUNS"] == "/old" and env["AUTONMI_COMMIT"] == "def"
    assert adopt_old_names({"AUTONMI_RUNS": "/new"}) == []


def test_old_variables_in_the_job_scripts():
    script = (
        "RASCAL_VENV=/old/venv; export RASCAL_RUNS=/old/runs; AUTONMI_TP=2; RASCAL_TP=1\n"
        f"source {REPO / 'jobs' / 'old_names.sh'}\n"
        "echo $AUTONMI_VENV $AUTONMI_RUNS $AUTONMI_TP\n"
        "bash -c 'echo ${AUTONMI_RUNS:-unset} ${AUTONMI_VENV:-unset}'\n"
    )
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split("\n")[:2] == ["/old/venv /old/runs 2", "/old/runs unset"], out.stdout
    assert "RASCAL_VENV is now AUTONMI_VENV" in out.stderr and "RASCAL_TP" not in out.stderr


def test_an_old_array_in_the_job_scripts_keeps_every_element():
    script = (
        "RASCAL_DRAGON_ARGS=(-t tcp --network-prefix '^(eth|ib)\\w*$')\n"
        f"source {REPO / 'jobs' / 'old_names.sh'}\n"
        "printf '%s\\n' \"${AUTONMI_DRAGON_ARGS[@]}\"\n"
    )
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["-t", "tcp", "--network-prefix", "^(eth|ib)\\w*$"], out.stdout
    assert "RASCAL_DRAGON_ARGS is now AUTONMI_DRAGON_ARGS" in out.stderr


def test_rascal_launch_is_autonmi_launch(capsys):
    import pytest

    from autonmi.demo.launch import cli

    with pytest.raises(SystemExit) as stop:
        cli.old_name_main(["--help"])
    assert stop.value.code == 0
    captured = capsys.readouterr()
    assert "rascal-launch is now autonmi-launch" in captured.err and "usage" in captured.out.lower()
    out = subprocess.run(
        [sys.executable, str(REPO / "jobs" / "rascal_launch.py"), "--help"],
        capture_output=True, text=True, check=False, env={**os.environ, "PYTHONPATH": str(REPO / "src")},
    )  # fmt: skip
    assert out.returncode == 0 and "jobs/autonmi_launch.py" in out.stderr, out.stderr[-2000:]

"""AUTONMI's framework: the screening and fusion mini-apps end to end, locally, with stub models.

They need Flowgentic's loop and task tools on an AsyncFlow engine (stride-research/flowgentic#153
and #154, not released yet), AsyncFlow with the joinable shutdown, and workflow-mini-apps' MiniApp;
they are skipped where those are missing, as in CI on Flowgentic 0.5.1.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


def _missing(*modules: str) -> list[str]:
    out = []
    for m in modules:
        try:
            if importlib.util.find_spec(m) is None:
                out.append(m)
        except ModuleNotFoundError:
            out.append(m)
    return out


NEEDS = _missing("flowgentic.loop", "wfMiniAPI.api", "radical.asyncflow")
pytestmark = pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}")

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _run(example: str, *args: str) -> int:
    """One mini-app run in a process of its own, as in production: OpenTelemetry's providers are set
    once per process."""
    return subprocess.run(
        [sys.executable, str(EXAMPLES / example / "miniapp.py"), *args], check=False, timeout=600
    ).returncode


def test_screening_two_populations_verify_and_assemble(tmp_path):
    rc = _run(
        "screening", "--agents", "30", "--populations", "2", "--workers", "4", "--lookup-calls", "0",
        "--sim-median", "0.01", "--no-burn", "--stagger-interval", "0.01", "--run-dir", str(tmp_path),
    )  # fmt: skip
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert rc == 0, summary["checks"]
    assert summary["agents"] == 30 and summary["populations"] == 2
    assert {c["name"] for c in summary["checks"] if c["ok"]} >= {
        "miniapp_report_complete",
        "population_checkpoints_complete",
        "simulation_tasks_match_the_application",
        "fleet_calls_match_the_rows",
        "application_checks_pass",
    }


@pytest.mark.skipif(bool(_missing("fusion_miniapp")), reason="needs fusion_miniapp")
def test_fusion_as_scripted_agents(tmp_path):
    assert _run("fusion", "--agents", "12", "--populations", "2", "--run-dir", str(tmp_path)) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["simulations"] == 24 and summary["model_calls"] == 36


def _contract_check():
    """workflow-mini-apps' own contract check, from the clone wfMiniAPI is installed from."""
    spec = importlib.util.find_spec("wfMiniAPI")
    script = Path(spec.origin).resolve().parents[2] / "tests" / "equivalence" / "contract_check.py"
    if not script.exists():
        pytest.skip(f"needs workflow-mini-apps' tests: {script}")
    sys.path.insert(0, str(script.parent))
    try:
        mod_spec = importlib.util.spec_from_file_location("contract_check", script)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(script.parent))
    return module


@pytest.mark.parametrize("example", ["screening", "fusion"])
def test_examples_have_the_mini_app_shape(example):
    """Each example passes the script-shape check that workflow-mini-apps applies to its own."""
    assert _contract_check().check_example(EXAMPLES / example / "miniapp.py") == []

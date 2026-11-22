"""The conformance kit: the toy and screening conform, and each broken definition is caught by the
check of the clause it breaks."""

from __future__ import annotations

import importlib.util
import subprocess
import sys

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


NEEDS = _missing("flowgentic.loop", "flowgentic.telemetry", "wfMiniAPI.api", "radical.asyncflow")
pytestmark = pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}")


def _runs(report) -> set[str]:
    return {f.run for f in report.findings if not f.skipped}


def test_the_toy_conforms(tmp_path):
    from autonmi.conformance import conform

    report = conform("autonmi.conformance.toy:definition", run_dir=tmp_path, stable=("result",))
    assert report.ok, report.text()
    assert _runs(report) >= {"static", "one", "two", "suspended", "two vs one", "suspended vs one"}
    assert (tmp_path / "conformance.json").exists()


def test_screening_conforms(tmp_path):
    from autonmi.conformance import conform

    report = conform("autonmi.apps.screening.conformance:definition", run_dir=tmp_path, stable=("sims", "analyses"))
    assert report.ok, report.text()
    assert _runs(report) >= {"static", "one", "two", "suspended"}


@pytest.mark.live
def test_screening_with_lookups_conforms(tmp_path):
    """The tool path: MCP servers on 127.0.0.1 and a tool service per population."""
    from autonmi.conformance import conform

    report = conform(
        "autonmi.apps.screening.conformance:definition_with_lookups",
        run_dir=tmp_path,
        agents=12,
        runs=("one", "two"),
        stable=("sims",),
    )
    assert report.ok, report.text()


def test_the_command_line(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "autonmi.conformance", "autonmi.conformance.toy:definition", "--agents", "8",
         "--runs", "one", "--run-dir", str(tmp_path)],
        capture_output=True, text=True, check=False, timeout=600,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert proc.stdout.startswith("AUTONMI conformance: autonmi.conformance.toy:definition, 8 agents: ok")


# (factory in tests/broken_toys.py, runs, the run where the failure shows, the check, its clause, who fixes it)
BROKEN = [
    ("missing_row", ("one",), "one", "one row per agent", "A7", "application"),
    ("reserved_field", ("one",), "one", "no row sets a field AUTONMI adds", "R3", "application"),
    ("wrong_simulations", ("one",), "one", "simulations counts the agent's tasks", "R2", "application"),
    ("changing_ids", (), "static", "agents() gives the same unique ids", "A2", "application"),
    ("unpicklable_definition", ("one",), "static", "the definition pickles", "A1", "application"),
    ("local_task_function", ("one",), "static", "task tools' functions live at a module's top level", "A1", "application"),
    ("unpicklable_state", ("one", "suspended"), "suspended", "every agent ends done and finished", "G1", "application"),
    ("population_stub", ("one", "two"), "two vs one", "each agent's end and result are the same", "A6", "application"),
    ("not_rerunnable", ("one",), "one", "a completed task runs again for the same call", "F5.4", "application"),
]  # fmt: skip


@pytest.mark.parametrize(("factory", "runs", "where", "check", "clause", "fix"), BROKEN, ids=[b[0] for b in BROKEN])
def test_the_kit_catches(tmp_path, factory, runs, where, check, clause, fix):
    from autonmi.conformance import CLAUSES, conform

    report = conform(f"broken_toys:{factory}", run_dir=tmp_path, agents=8, runs=runs)
    assert not report.ok
    caught = [f for f in report.failures if f.run == where and check in f.name]
    assert caught, report.text()
    assert caught[0].clause == clause and caught[0].fix == fix, caught[0]
    text = report.text()
    assert text.splitlines()[1].startswith("FAIL") and CLAUSES[clause] in text


def test_what_only_the_kit_finds(tmp_path):
    """Broken in ways a local run cannot show: the definition does not pickle (Dragon would fail),
    and a state that does not pickle (only a suspension saves it). Their local runs pass."""
    from autonmi.conformance import conform

    report = conform("broken_toys:unpicklable_state", run_dir=tmp_path / "state", agents=8, runs=("one", "suspended"))
    assert all(f.ok for f in report.findings if f.run in ("static", "one")), report.text()
    assert any(not f.ok for f in report.findings if f.run == "suspended")
    report = conform("broken_toys:unpicklable_definition", run_dir=tmp_path / "definition", agents=8, runs=("one",))
    assert all(f.ok for f in report.findings if f.run == "one"), report.text()
    assert [f.name for f in report.failures] == ["the definition pickles, and unpickles in a new process"]


def test_a_run_directory_is_used_once(tmp_path):
    from autonmi.conformance import conform

    conform("autonmi.conformance.toy:definition", run_dir=tmp_path, agents=4, runs=())
    with pytest.raises(ValueError, match="already holds the kit's runs"):
        conform("autonmi.conformance.toy:definition", run_dir=tmp_path, agents=4, runs=())

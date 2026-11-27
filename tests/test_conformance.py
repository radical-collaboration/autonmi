"""The conformance kit: the two toys conform, and each broken definition is caught by the check of
the clause it breaks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest


def _runs(report) -> set[str]:
    return {f.run for f in report.findings if not f.skipped}


def test_the_toy_conforms(tmp_path):
    from autonmi.conformance import conform

    report = conform("autonmi.conformance.toy:definition", run_dir=tmp_path, stable=("result",))
    assert report.ok, report.text()
    assert _runs(report) >= {"static", "one", "two", "suspended", "two vs one", "suspended vs one"}
    assert (tmp_path / "conformance.json").exists()


def test_the_tool_calling_toy_conforms(tmp_path):
    from autonmi.conformance import conform

    report = conform("autonmi.conformance.toy:tool_definition_without_lookups", run_dir=tmp_path, stable=("result",))
    assert report.ok, report.text()
    assert _runs(report) >= {"static", "one", "two", "suspended", "two vs one", "suspended vs one"}


@pytest.mark.live
def test_the_tool_calling_toy_with_lookups_conforms(tmp_path):
    """The tool path: MCP servers on 127.0.0.1 and a tool service per population."""
    from autonmi.conformance import conform

    report = conform(
        "autonmi.conformance.toy:tool_definition", run_dir=tmp_path, agents=12, runs=("one", "two"), stable=("result",)
    )
    assert report.ok, report.text()
    assert json.loads((tmp_path / "two" / "services" / "toolservice-0.json").read_text())["ok"] == {"lookup": 6}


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
    ("missing_row", ("one",), "one", "one row per agent", "C13", "application"),
    ("reserved_field", ("one",), "one", "no row sets a field AUTONMI adds", "C16", "application"),
    ("wrong_simulations", ("one",), "one", "simulations counts the agent's tasks", "C15", "application"),
    ("changing_ids", (), "static", "agents() gives the same unique ids", "C4", "application"),
    ("unpicklable_definition", ("one",), "static", "the definition pickles", "C3", "application"),
    ("local_task_function", ("one",), "static", "task tools' functions live at a module's top level", "C3", "application"),
    ("unpicklable_state", ("one", "suspended"), "suspended", "every agent ends done", "C18", "application"),
    ("population_stub", ("one", "two"), "two vs one", "each agent's end and result are the same", "C6", "application"),
    ("not_rerunnable", ("one",), "one", "a completed task runs again for the same call", "C7", "application"),
    ("done_without_result", ("one",), "one", "every agent ends done and finished", "C18", "application"),
    ("no_services", (), "static", "the definition has every member the kit needs", "C1", "application"),
]  # fmt: skip


@pytest.mark.parametrize(("factory", "runs", "where", "check", "clause", "fix"), BROKEN, ids=[b[0] for b in BROKEN])
def test_the_kit_catches(tmp_path, factory, runs, where, check, clause, fix):
    from autonmi.conformance import conform
    from autonmi.conformance._checks import CLAUSES

    report = conform(f"broken_toys:{factory}", run_dir=tmp_path, agents=8, runs=runs)
    assert not report.ok
    caught = [f for f in report.failures if f.run == where and check in f.name]
    assert caught, report.text()
    assert caught[0].clause == clause and caught[0].fix == fix, caught[0]
    text = report.text()
    assert text.splitlines()[1].startswith("FAIL") and f"{clause}: {CLAUSES[clause]}" in text
    cited = {c.strip() for f in report.findings for c in f.clause.split(",") if c.strip()}
    assert cited <= set(CLAUSES), cited - set(CLAUSES)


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


def test_conform_checks_its_arguments_before_any_step(tmp_path):
    from autonmi.conformance import conform

    with pytest.raises(ValueError, match="unknown run 'three'"):
        conform("autonmi.conformance.toy:definition", run_dir=tmp_path, runs=("one", "three"))
    with pytest.raises(ValueError, match="dragon is 'yes'"):
        conform("autonmi.conformance.toy:definition", run_dir=tmp_path, dragon="yes")
    assert not any(tmp_path.iterdir())


def test_the_campaigns_own_checks_are_not_the_applications(tmp_path):
    """every_done_agent_has_its_result is the campaign's check, so its failure is not blamed on the
    application's checks (C17)."""
    from autonmi.conformance import conform

    report = conform("broken_toys:done_without_result", run_dir=tmp_path, agents=8, runs=("one",))
    own = [f for f in report.failures if f.name == "the application's own checks pass"]
    assert own and "every_sum_is_right" in own[0].detail, report.text()
    assert "every_done_agent_has_its_result" not in own[0].detail, report.text()
    theirs = [f for f in report.failures if f.name == "AUTONMI's checks of the run pass"]
    assert theirs and "every_done_agent_has_its_result" in theirs[0].detail, report.text()


def test_an_agent_without_simulations_conforms(tmp_path):
    """A scripted agent with no simulation tool: the kit checks it, and has no task to run again."""
    from autonmi.conformance import conform

    report = conform("broken_toys:no_simulations", run_dir=tmp_path, agents=8, runs=("one", "suspended"))
    assert report.ok, report.text()
    rerun = [f for f in report.findings if f.name == "a completed task runs again for the same call"]
    assert rerun and rerun[0].skipped, rerun


def test_rows_of_a_run_that_broke_are_not_blamed_on_the_application(tmp_path):
    """When the run itself failed, missing rows and unfinished agents may be the framework's doing."""
    from autonmi.conformance._checks import RunResult, check_run, compare

    kit = tmp_path / "conformance"
    kit.mkdir()
    (kit / "run.json").write_text(json.dumps({"exit": 1, "error": "Traceback\nRuntimeError: the engine died\n"}))
    broke = check_run(tmp_path, "two", ["a0", "a1"], 1)
    rows = next(f for f in broke.findings if f.name == "one row per agent, in its population's file")
    assert not rows.ok and rows.fix == "either", rows
    base = RunResult("one", {"a0": {"status": "done"}, "a1": {"status": "done"}}, [])
    assert compare(base, broke, ()).fix == "either"


def test_a_step_past_its_time_is_stopped_with_its_children(tmp_path):
    """The kit stops a step's whole process group, and keeps what it wrote, stderr too."""
    from autonmi.conformance import _output_of

    pid_file = tmp_path / "child.pid"
    code = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "print('started', flush=True)\n"
        "print('an error', file=sys.stderr, flush=True)\n"
        "time.sleep(60)\n"
    )
    t0 = time.time()
    out = _output_of([sys.executable, "-c", code], dict(os.environ), tmp_path, 3, grace_s=2)
    assert time.time() - t0 < 30
    assert out.startswith("killed after 3 s") and "started" in out and "an error" in out, out
    child = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail(f"the step's child {child} is still running")


def test_a_dragon_step_runs_in_the_callers_session(tmp_path, monkeypatch):
    """Dragon's launcher started in a session of its own hangs before it runs its script: the kit
    starts a local step in a session of its own, and a Dragon step in the caller's."""
    import autonmi.conformance as kit

    seen = []

    class Started:
        def __init__(self, cmd, **kwargs):
            seen.append((cmd, kwargs))
            self.pid, self.returncode = 0, 0

        def communicate(self, timeout=None):
            return b"", b""

    monkeypatch.setattr(kit.subprocess, "Popen", Started)
    for dragon in (False, True):
        kit._step(["run", "--run-dir", str(tmp_path / f"dragon-{dragon}")], {}, tmp_path, 5, dragon=dragon)
    assert seen[1][0][1:4] == ["-m", "dragon", "-s"]
    assert [kwargs["start_new_session"] for _, kwargs in seen] == [True, False]


def test_a_dragon_step_past_its_time_is_interrupted_first(tmp_path):
    """In the caller's session only the step's own process is signalled: SIGINT first, on which
    Dragon's launcher stops the processes it started, and what it wrote is kept."""
    from autonmi.conformance import _output_of

    code = (
        "import sys, time\n"
        "print('started', flush=True)\n"
        "try:\n"
        "    time.sleep(60)\n"
        "except KeyboardInterrupt:\n"
        "    print('interrupted', file=sys.stderr, flush=True)\n"
    )
    t0 = time.time()
    out = _output_of([sys.executable, "-c", code], dict(os.environ), tmp_path, 3, grace_s=20, own_session=False)
    assert time.time() - t0 < 15  # it ended on SIGINT, not at the end of the grace
    assert out.startswith("killed after 3 s") and "started" in out and "interrupted" in out, out

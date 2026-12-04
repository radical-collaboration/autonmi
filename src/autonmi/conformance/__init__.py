"""Check an application's agent definition against AUTONMI's agent contract.

An application gives a factory: a top-level function of a number of agents and a run directory that
returns its definition, set up for its stub model. The kit imports the factory by its name:

    from autonmi.conformance import conform

    report = conform("my_app.autonmi:conformance_definition", run_dir=tmp_path, stable=("result",))
    assert report.ok, report.text()

or, from a shell, `python -m autonmi.conformance my_app.autonmi:conformance_definition`.

The kit checks the definition, runs it as a workflow mini-app with its stub (`RUNS`), and checks
each run's directory. A definition with `can_be_called` runs with calls between its agents on, in
every run. A failure names the clause it breaks, by its number on the docs' Agent
definitions page (such as `C13`), and who fixes it. The guide "Write an application" lists the checks.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from autonmi.conformance._checks import CLAUSES, Finding, RunResult, check_run, compare

__all__ = ["RUNS", "Finding", "Report", "conform"]

RUNS = ("one", "two", "suspended", "calls", "dragon")
"""The runs the kit can make, in its order: one population, two, one whose agents all suspend, two
whose agents call each other with few slots to answer calls (for a definition with `can_be_called`),
and two under Dragon."""
_POPULATIONS = {"one": 1, "two": 2, "suspended": 1, "calls": 2, "dragon": 2}
_CALLS_RUN = {"serving": 2}  # two called runs at a time per population, two more waiting: the rest are busy


@dataclass
class Report:
    """The kit's findings on one definition, and where each run's files are.

    Attributes:
        definition: The factory's name, `module:function`.
        agents: How many agents the factory was asked for, in every run.
        findings: Every check, in the order the kit made them.
        runs: Each run's directory (`dir`) and wall time in seconds (`wall_s`), by the run's name.
    """

    definition: str
    agents: int
    findings: list[Finding] = field(default_factory=list)
    runs: dict[str, dict] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Whether every check holds; a skipped check holds."""
        return all(f.ok for f in self.findings)

    @property
    def failures(self) -> list[Finding]:
        """The checks that do not hold, in the order the kit made them."""
        return [f for f in self.findings if not f.ok]

    def text(self) -> str:
        """Return the report as `python -m autonmi.conformance` prints it.

        The first line says whether every check holds. The failures follow, the application's first,
        then the framework's, then those either may cause: each with what was found, its clauses'
        numbers, and each clause's text. Then a line per check that holds (a skipped one with its
        clause and why), and each run's directory.
        """
        n, bad = len(self.findings), self.failures
        head = f"AUTONMI conformance: {self.definition}, {self.agents} agents: "
        lines = [head + ("ok" if not bad else f"FAIL ({len(bad)} of {n} checks)")]
        width = max((len(f.name) for f in self.findings), default=0)
        # what the application must fix first: the framework's failures and the rest often follow from it
        order = {"application": 0, "framework": 1, "either": 2}
        bad = sorted(bad, key=lambda f: order.get(f.fix, 3))
        for f in bad + [f for f in self.findings if f.ok]:
            mark = "FAIL" if not f.ok else ("skip" if f.skipped else "ok  ")
            parts = (f.clause, f.fix) if not f.ok else (f.clause,) if f.skipped else ()
            tag = f"[{', '.join(x for x in parts if x)}]" if any(parts) else ""
            lines.append(f"{mark}  {f.run:<20} {f.name:<{width}}  {tag}".rstrip())
            if not f.ok or f.skipped:
                if f.detail:
                    lines.append(f"      {f.detail}")
                for clause in (c.strip() for c in f.clause.split(",")):
                    if not f.ok and clause in CLAUSES:
                        lines.append(f"      {clause}: {CLAUSES[clause]}")
        for name, run in self.runs.items():
            lines.append(f"      {name}: {run.get('dir')} ({run.get('wall_s')} s)")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Return the report as `conformance.json` holds it, with `ok` beside the fields."""
        return {
            "definition": self.definition,
            "agents": self.agents,
            "ok": self.ok,
            "findings": [f.to_dict() for f in self.findings],
            "runs": self.runs,
        }


def _dragon_available() -> bool:
    """Return whether Dragon imports here and `AUTONMI_DRAGON_TEST=1` says this node can run it."""
    return importlib.util.find_spec("dragon") is not None and os.environ.get("AUTONMI_DRAGON_TEST") == "1"


def conform(
    definition: str,
    *,
    run_dir: str | Path,
    agents: int = 24,
    runs: tuple[str, ...] = RUNS,
    dragon: Literal["auto", "on", "off"] = "auto",
    stable: tuple[str, ...] = (),
    workers: int = 4,
    timeout_s: float = 600.0,
    population: dict | None = None,
    script: str | Path | None = None,
) -> Report:
    """Check the definition that a factory makes against the agent contract.

    The static checks run first, then each run of `runs`, each in a process of its own that imports
    the factory by its name, as Dragon's processes do. A step that outlasts its time is stopped, with
    every process it started.

    Args:
        definition: The factory's name, `module:function`: a top-level function of a number of agents
            and a run directory that returns the definition, set up for its stub model.
        run_dir: Where the kit writes each step's directory (`static`, and one per run) and the
            report, `conformance.json`. It must not hold an earlier call's runs.
        agents: How many agents the factory is asked for, in every run.
        runs: Which of `RUNS` to make; the static checks always run.
        dragon: The `dragon` run: `auto` makes it where Dragon imports and `AUTONMI_DRAGON_TEST=1`, and
            skips it elsewhere; `on` requires it, so its finding fails where Dragon is not available;
            `off` skips it.
        stable: Row fields, beside the kit's own, that must be the same in every run.
        workers: Simulation workers per population.
        timeout_s: Seconds the static checks may take, and each run's populations; a run's process
            gets 120 s more to end.
        population: More `PopulationConfig` fields for every run, such as an `executor`.
        script: The application's mini-app script, for workflow-mini-apps' check of its shape. The
            check is skipped where wfMiniAPI is not installed from a clone.

    Returns:
        The report, also written to `run_dir/conformance.json`.

    Raises:
        ValueError: `runs` names a run that is not in `RUNS`, `dragon` is not `auto`, `on` or `off`,
            or `run_dir` already holds the kit's runs.
    """
    unknown = [name for name in runs if name not in RUNS]
    if unknown:
        raise ValueError(f"unknown run {unknown[0]!r}: the runs are {RUNS}")
    if dragon not in ("auto", "on", "off"):
        raise ValueError(f"dragon is {dragon!r}: it is 'auto', 'on' or 'off'")
    root = Path(run_dir).resolve()
    used = [n for n in ("static", *RUNS) if (root / n).exists() and any((root / n).iterdir())]
    if used:
        raise ValueError(f"{root} already holds the kit's runs ({', '.join(used)}): give a new directory")
    root.mkdir(parents=True, exist_ok=True)
    report = Report(definition, agents)
    env = _env()

    static_dir = root / "static"
    out = _step(
        ["static", "--definition", definition, "--agents", str(agents), "--run-dir", str(static_dir)],
        env,
        root,
        timeout_s,
    )
    static = _json(static_dir / "static.json")
    if static is None:
        report.findings.append(
            Finding("static", "the static checks run", False, out.strip()[-1500:] or "no static.json", "C3", "either")
        )
        ids: list[str] = []
    else:
        report.findings += [Finding("static", **f) for f in static["findings"]]
        ids = static.get("ids") or []
    calls = bool(static and static.get("calls"))

    results: dict[str, RunResult] = {}
    for name in runs:
        if name == "calls" and not calls:
            report.findings.append(
                Finding(
                    "calls",
                    "the run whose agents call each other",
                    True,
                    "skipped: the definition has no can_be_called",
                    "C28",
                    skipped=True,
                )
            )
            continue
        if name == "dragon":
            if dragon == "off" or (dragon == "auto" and not _dragon_available()):
                report.findings.append(
                    Finding("dragon", "the run under Dragon", True, "skipped: no Dragon here", skipped=True)
                )
                continue
            if not _dragon_available():
                report.findings.append(
                    Finding(
                        "dragon",
                        "the run under Dragon",
                        False,
                        "dragon='on', but Dragon does not import here or AUTONMI_DRAGON_TEST is not 1",
                        fix="either",
                    )
                )
                continue
        rd = root / name
        args = [
            "run",
            "--definition", definition,
            "--agents", str(agents),
            "--populations", str(_POPULATIONS[name]),
            "--workers", str(workers),
            "--run-dir", str(rd),
            "--timeout", str(timeout_s),
            "--population", json.dumps(population or {}),
        ]  # fmt: skip
        if name == "one":
            args += ["--rerun", "2"]
        if name in ("suspended", "calls"):
            args += ["--max-live", str(max(1, agents // 4))]
        if name == "suspended":
            args += ["--suspend-all"]
        if calls:
            args += ["--calls", json.dumps(_CALLS_RUN if name == "calls" else {})]
        if name == "dragon":
            args += ["--runtime", "dragon"]
        t0 = time.time()
        output = _step(args, env, rd if rd.exists() else root, timeout_s + 120, dragon=name == "dragon")
        report.runs[name] = {"dir": str(rd), "wall_s": round(time.time() - t0, 1)}
        result = check_run(rd, name, ids, _POPULATIONS[name], suspended=name == "suspended", calls=calls, output=output)
        report.findings += result.findings
        results[name] = result

    base = results.get("one")
    if base is not None:
        for name, other in results.items():
            if name != "one":
                report.findings.append(compare(base, other, tuple(stable)))
    if script is not None:
        report.findings.append(_shape(Path(script)))
    report.findings.append(
        Finding(
            "contract",
            "an agent can resume in another process",
            True,
            "not checked: not required until a population's agents can resume elsewhere",
            "C12",
            skipped=True,
        )
    )
    (root / "conformance.json").write_text(json.dumps(report.to_dict(), indent=1, default=str) + "\n")
    return report


def _env() -> dict:
    """Return this process's environment, with its import path: each step imports what the caller does."""
    env = dict(os.environ)
    paths = [p for p in sys.path if p and Path(p).exists()]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _step(args: list[str], env: dict, cwd: Path, timeout_s: float, dragon: bool = False) -> str:
    """One of the kit's steps in a process of its own; its output (also kept in the step's folder)."""
    if dragon:
        cmd = [sys.executable, "-m", "dragon", "-s", str(Path(__file__).with_name("_run.py")), *args]
    else:
        cmd = [sys.executable, "-m", "autonmi.conformance._run", *args]
    cwd.mkdir(parents=True, exist_ok=True)
    output = _output_of(cmd, env, cwd, timeout_s, own_session=not dragon)
    run_dir = Path(args[args.index("--run-dir") + 1])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "kit-output.txt").write_text(output)
    return output


def _output_of(
    cmd: list[str], env: dict, cwd: Path, timeout_s: float, grace_s: float = 10.0, own_session: bool = True
) -> str:
    """Run `cmd` and return its output, stdout then stderr; past `timeout_s`, stop it and keep what it wrote.

    In a session of its own (`own_session`), its whole process group is stopped (SIGTERM, then
    SIGKILL after `grace_s`), so that no process it started keeps running or holds its output open.
    Dragon's launcher started in a session of its own hangs before it runs its script (seen with
    Dragon 0.15), so a Dragon step runs in the caller's session and only its own process is
    signalled: SIGINT first, on which Dragon stops the processes it started, then SIGTERM and SIGKILL.
    """
    proc = subprocess.Popen(
        cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=own_session
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return _text(out) + _text(err)
    except subprocess.TimeoutExpired:
        pass
    out = err = b""
    signals = (signal.SIGTERM, signal.SIGKILL) if own_session else (signal.SIGINT, signal.SIGTERM, signal.SIGKILL)
    for sig in signals:
        try:
            if own_session:
                os.killpg(proc.pid, sig)
            else:
                proc.send_signal(sig)
        except ProcessLookupError:
            pass
        try:
            out, err = proc.communicate(timeout=grace_s)
            break
        except subprocess.TimeoutExpired as exc:  # what it wrote so far
            out, err = exc.stdout or b"", exc.stderr or b""
    proc.kill()  # a process that left the group may still hold the pipes: stop reading them
    proc.wait()
    return f"killed after {timeout_s:.0f} s\n" + _text(out)[-3000:] + _text(err)[-3000:]


def _text(data) -> str:
    return data.decode(errors="replace") if isinstance(data, bytes) else (data or "")


def _shape(script: Path) -> Finding:
    """Check a mini-app script's shape with workflow-mini-apps' check, from the clone wfMiniAPI comes from."""
    spec = importlib.util.find_spec("wfMiniAPI")
    check = Path(spec.origin).resolve().parents[2] / "tests" / "equivalence" / "contract_check.py" if spec else None
    if check is None or not check.exists():
        return Finding(
            "script", "the mini-app script's shape", True, "skipped: no contract_check.py here", skipped=True
        )
    sys.path.insert(0, str(check.parent))
    try:
        mod_spec = importlib.util.spec_from_file_location("contract_check", check)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        problems = module.check_example(script)
    finally:
        sys.path.remove(str(check.parent))
    return Finding("script", "the mini-app script's shape", not problems, "; ".join(map(str, problems)))


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None

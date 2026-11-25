"""The conformance kit: checks an application's agent definition against AUTONMI's agent contract.

An application gives a factory, a top-level function of a number of agents and a run directory that
returns its definition, configured for its stub model:

    def conformance_definition(agents: int, run_dir: Path) -> MyDefinition: ...

and calls the kit with the factory's name:

    from autonmi.conformance import conform

    report = conform("my_app.autonmi:conformance_definition", run_dir=tmp_path, stable=("result",))
    assert report.ok, report.text()

or, from a shell, `python -m autonmi.conformance my_app.autonmi:conformance_definition`.

What it runs, each in a process of its own that imports the factory by its name, as Dragon's
processes do:
- **static:** the definition's members; `agents()` twice gives the same unique ids; the definition
  pickles and unpickles in a spawned process; `build` returns a `ToolAgent` or a `ScriptedAgent`;
  task functions live at a module's top level; the stub is a Flowgentic transport;
- **one:** the application as a workflow mini-app, one population, its stub model;
- **two:** the same, in two populations;
- **suspended:** one population, every task tool made to suspend its agent, and at most a quarter of
  the agents live at once;
- **dragon:** two populations under Dragon, where Dragon is (`dragon="auto"`: `dragon` imports and
  `AUTONMI_DRAGON_TEST=1`, on a node).

What it checks, from each run's directory: one row per agent, with `agent_id` and `finished`; no row
field AUTONMI adds set by the application; under the stub, every agent ends `done` and `finished`;
`simulations`, when given, equals the agent's tasks that completed; each population's engine ran
exactly its agents' tasks; Flowgentic's export complete (`flowgentic.telemetry`), a `chat` span per
call, model calls equal to the rows'; no agent in flight at the end; the run's `MiniApp` report
complete, with a part per population, and workflow-mini-apps' offline verifier agreeing; the
application's own checks and AUTONMI's; resume after suspension (every agent with a task suspended,
nothing left in the store); and each agent's end and result the same in every run (the `stable`
fields too).

It does not check real models, scale, resuming in another process, a worker that dies, or many
nodes; nor the rows of agents that fail or are cancelled (A7, R1, R2 hold whatever an agent's end),
since under the stub every agent ends done. Each failure names the clause of the contract it checks
and who fixes it: the application, the framework, or either (a missing row or an unfinished agent is
"either" when the run itself failed). A step that outlasts its time is stopped with every process it
started.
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

from autonmi.conformance._checks import CLAUSES, Finding, RunResult, check_run, compare

__all__ = ["CLAUSES", "RUNS", "Finding", "Report", "conform"]

RUNS = ("one", "two", "suspended", "dragon")
_POPULATIONS = {"one": 1, "two": 2, "suspended": 1, "dragon": 2}


@dataclass
class Report:
    """The kit's findings, and where each run's files are."""

    definition: str
    agents: int
    findings: list[Finding] = field(default_factory=list)
    runs: dict[str, dict] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(f.ok for f in self.findings)

    @property
    def failures(self) -> list[Finding]:
        return [f for f in self.findings if not f.ok]

    def text(self) -> str:
        """Failures first (the application's, then the framework's, then those either may cause), each
        with what was found and the clause it breaks; then a line per check that holds."""
        n, bad = len(self.findings), self.failures
        head = f"AUTONMI conformance: {self.definition}, {self.agents} agents: "
        lines = [head + ("ok" if not bad else f"FAIL ({len(bad)} of {n} checks)")]
        width = max((len(f.name) for f in self.findings), default=0)
        # what the application must fix first: the framework's failures and the rest often follow from it
        order = {"application": 0, "framework": 1, "either": 2}
        bad = sorted(bad, key=lambda f: order.get(f.fix, 3))
        for f in bad + [f for f in self.findings if f.ok]:
            mark = "FAIL" if not f.ok else ("skip" if f.skipped else "ok  ")
            tag = f"[{', '.join(x for x in (f.clause, f.fix) if x)}]" if not f.ok else ""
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
        return {
            "definition": self.definition,
            "agents": self.agents,
            "ok": self.ok,
            "findings": [f.to_dict() for f in self.findings],
            "runs": self.runs,
        }


def dragon_available() -> bool:
    """Dragon imports here, and `AUTONMI_DRAGON_TEST=1` says this is a node where it can run."""
    return importlib.util.find_spec("dragon") is not None and os.environ.get("AUTONMI_DRAGON_TEST") == "1"


def conform(
    definition: str,
    *,
    run_dir: str | Path,
    agents: int = 24,
    runs: tuple[str, ...] = RUNS,
    dragon: str = "auto",
    stable: tuple[str, ...] = (),
    workers: int = 4,
    timeout_s: float = 600.0,
    population: dict | None = None,
    script: str | Path | None = None,
) -> Report:
    """Check the definition the factory `definition` ("module:function") makes against the contract.

    `runs`: which of `RUNS` to make (the static checks always run). `dragon`: "auto", "on" (the run
    is required) or "off". `stable`: row fields, besides the kit's own, that must be the same in
    every run. `population`: more `PopulationConfig` fields, such as an `executor`. `script`: the
    application's own mini-app script, for workflow-mini-apps' shape check. Writes each run under
    `run_dir`, and the report to `run_dir/conformance.json`."""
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
            Finding("static", "the static checks run", False, out.strip()[-1500:] or "no static.json", "A1", "either")
        )
        ids: list[str] = []
    else:
        report.findings += [Finding("static", **f) for f in static["findings"]]
        ids = static.get("ids") or []

    results: dict[str, RunResult] = {}
    for name in runs:
        if name not in RUNS:
            raise ValueError(f"unknown run {name!r}: the runs are {RUNS}")
        if name == "dragon":
            if dragon == "off" or (dragon == "auto" and not dragon_available()):
                report.findings.append(
                    Finding("dragon", "the run under Dragon", True, "skipped: no Dragon here", skipped=True)
                )
                continue
            if not dragon_available():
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
        if name == "suspended":
            args += ["--suspend-all", "--max-live", str(max(1, agents // 4))]
        if name == "dragon":
            args += ["--runtime", "dragon"]
        t0 = time.time()
        output = _step(args, env, rd if rd.exists() else root, timeout_s + 120, dragon=name == "dragon")
        report.runs[name] = {"dir": str(rd), "wall_s": round(time.time() - t0, 1)}
        result = check_run(rd, name, ids, _POPULATIONS[name], suspended=name == "suspended", output=output)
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
            "not checked: a should until populations are recovered elsewhere",
            "F5.5",
            skipped=True,
        )
    )
    (root / "conformance.json").write_text(json.dumps(report.to_dict(), indent=1, default=str) + "\n")
    return report


def _env() -> dict:
    """This process's environment, with its import path: what the caller imports, each step imports."""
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
    """`cmd`'s output, stdout then stderr; past `timeout_s` it is stopped, and what it wrote until
    then is kept.

    In a session of its own (`own_session`), its whole process group is stopped (SIGTERM, then
    SIGKILL after `grace_s`), so that no process it started keeps running or holds its output open.
    Dragon's launcher started in a session of its own hangs before it runs its script (seen with
    Dragon 0.15), so a Dragon step runs in the caller's session and only its own process is
    signalled: SIGINT first, on which Dragon stops the processes it started, then SIGTERM and SIGKILL."""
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
    """workflow-mini-apps' check of a mini-app script's shape, from the clone wfMiniAPI is installed from."""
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

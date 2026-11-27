"""Check an application's agent definition against AUTONMI's agent contract.

    python -m autonmi.conformance my_app.autonmi:conformance_definition --agents 24 --stable result

The kit prints a line per check, failures first, and exits with status 0 when every check holds. A
failure names the clause of the contract it breaks, by its number on the Agent definitions page of
AUTONMI's documentation (such as C13), and who fixes it: the application, the framework, or either.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile

from autonmi.conformance import RUNS, conform


def main(argv=None) -> int:
    """Run the kit on the definition the command line names, and print its report.

    Args:
        argv: The command line's arguments, without the program's name; `sys.argv[1:]` when None.

    Returns:
        The exit status: 0 when every check holds, 1 otherwise.
    """
    p = argparse.ArgumentParser(
        prog="python -m autonmi.conformance", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("definition", help="module:factory, a function of (agents, run_dir) that returns the definition")
    p.add_argument("--agents", type=int, default=24)
    p.add_argument("--runs", default=",".join(RUNS), help=f"which runs, of {', '.join(RUNS)}")
    p.add_argument("--dragon", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--stable", action="append", default=[], help="a row field that must not change across runs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=float, default=600.0, help="seconds each run may take")
    p.add_argument("--population", default="{}", help="more PopulationConfig fields, as JSON")
    p.add_argument("--script", default=None, help="the application's mini-app script, for its shape")
    p.add_argument("--run-dir", default=None, help="default: a new temporary directory")
    a = p.parse_args(argv)
    report = conform(
        a.definition,
        run_dir=a.run_dir or tempfile.mkdtemp(prefix="autonmi-conformance-"),
        agents=a.agents,
        runs=tuple(r for r in a.runs.split(",") if r),
        dragon=a.dragon,
        stable=tuple(a.stable),
        workers=a.workers,
        timeout_s=a.timeout,
        population=json.loads(a.population),
        script=a.script,
    )
    print(report.text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())

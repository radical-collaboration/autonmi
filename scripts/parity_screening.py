"""Per-agent parity between a campaign of the demo (`autonmi-launch`) and the AUTONMI screening mini-app.

    python scripts/parity_screening.py DEMO_RUN_DIR FRAMEWORK_RUN_DIR
    python scripts/parity_screening.py FRAMEWORK_RUN_DIR FRAMEWORK_RUN_DIR   # two runs of the mini-app

Reads the demo's `raw/agents-*.jsonl` or the mini-app's `app/agents-*.jsonl`, whichever the run
directory holds, and compares, for every agent: its simulations' conditions in order, its model
calls, its report (temperature, doping, score) and whether it finished. Prints a JSON summary; exit
status 0 when every agent matches.
"""

from __future__ import annotations

import glob
import json
import sys


def load(pattern: str) -> dict[str, dict]:
    rows = {}
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                rows[r["cid"]] = r
    return rows


def key(r: dict) -> dict:
    rep = r.get("report") or {}
    return {
        "sims": [(round(t, 3), round(d, 5)) for t, d, _ in r["sims"]],
        "model_calls": r.get("model_calls"),
        "report": (rep.get("temperature"), rep.get("doping"), round(rep.get("score", 0.0), 6)) if rep else None,
        "finished": bool(r.get("finished")),
    }


def rows(run: str) -> dict[str, dict]:
    """A run's agents: the demo's raw rows, or the mini-app's."""
    return load(f"{run}/raw/agents-*.jsonl") or load(f"{run}/app/agents-*.jsonl")


def main(argv: list[str]) -> int:
    base = rows(argv[1])
    new = rows(argv[2])
    differ = {}
    for cid in sorted(set(base) | set(new)):
        a = key(base[cid]) if cid in base else None
        b = key(new[cid]) if cid in new else None
        if a != b:
            differ[cid] = {"first": a, "second": b}
    out = {
        "agents_first": len(base),
        "agents_second": len(new),
        "identical": bool(base) and len(base) == len(new) and not differ,  # no agents: nothing matched
        "differ": len(differ),
        "examples": dict(list(differ.items())[:5]),
        "simulations": [sum(len(r["sims"]) for r in base.values()), sum(len(r["sims"]) for r in new.values())],
        "model_calls": [
            sum(r.get("model_calls") or 0 for r in base.values()),
            sum(r.get("model_calls") or 0 for r in new.values()),
        ],
    }
    print(json.dumps(out, indent=1))
    return 0 if out["identical"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

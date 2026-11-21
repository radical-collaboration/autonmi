"""Per-agent parity between fusion's own run and fusion on AUTONMI.

    python scripts/parity_fusion.py FUSION_OUT_DIR FRAMEWORK_RUN_DIR

Reads fusion's `agents.jsonl` (one result per agent, as its `report` writes them) and the AUTONMI
run's `app/agents-*.jsonl`, and compares each agent's result as JSON: its history, best candidate,
summary and counts. Exit status 0 when every agent matches.
"""

from __future__ import annotations

import glob
import json
import sys


def norm(result: dict) -> str:
    return json.dumps(result, sort_keys=True, default=str)


def main(argv: list[str]) -> int:
    own = {}
    with open(f"{argv[1]}/agents.jsonl") as f:
        for line in f:
            r = json.loads(line)
            own[r["agent_id"]] = norm(r)
    new = {}
    for path in sorted(glob.glob(f"{argv[2]}/app/agents-*.jsonl")):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("result") is not None:
                    new[r["agent_id"]] = norm(json.loads(json.dumps(r["result"], sort_keys=True, default=str)))
    differ = sorted(a for a in set(own) | set(new) if own.get(a) != new.get(a))
    out = {"agents_fusion": len(own), "agents_autonmi": len(new), "identical": not differ and len(own) == len(new)}
    if differ:
        a = differ[0]
        out["first_difference"] = {"agent": a, "fusion": (own.get(a) or "")[:600], "autonmi": (new.get(a) or "")[:600]}
        out["differ"] = len(differ)
    print(json.dumps(out, indent=1))
    return 0 if out["identical"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

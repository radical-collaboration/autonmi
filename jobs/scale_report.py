"""A scale run's results, for `jobs/scale` (jobs/README.md).

    show     print what the run's summary.json says (or summary-offline.json, if that is all there is)
    recover  when the campaign wrote no summary.json: verify every agent's report as the agent recorded
             it (raw/agents-*.jsonl), and write summary-offline.json

`recover` counts only the agent processes that wrote records, and names the ones that did not: their
agents count as failed, and their workers are left out of the bound.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

CORE_S_PER_AGENT = 31.45  # simulation core-seconds per agent, measured over 10K agents at the benchmark's defaults


def read_rows(run: Path, processes: int) -> tuple[list[dict], list[int], int]:
    """The agents' records, the processes that wrote none, and the lines that could not be read (a
    process killed while it wrote)."""
    rows, missing, unreadable = [], [], 0
    for i in range(processes):
        path = run / "raw" / f"agents-{i}.jsonl"
        if not path.exists():
            missing.append(i)
            continue
        with path.open() as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    unreadable += 1
    return rows, missing, unreadable


def recover(run: Path, agents: int, processes: int, workers: int) -> dict:
    from autonmi.demo.config import Benchmark
    from autonmi.demo.launch.verify import rank, reports_from_rows, verify

    rows, missing, unreadable = read_rows(run, processes)
    if not rows:
        sys.exit(f"no agent records in {run / 'raw'}")
    reports = reports_from_rows(rows, agents)
    span = max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)
    calls = sum(r["model_calls"] for r in rows)
    core_s = sum(r["sim_drawn_s"] for r in rows)
    ran = workers * (processes - len(missing))
    out = {
        "run_id": run.name,
        "summary_written": False,
        "note": "Recovered from raw/agents-*.jsonl: the campaign wrote no summary.json. The reports are the "
        "ones each agent recorded, not read back from the store.",
        "processes_without_records": missing,
        "unreadable_records": unreadable,
        "verification_offline": verify(Benchmark(agents=agents), reports, rows),
        "ranking_top10": rank(reports),
        "results": {
            "agents_recorded": len(rows),
            "wall_s": round(span, 1),
            "model_calls": calls,
            "model_calls_per_agent": round(calls / len(rows), 2),
            "model_calls_per_s": round(calls / span, 2),
            "simulations": sum(len(r["sims"]) for r in rows),
            "simulation_core_s": round(core_s, 1),
            "lower_bound_simulations_s": round(core_s / ran, 1),
            "workers": ran,
            "agents_with_errors": sum(1 for r in rows if r.get("error")),
            "suspensions": sum(r["suspensions"] for r in rows),
            "resumes_from_store": sum(r["resumes_from_store"] for r in rows),
        },
        "params": {"agents": agents, "processes": processes, "workers_per_process": workers},
    }
    (run / "summary-offline.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def show(run: Path, agents: int, processes: int, workers: int) -> list[str]:
    """What the run's summary says, as lines to print."""
    bound = agents * CORE_S_PER_AGENT / (workers * processes)
    for name in ("summary.json", "summary-offline.json"):
        if (run / name).exists():
            d = json.loads((run / name).read_text())
            break
    else:
        return [f"no summary.json yet (the simulations' bound is about {bound:.0f} s)"]
    offline = name == "summary-offline.json"
    v = d.get("verification") or d.get("verification_offline") or {}
    r = d.get("results") or {}
    wall, b = r.get("wall_s"), r.get("lower_bound_simulations_s") or bound
    ratio = f", {wall / b:.2f} times the bound" if wall else ""
    lines = (
        ["from the agents' records (recover): the campaign wrote no summary.json"] if offline else [f"ok={d.get('ok')}"]
    )
    lines.append(f"verified {v.get('verified')} of {v.get('agents')}; wall {wall} s, bound {b} s{ratio}")
    lines.append(f"model calls/s {r.get('model_calls_per_s')}, workers {r.get('workers')}")
    if d.get("processes_without_records"):
        lines.append(f"agent processes without records: {d['processes_without_records']}")
    if "checks" in d:
        bad = [k for k, passed in d["checks"].items() if not passed]
        lines.append("checks: all pass" if not bad else f"checks failing: {', '.join(bad)}")
    back = d.get("read_back")
    if back:
        lines.append(
            f"reports from {back.get('reports_source')} in {back.get('read_s')} s, differing from the agents' records: "
            f"{back.get('reports_differing_from_agents_records')}"
        )
        lines += [f"read-back error: {e}" for e in back.get("errors") or []]
    per_node: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for h in d.get("hosts") or []:
        per_node[h.get("node", "?")][0] += 1
        per_node[h.get("node", "?")][1] += (h.get("compute") or {}).get("workers") or 0
    if per_node:
        shapes = collections.Counter(tuple(n) for n in per_node.values())
        text = ", ".join(f"{c} with {p} processes and {w} workers" for (p, w), c in shapes.items())
        lines.append(f"nodes {len(d.get('nodes') or per_node)}: {text}")
    store = d.get("dictionary") or {}
    if store:
        lines.append(
            f"store: {store.get('managers')} managers, {store.get('keys')} keys, "
            f"at most {store.get('max_manager_utilization_percent')} % of a manager"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="A scale run's results (jobs/README.md).")
    p.add_argument("what", choices=["show", "recover"])
    p.add_argument("run", type=Path)
    p.add_argument("--agents", type=int, required=True)
    p.add_argument("--processes", type=int, required=True)
    p.add_argument("--workers", type=int, required=True, help="per agent process")
    a = p.parse_args(argv)
    if a.what == "recover":
        if (a.run / "summary.json").exists():
            print(f"{a.run / 'summary.json'} exists: nothing to recover")
            return 0
        recover(a.run, a.agents, a.processes, a.workers)
        print(f"wrote {a.run / 'summary-offline.json'}")
    for line in show(a.run, a.agents, a.processes, a.workers):
        print(f"    {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

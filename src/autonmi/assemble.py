"""Assemble a run's telemetry: each component's records, checked alone and against each other.

    python -m autonmi.assemble RUN_DIR

Reads what each component wrote into the run directory:
- `launcher/`: the mini-app's RHAPSODY checkpoint and `MiniApp`'s report;
- `populations/p*/rhapsody/`: each population engine's checkpoint (its simulations as tasks);
- `otel/metrics.jsonl`: Flowgentic's metrics, exported periodically;
- `app/agents-*.jsonl` and `app/checks.json`: the application's rows and checks;
- `campaign.json`: the application, its knobs and the campaign's configuration.

Checks each component's completeness (workflow-mini-apps' own `verify_checkpoint` on every engine's
checkpoint), then the components against each other: simulation tasks against the simulations the
application counted, the fleet's model calls against the agents' rows. Computes the headline
figures and time series, and writes `summary.json`. Exit status 0 when every check passes.
"""

from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

SIM_FUNCTIONS = ("run_simulation", "evaluate", "evaluate_fixture")


def _jsonl(path: Path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _checkpoint(directory: Path) -> Path | None:
    found = sorted(directory.glob("*.telemetry.jsonl"))
    return found[0] if len(found) == 1 else None


def tasks_of(path: Path) -> dict:
    """Task events of one checkpoint: completed simulations' end times, and counts by type."""
    counts: dict[str, int] = defaultdict(int)
    sim_ends, sim_runs, first = [], [], None
    for rec in _jsonl(path):
        if rec.get("section") != "event":
            continue
        et = rec.get("event_type", "")
        t = rec.get("event_time")
        if first is None and t is not None:
            first = t
        counts[et] += 1
        if et == "TaskCompleted" and (rec.get("attributes") or {}).get("executable") in SIM_FUNCTIONS:
            sim_ends.append(t)
            if rec.get("duration_seconds") is not None:
                sim_runs.append(rec["duration_seconds"])
    return {"counts": dict(counts), "sim_ends": sorted(sim_ends), "sim_run_s": sim_runs, "t0": first}


def metrics_of(path: Path) -> dict:
    """Flowgentic's metrics over time: agents by state, the fleet's requests (cumulative counts)."""
    agents: dict[float, dict[str, float]] = defaultdict(dict)
    requests: dict[float, float] = defaultdict(float)
    agent_time: dict[float, dict[str, float]] = defaultdict(dict)  # cumulative counter, by export
    for export in _jsonl(path):
        for rm in export.get("resource_metrics", []):
            for sm in rm.get("scope_metrics", []):
                for m in sm.get("metrics", []):
                    name, points = m.get("name"), (m.get("data") or {}).get("data_points", [])
                    for p in points:
                        t = p.get("time_unix_nano", 0) / 1e9
                        attrs = p.get("attributes") or {}
                        if name == "flowgentic.agents":
                            state = attrs.get("flowgentic.agent.state", "?")
                            agents[t][state] = agents[t].get(state, 0) + p.get("value", 0)
                        elif name == "flowgentic.fleet.request.duration":
                            requests[t] += p.get("count", 0)
                        elif name == "flowgentic.agent.time":
                            cat = attrs.get("flowgentic.agent.category", "?")
                            agent_time[t][cat] = agent_time[t].get(cat, 0.0) + p.get("value", 0.0)
    last = agent_time[max(agent_time)] if agent_time else {}
    cats = {k: round(v, 3) for k, v in last.items()}
    times = sorted(agents)
    return {
        "agents_by_state": {"t": times, "series": [agents[t] for t in times]},
        "requests": {"t": sorted(requests), "count": [requests[t] for t in sorted(requests)]},
        "agent_seconds_by_category": cats,
    }


CATEGORY = {
    "working": "working",
    "tool_call": "working",
    "model_queued": "waiting",
    "tool_wait": "waiting",
    "model_request": "model_request",
}  # Flowgentic's states, in the three the demo reports


def assemble(run_dir: str | Path) -> dict:
    run = Path(run_dir)
    campaign = json.loads((run / "campaign.json").read_text())
    checks: list[dict] = []

    def check(name: str, ok: bool, detail=None) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # --- the launcher: MiniApp's report ---
    reports = glob.glob(str(run / "launcher" / "*.wfminiapi.report.json"))
    miniapp = json.loads(Path(reports[0]).read_text()) if len(reports) == 1 else None
    check(
        "miniapp_report_complete",
        miniapp is not None and miniapp["telemetry_complete"],
        miniapp and {"ended_by": miniapp["ended_by"], "reasons": miniapp["reasons"]},
    )

    # --- the populations: each engine's checkpoint, and the application's rows ---
    from wfMiniAPI.telemetry.verify import verify_checkpoint

    pops = sorted(p for p in (run / "populations").iterdir() if p.is_dir())
    rows_by_pop: dict[int, list] = defaultdict(list)
    for path in sorted((run / "app").glob("agents-p*.jsonl")):
        for r in _jsonl(path):
            rows_by_pop[int(r.get("population", 0))].append(r)
    per_pop, all_sim_ends, t0 = [], [], None
    for pdir in pops:
        index = int(pdir.name[1:])
        ck = _checkpoint(pdir / "rhapsody")
        session = (
            next((r["session_id"] for r in _jsonl(ck) if r.get("event_type") == "SessionStarted"), "") if ck else ""
        )
        rep = verify_checkpoint(pdir / "rhapsody", session) if ck else None
        tasks = tasks_of(ck) if ck else {"counts": {}, "sim_ends": [], "sim_run_s": [], "t0": None}
        rows = rows_by_pop.get(index, [])
        app_sims = sum(len(r["sims"]) if "sims" in r else (r.get("result") or {}).get("n_sims", 0) for r in rows)
        per_pop.append(
            {
                "population": index,
                "agents": len(rows),
                "checkpoint_complete": bool(rep and rep.telemetry_complete),
                "tasks": rep.tasks.__dict__ if rep else None,
                "simulation_tasks": len(tasks["sim_ends"]),
                "simulations_counted_by_app": app_sims,
                "model_calls_in_rows": sum(r.get("model_calls", 0) for r in rows),
            }
        )
        all_sim_ends += tasks["sim_ends"]
        if tasks["t0"] is not None:
            t0 = tasks["t0"] if t0 is None else min(t0, tasks["t0"])
    check(
        "population_checkpoints_complete",
        all(p["checkpoint_complete"] for p in per_pop),
        {p["population"]: p["tasks"] for p in per_pop},
    )
    check(
        "simulation_tasks_match_the_application",
        all(p["simulation_tasks"] == p["simulations_counted_by_app"] for p in per_pop),
        [(p["population"], p["simulation_tasks"], p["simulations_counted_by_app"]) for p in per_pop],
    )

    # --- Flowgentic's metrics ---
    mpath = run / "otel" / "metrics.jsonl"
    met = metrics_of(mpath) if mpath.exists() else None
    calls_rows = sum(p["model_calls_in_rows"] for p in per_pop)
    calls_otel = met["requests"]["count"][-1] if met and met["requests"]["count"] else None
    check("otel_metrics_present", met is not None and bool(met["agents_by_state"]["t"]), str(mpath))
    check("fleet_calls_match_the_rows", calls_otel == calls_rows, {"otel": calls_otel, "rows": calls_rows})

    # --- the application's own checks ---
    app_checks = json.loads((run / "app" / "checks.json").read_text()) if (run / "app" / "checks.json").exists() else []
    check(
        "application_checks_pass",
        bool(app_checks) and all(c["ok"] for c in app_checks),
        [c["name"] for c in app_checks if not c["ok"]],
    )

    # --- headline figures and time series ---
    agents = sum(p["agents"] for p in per_pop)
    sims = len(all_sim_ends)
    ends = sorted(all_sim_ends)
    span = (ends[-1] - t0) if ends and t0 else None
    states = None
    if met and met["agents_by_state"]["t"]:
        ts = met["agents_by_state"]["t"]
        base = ts[0]
        states = {"t_s": [round(t - base, 2) for t in ts]}
        for cat in ("working", "waiting", "model_request"):
            states[cat] = [
                sum(v for s, v in point.items() if CATEGORY.get(s) == cat) for point in met["agents_by_state"]["series"]
            ]
        states["done"] = [point.get("done", 0) for point in met["agents_by_state"]["series"]]
    summary = {
        "application": campaign["application"],
        "populations": len(per_pop),
        "agents": agents,
        "simulations": sims,
        "model_calls": calls_rows,
        "simulations_span_s": round(span, 3) if span else None,
        "simulations_per_s": round(sims / span, 2) if span else None,
        "model_calls_per_s": round(calls_rows / span, 2) if span else None,
        "agent_seconds_by_category": met and met["agent_seconds_by_category"],
        "agent_states_over_time": states,
        "per_population": per_pop,
        "checks": checks,
        "ok": all(c["ok"] for c in checks),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary


def main(argv: list[str]) -> int:
    s = assemble(argv[1])
    print(
        json.dumps(
            {
                k: s[k]
                for k in (
                    "application",
                    "agents",
                    "simulations",
                    "model_calls",
                    "simulations_per_s",
                    "model_calls_per_s",
                    "ok",
                )
            },
            indent=1,
        )
    )
    for c in s["checks"]:
        print(f"  {'ok ' if c['ok'] else 'FAIL'} {c['name']}")
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

"""A run's telemetry: each component's records, checked alone and against each other.

    python -m autonmi.assemble RUN_DIR

The run's wfMiniAPI `MiniApp` assembles and verifies the run (workflow-mini-apps' runs of many
engines): each population's engine is a part of the run with a `MiniApp` of its own; Flowgentic's
OpenTelemetry export and the application's rows are components, with the verifiers below; the checks
across them are the functions below, named by import path so that `python -m wfMiniAPI.verify
RUN_DIR/launcher` runs them again offline. Its report is `launcher/*.wfminiapi.report.json`.

What stays here is the summary: the headline figures and time series the demo reports, from the
verified report, the population checkpoints and the export (`summary.json`). Exit status 0 when the
run's telemetry is complete and every check passes.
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


def verify_rows(files):
    """The application's rows: one file per population; counts its agents, simulations and model
    calls, per population where checks need it."""
    from wfMiniAPI.telemetry.run import ComponentReport

    found = sorted(Path(files).glob("agents-p*.jsonl"))
    if not found:
        return ComponentReport(False, reasons=("no agents-p*.jsonl",))
    sims: dict[str, int] = {}
    agents = calls = 0
    for path in found:
        population = path.stem.split("-", 1)[1]  # agents-p000 -> p000, the population's part name
        n = 0
        for r in _jsonl(path):
            agents += 1
            n += len(r["sims"]) if "sims" in r else (r.get("result") or {}).get("n_sims", 0)
            calls += r.get("model_calls", 0)
        sims[population] = n
    return ComponentReport(True, counts={"agents": agents, "simulations": sims, "model_calls": calls})


def simulations_match(run):
    """Per population, the simulation tasks its engine completed equal the simulations its agents
    counted."""
    app = run.components["application"]["counts"]["simulations"]
    tasks = {
        name: sum(n for exe, n in part.get("completed_by_executable", {}).items() if exe in SIM_FUNCTIONS)
        for name, part in run.parts.items()
    }
    return tasks == app, {"tasks": tasks, "application": app}


def fleet_calls_match(run):
    """The fleet's model calls in Flowgentic's export equal the calls in the agents' rows."""
    otel = run.components["flowgentic"]["counts"].get("fleet_requests")
    rows = run.components["application"]["counts"].get("model_calls")
    return otel == rows, {"otel": otel, "rows": rows}


def assemble(run_dir: str | Path) -> dict:
    """The run's summary, from its verified report and its files; writes `summary.json`."""
    run = Path(run_dir)
    campaign = json.loads((run / "campaign.json").read_text())
    reports = glob.glob(str(run / "launcher" / "*.wfminiapi.report.json"))
    report = json.loads(Path(reports[0]).read_text()) if len(reports) == 1 else {}
    checks = [
        {
            "name": "telemetry_complete",
            "ok": bool(report.get("telemetry_complete")),
            "detail": report.get("reasons", ["no MiniApp report in launcher/"]),
        }
    ] + [{"name": c["name"], "ok": c["ok"], "detail": c["detail"]} for c in report.get("checks", [])]

    rows = (report.get("components", {}).get("application") or {}).get("counts", {})
    per_pop, all_sim_ends, t0 = [], [], None
    for name, part in sorted(report.get("parts", {}).items()):
        ck = _checkpoint(run / "populations" / name / "rhapsody")
        tasks = tasks_of(ck) if ck else {"sim_ends": [], "t0": None}
        per_pop.append(
            {
                "population": name,
                "telemetry_complete": part.get("telemetry_complete"),
                "tasks": part.get("tasks"),
                "simulation_tasks": len(tasks["sim_ends"]),
                "simulations_counted_by_app": (rows.get("simulations") or {}).get(name),
            }
        )
        all_sim_ends += tasks["sim_ends"]
        if tasks["t0"] is not None:
            t0 = tasks["t0"] if t0 is None else min(t0, tasks["t0"])

    mpath = run / "otel" / "metrics.jsonl"
    met = metrics_of(mpath) if mpath.exists() else None
    calls = rows.get("model_calls")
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
        "agents": rows.get("agents"),
        "simulations": len(ends),
        "model_calls": calls,
        "simulations_span_s": round(span, 3) if span else None,
        "simulations_per_s": round(len(ends) / span, 2) if span else None,
        "model_calls_per_s": round(calls / span, 2) if span and calls is not None else None,
        "agent_seconds_by_category": met and met["agent_seconds_by_category"],
        "agent_states_over_time": states,
        "per_population": per_pop,
        "checks": checks,
        "exit_hint": report.get("exit_hint", 3),
        "ok": report.get("exit_hint") == 0,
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

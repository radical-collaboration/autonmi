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
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

from autonmi.agent import TASK_COUNTS

__all__ = [
    "assemble",
    "fleet_calls_match",
    "main",
    "simulations_match",
    "tokens_match_the_servers",
    "verify_rows",
    "verify_vllm",
]


def _jsonl(path: Path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _checkpoint(directory: Path) -> Path | None:
    found = sorted(directory.glob("*.telemetry.jsonl"))
    return found[0] if len(found) == 1 else None


def _tasks_of(path: Path) -> dict:
    """Task events of one population's checkpoint: completed tasks' end times, and counts by type.
    A population's engine runs only its agents' task tools, so every completed task is one of
    theirs (the `simulations` of the rows)."""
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
        if et == "TaskCompleted":
            sim_ends.append(t)
            if rec.get("duration_seconds") is not None:
                sim_runs.append(rec["duration_seconds"])
    return {"counts": dict(counts), "sim_ends": sorted(sim_ends), "sim_run_s": sim_runs, "t0": first}


_VLLM_COUNTERS = {
    "prompt_tokens": "prompt_tokens_total",
    "generation_tokens": "generation_tokens_total",
    "requests": "request_success_total",
    "prefix_cache_queries": "prefix_cache_queries_total",
    "prefix_cache_hits": "prefix_cache_hits_total",
    "preemptions": "num_preemptions_total",
}


def verify_vllm(files):
    """The model servers' own counters over the run (`vllm.json`, the demo's `VllmSampler` series):
    each server sampled at least twice. Counts the run's prompt and generated tokens and successful
    requests, summed over the servers.

    A server restarted in the run (its counters went down) or a model job that moved (requeued on
    new endpoints, `endpoints_at_end` in `vllm.json`, which the sampler did not follow) leaves
    counters that do not cover the run: the counts say `comparable: False`, and why, and
    `tokens_match_the_servers` does not compare them. Both are outages the fleet waits out
    (`autonmi.models`), not a failed run."""
    from wfMiniAPI.telemetry.run import ComponentReport

    path = Path(files) / "vllm.json"
    if not path.exists():
        return ComponentReport(False, reasons=("vllm.json missing",))
    raw = json.loads(path.read_text())
    totals = dict.fromkeys(_VLLM_COUNTERS, 0.0)
    reasons, not_comparable = [], []
    for url, s in raw.get("series", {}).items():
        if len(s.get("t", [])) < 2:
            reasons.append(f"{url}: fewer than two samples")
            continue
        for key, name in _VLLM_COUNTERS.items():
            vals = [v for v in s.get(name, []) if v is not None]
            if len(vals) < 2:
                continue
            if any(b < a for a, b in itertools.pairwise(vals)):
                not_comparable.append(f"{url}: {name} went down (the server restarted in the run)")
            totals[key] += vals[-1] - vals[0]
    moved = sorted(set(raw.get("endpoints_at_end") or raw.get("series", {})) - set(raw.get("series", {})))
    if moved:
        not_comparable.append(f"the model job moved to {', '.join(moved)}: the sampler read the first servers only")
    counts = {k: int(v) for k, v in totals.items()}
    counts.update(
        servers=len(raw.get("series", {})),
        sample_errors=raw.get("errors", 0),
        comparable=not not_comparable,
        not_comparable=not_comparable,
    )
    return ComponentReport(not reasons, counts=counts, reasons=tuple(reasons))


def tokens_match_the_servers(run):
    """The tokens and successful calls Flowgentic's fleets counted equal the model servers' own
    counters over the run (`flowgentic.telemetry`'s `check_servers`): prompt tokens, generated
    tokens, and successful requests."""
    from autonmi.telemetry import _read

    v = run.components["vllm"]["counts"]
    if v.get("comparable") is False:  # a server restarted, or the model job moved: see verify_vllm
        return True, {"compared": False, "why": v.get("not_comparable")}
    problems = _read(run.components["flowgentic"]["files"]).check_servers(
        prompt_tokens=v.get("prompt_tokens"), completion_tokens=v.get("generation_tokens"), requests=v.get("requests")
    )
    f = run.components["flowgentic"]["counts"]
    ours = {
        "prompt_tokens": f.get("input_tokens"),
        "generated_tokens": f.get("output_tokens"),
        "requests": f.get("fleet_calls", 0) - f.get("failed_calls", 0),
    }
    theirs = {"prompt_tokens": v.get("prompt_tokens"), "generated_tokens": v.get("generation_tokens")}
    theirs["requests"] = v.get("requests")
    detail = {k: {"flowgentic": ours[k], "servers": theirs[k]} for k in ours}
    return not problems, {**detail, "problems": problems}


_CATEGORY = {
    "working": "working",
    "tool_call": "working",
    "model_queued": "waiting",
    "tool_wait": "waiting",
    "model_request": "model_request",
}  # Flowgentic's states, in the three the demo reports


def verify_rows(files):
    """The agents' rows: one file per population. Counts the agents, by how each ended (finished,
    done without its result, failed, cancelled, interrupted); their model calls; per population, the
    tasks AUTONMI recorded for its agents (`tasks_ok`, ...) and the simulations the application
    counted (`simulations`, where its rows give it); and the agents whose two counts differ."""
    from wfMiniAPI.telemetry.run import ComponentReport

    found = sorted(Path(files).glob("agents-p*.jsonl"))
    if not found:
        return ComponentReport(False, reasons=("no agents-p*.jsonl",))
    sims: dict[str, int] = {}
    tasks: dict[str, dict[str, int]] = {}
    ends: dict[str, int] = defaultdict(int)
    differ: list[str] = []
    agents = calls = 0
    recorded = False
    for path in found:
        population = path.stem.split("-", 1)[1]  # agents-p000 -> p000, the population's part name
        n, counted = 0, False
        t = dict.fromkeys(TASK_COUNTS, 0)
        for r in _jsonl(path):
            agents += 1
            calls += r.get("model_calls", 0)
            ends[_end(r)] += 1
            recorded = recorded or "tasks_ok" in r
            for k in TASK_COUNTS:
                t[k] += r.get(k) or 0
            if "simulations" in r:  # the application's own count (AgentDefinition.rows), optional
                counted = True
                n += r["simulations"]
                if "tasks_ok" in r and r["simulations"] != r["tasks_ok"]:
                    differ.append(f"{r.get('agent_id')}: {r['simulations']} counted, {r['tasks_ok']} completed")
        if counted:
            sims[population] = n
        tasks[population] = t
    counts = {
        "agents": agents,
        "ends": dict(ends),
        "model_calls": calls,
        "tasks": tasks if recorded else None,
        "simulations": sims,
        "simulations_differ": differ[:20],
        "simulations_differ_count": len(differ),
    }
    return ComponentReport(True, counts=counts)


def _end(row: dict) -> str:
    """How an agent ended: finished (done, with its result), done without its result, or its status."""
    status = row.get("status")
    if status == "done":
        return "finished" if row.get("finished") else "done_without_result"
    return status or "unknown"


def simulations_match(run):
    """Per population, the tasks its engine completed and failed equal those AUTONMI recorded for
    its agents (`tasks_ok`, `tasks_failed`); and the application's own count, where it gives one
    (`simulations`), equals the tasks its agents completed, agent by agent. A population's engine
    runs only its agents' task tools, so every task it ran counts. A population with no part (no
    RHAPSODY telemetry: `PopulationConfig.rhapsody_telemetry=False`) is left out; one whose part was
    handed out but never reported already makes the run's telemetry incomplete."""
    app = run.components["application"]["counts"]
    engine = {
        name: {
            "completed": sum(part.get("completed_by_executable", {}).values()),
            "failed": (part.get("tasks") or {}).get("failed", 0),
        }
        for name, part in run.parts.items()
    }
    recorded = app.get("tasks")
    if recorded is not None:
        left_out = sorted(set(recorded) - set(engine))
        ours = {
            n: {"completed": t["tasks_ok"], "failed": t["tasks_failed"]} for n, t in recorded.items() if n in engine
        }
        ok = ours == engine and not app.get("simulations_differ_count")
    else:  # rows without AUTONMI's task counts: the application's own count against the engine
        counted = app.get("simulations") or {}
        left_out = sorted(set(counted) - set(engine))
        ours = None
        ok = {n: e["completed"] for n, e in engine.items()} == {n: v for n, v in counted.items() if n in engine}
    return ok, {
        "engine": engine,
        "recorded": ours,
        "application": app.get("simulations") or None,
        "agents_whose_count_differs": app.get("simulations_differ") or None,
        "left_out": left_out or None,  # populations without a checkpoint
    }


def fleet_calls_match(run):
    """The fleets' successful model calls in Flowgentic's export equal the calls in the agents' rows
    (a call that took several requests, as after an outage, is one call)."""
    f = run.components["flowgentic"]["counts"]
    calls = f.get("fleet_calls")
    ok = None if calls is None else calls - f.get("failed_calls", 0)
    rows = run.components["application"]["counts"].get("model_calls")
    return ok == rows, {
        "otel": ok,
        "rows": rows,
        "failed_calls": f.get("failed_calls"),
        "requests": f.get("requests"),
        "retries": f.get("retries"),
    }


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
        tasks = _tasks_of(ck) if ck else {"sim_ends": [], "t0": None}
        per_pop.append(
            {
                "population": name,
                **_where(run, name),
                "telemetry_complete": part.get("telemetry_complete"),
                "tasks": part.get("tasks"),
                "simulation_tasks": len(tasks["sim_ends"]),
                "simulations_counted_by_app": (rows.get("simulations") or {}).get(name),
            }
        )
        all_sim_ends += tasks["sim_ends"]
        if tasks["t0"] is not None:
            t0 = tasks["t0"] if t0 is None else min(t0, tasks["t0"])
    recorded = rows.get("tasks") or {}
    unchecked = sorted(set(recorded) - set(report.get("parts", {})))  # no RHAPSODY telemetry: the rows' counts
    for name in unchecked:
        per_pop.append(
            {
                "population": name,
                **_where(run, name),
                "rhapsody_telemetry": False,
                "tasks_recorded": recorded[name],
                "simulations_counted_by_app": (rows.get("simulations") or {}).get(name),
            }
        )

    export = None
    if any((run / "otel").rglob("metrics.jsonl")):
        from autonmi.telemetry import _read

        try:
            export = _read(run / "otel")
        except (OSError, ValueError):
            export = None
    calls = rows.get("model_calls")
    ends = sorted(all_sim_ends)
    span = (ends[-1] - t0) if ends and t0 else None
    states = None
    if export is not None and export.agents:
        base = export.agents[0][0]
        points = [point for _, point in export.agents]
        states = {"t_s": [round(t - base, 2) for t, _ in export.agents]}
        for cat in ("working", "waiting", "model_request"):
            states[cat] = [sum(v for s, v in point.items() if _CATEGORY.get(s) == cat) for point in points]
        states["done"] = [point.get("done", 0) for point in points]
    summary = {
        "application": campaign["application"],
        "populations": len(per_pop),
        "nodes": sorted({p["node"] for p in per_pop if p.get("node")}),
        "agents": rows.get("agents"),
        "agents_by_end": rows.get("ends"),
        "simulations": len(ends) + sum(recorded[n]["tasks_ok"] for n in unchecked),
        "model_calls": calls,
        "simulations_span_s": round(span, 3) if span else None,
        "simulations_per_s": round(len(ends) / span, 2) if span else None,
        "model_calls_per_s": round(calls / span, 2) if span and calls is not None else None,
        "agent_seconds_by_state": export and {k: round(v, 3) for k, v in export.agent_seconds.items()},
        "flowgentic_export": (report.get("components", {}).get("flowgentic") or {}).get("counts"),
        "model_servers": (report.get("components", {}).get("vllm") or {}).get("counts"),
        "agent_states_over_time": states,
        "per_population": per_pop,
        "checks": checks,
        "exit_hint": report.get("exit_hint", 3),
        "ok": report.get("exit_hint") == 0,
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary


def _where(run: Path, name: str) -> dict:
    """Where population `name` ran: its process's node, and the nodes its engine's workers could use."""
    try:
        stats = json.loads((run / "populations" / name / "population.json").read_text())
    except (OSError, ValueError):
        return {}
    return {"node": stats.get("node"), "backend_nodes": stats.get("backend_nodes")}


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

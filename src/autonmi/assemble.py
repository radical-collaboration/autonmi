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


def metrics_of_dir(root: Path) -> dict:
    """`metrics_of` over every process's export under `root` (`metrics.jsonl`, and one per
    population in a process of its own, `p<index>/metrics.jsonl`), merged: at each export time, each
    process's latest values (its gauges and cumulative counters) summed over the processes."""
    per_file = [metrics_of(p) for p in sorted(Path(root).rglob("metrics.jsonl"))]
    per_file = [m for m in per_file if m["agents_by_state"]["t"] or m["requests"]["t"]]
    if len(per_file) == 1:
        return {**per_file[0], "exports": len(per_file[0]["agents_by_state"]["t"])}

    def merged(key: str, field: str, empty, add):
        times = sorted({t for m in per_file for t in m[key]["t"]})
        out, idx, last = [], [0] * len(per_file), [empty() for _ in per_file]
        for t in times:
            for i, m in enumerate(per_file):
                ts = m[key]["t"]
                while idx[i] < len(ts) and ts[idx[i]] <= t:
                    last[i] = m[key][field][idx[i]]
                    idx[i] += 1
            out.append(add(last))
        return times, out

    def add_states(points):
        total: dict[str, float] = defaultdict(float)
        for p in points:
            for k, v in p.items():
                total[k] += v
        return dict(total)

    st, series = merged("agents_by_state", "series", dict, add_states)
    rt, counts = merged("requests", "count", float, sum)
    cats: dict[str, float] = defaultdict(float)
    for m in per_file:
        for k, v in m["agent_seconds_by_category"].items():
            cats[k] += v
    return {
        "agents_by_state": {"t": st, "series": series},
        "requests": {"t": rt, "count": counts},
        "agent_seconds_by_category": {k: round(v, 3) for k, v in cats.items()},
        "exports": sum(len(m["agents_by_state"]["t"]) for m in per_file),
    }


def spans_of_dir(root: Path) -> dict:
    """Flowgentic's `chat` spans (one per model call it sent), with their token usage, from every
    process's `spans.jsonl` under `root`; and the calls that ended in an error."""
    out = {"chat_spans": 0, "chat_errors": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
    for path in sorted(Path(root).rglob("spans.jsonl")):
        for span in _jsonl(path):
            attrs = span.get("attributes") or {}
            if attrs.get("gen_ai.operation.name") != "chat":
                continue
            out["chat_spans"] += 1
            if (span.get("status") or {}).get("status_code") == "ERROR" or "error.type" in attrs:
                out["chat_errors"] += 1
            out["input_tokens"] += int(attrs.get("gen_ai.usage.input_tokens") or 0)
            out["output_tokens"] += int(attrs.get("gen_ai.usage.output_tokens") or 0)
            out["cache_read_input_tokens"] += int(attrs.get("gen_ai.usage.cache_read.input_tokens") or 0)
    return out


VLLM_COUNTERS = {
    "prompt_tokens": "prompt_tokens_total",
    "generation_tokens": "generation_tokens_total",
    "requests": "request_success_total",
    "prefix_cache_queries": "prefix_cache_queries_total",
    "prefix_cache_hits": "prefix_cache_hits_total",
    "preemptions": "num_preemptions_total",
}


def verify_vllm(files):
    """The model servers' own counters over the run (`vllm.json`, the demo's `VllmSampler` series):
    each server sampled at least twice, its counters never going down (a restart would). Counts the
    run's prompt and generated tokens and successful requests, summed over the servers."""
    from wfMiniAPI.telemetry.run import ComponentReport

    path = Path(files) / "vllm.json"
    if not path.exists():
        return ComponentReport(False, reasons=("vllm.json missing",))
    raw = json.loads(path.read_text())
    totals = {k: 0.0 for k in VLLM_COUNTERS}
    reasons = []
    for url, s in raw.get("series", {}).items():
        if len(s.get("t", [])) < 2:
            reasons.append(f"{url}: fewer than two samples")
            continue
        for key, name in VLLM_COUNTERS.items():
            vals = [v for v in s.get(name, []) if v is not None]
            if len(vals) < 2:
                continue
            if any(b < a for a, b in itertools.pairwise(vals)):
                reasons.append(f"{url}: {name} went down (a server restarted in the run)")
            totals[key] += vals[-1] - vals[0]
    counts = {k: int(v) for k, v in totals.items()}
    counts.update(servers=len(raw.get("series", {})), sample_errors=raw.get("errors", 0))
    return ComponentReport(not reasons, counts=counts, reasons=tuple(reasons))


def chat_spans_match_the_requests(run):
    """Flowgentic's `chat` spans (from every process) equal its fleet's requests (its metrics): no
    span was dropped or lost between the processes and the run's files."""
    c = run.components["flowgentic"]["counts"]
    return c.get("chat_spans") == c.get("fleet_requests"), {
        "chat_spans": c.get("chat_spans"),
        "fleet_requests": c.get("fleet_requests"),
        "chat_errors": c.get("chat_errors"),
    }


def tokens_match_the_servers(run):
    """The tokens Flowgentic recorded on its `chat` spans equal the model servers' own counters over
    the run: prompt tokens, generated tokens, and successful requests."""
    f = run.components["flowgentic"]["counts"]
    v = run.components["vllm"]["counts"]
    pairs = {
        "prompt_tokens": (f.get("input_tokens"), v.get("prompt_tokens")),
        "generated_tokens": (f.get("output_tokens"), v.get("generation_tokens")),
        "requests": (f.get("chat_spans", 0) - f.get("chat_errors", 0), v.get("requests")),
    }
    return all(a == b for a, b in pairs.values()), {k: {"flowgentic": a, "servers": b} for k, (a, b) in pairs.items()}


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
            n += r.get("simulations", 0)  # the application's own count (AgentDefinition.rows)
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

    met = metrics_of_dir(run / "otel") if any((run / "otel").rglob("metrics.jsonl")) else None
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

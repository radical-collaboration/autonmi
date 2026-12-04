"""Verify a run's rows and model servers, check the run's components together, and summarize it.

    python -m autonmi.assemble RUN_DIR

A campaign's `check()` registers these verifiers on the run's wfMiniAPI `MiniApp` by import path:
`verify_rows` and `verify_vllm` for components, `simulations_match`, `fleet_calls_match` and
`tokens_match_the_servers` for the checks across them. The run's manifest and report
(`launcher/*.wfminiapi.manifest.json`, `*.report.json`) record the paths, and `python -m
wfMiniAPI.verify RUN_DIR/launcher` imports them from the manifest to verify the run again offline,
on its own files. So their names and signatures are fixed, and each must still read the files
earlier runs wrote: otherwise every run recorded before the change fails its offline verification.

`assemble` summarizes the verified report, the populations' RHAPSODY checkpoints and Flowgentic's
export into `summary.json`, and checks nothing again. The command prints the summary's headline and
each check, and exits 0 when the run's telemetry is complete and every check passes, else 1.
"""

from __future__ import annotations

import glob
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from autonmi.agent import TASK_COUNTS

if TYPE_CHECKING:
    from wfMiniAPI.telemetry.run import ComponentReport, Run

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
    """Read one population's checkpoint: its first event's time, and its completed tasks' end times.

    A population's engine runs only its agents' task tools, so every completed task is one of
    theirs (the `simulations` of the rows).
    """
    sim_ends, first = [], None
    for rec in _jsonl(path):
        if rec.get("section") != "event":
            continue
        t = rec.get("event_time")
        if first is None and t is not None:
            first = t
        if rec.get("event_type") == "TaskCompleted":
            sim_ends.append(t)
    return {"sim_ends": sorted(sim_ends), "t0": first}


_VLLM_COUNTERS = {
    "prompt_tokens": "prompt_tokens_total",
    "generation_tokens": "generation_tokens_total",
    "requests": "request_success_total",
    "prefix_cache_queries": "prefix_cache_queries_total",
    "prefix_cache_hits": "prefix_cache_hits_total",
    "preemptions": "num_preemptions_total",
}


def verify_vllm(files: str | Path) -> ComponentReport:
    """Verify the model servers' own counters over the run, and count what the servers served.

    Reads `vllm.json` as a mini-app writes it: an `autonmi.vllm.VllmSampler`'s `raw()`, and, when
    the mini-app could read them, the model job's endpoints at the run's end (`endpoints_at_end`).
    A server that restarted during the run (a counter went down), or a model job that moved
    (requeued on endpoints the sampler did not follow), leaves counters that do not cover the run:
    the counts then say `comparable: False`, and why, and `tokens_match_the_servers` does not
    compare them. Both are outages the fleet waits out (`autonmi.models`), not a failed run.

    Args:
        files: The component's directory, `RUN_DIR/vllm`.

    Returns:
        Complete when `vllm.json` exists and every server was sampled at least twice. The counts
        hold `prompt_tokens`, `generation_tokens`, `requests` (successful), `prefix_cache_queries`,
        `prefix_cache_hits` and `preemptions` over the run, summed over the servers; then
        `servers`, `sample_errors`, `comparable` and `not_comparable`.
    """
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
    counts: dict = {k: int(v) for k, v in totals.items()}
    counts.update(
        servers=len(raw.get("series", {})),
        sample_errors=raw.get("errors", 0),
        comparable=not not_comparable,
        not_comparable=not_comparable,
    )
    return ComponentReport(not reasons, counts=counts, reasons=tuple(reasons))


def tokens_match_the_servers(run: Run) -> tuple[bool, dict]:
    """Check the tokens and successful calls the fleets counted against the model servers' counters.

    Compares the prompt tokens, generated tokens and successful requests in Flowgentic's export
    (`flowgentic.telemetry`'s `check_servers`) with the servers' counters over the run, as
    `verify_vllm` counted them. Passes without comparing when those counters do not cover the run.

    Args:
        run: The run, as wfMiniAPI gives it to a check: the verdicts of its `flowgentic` and `vllm`
            components.

    Returns:
        Whether the counts match, and the detail: each count from both sides and the problems
        found, or `compared: False` and why.
    """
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
}  # Flowgentic's agent states, in the three categories of `agent_states_over_time`


def verify_rows(files: str | Path) -> ComponentReport:
    """Verify the agents' rows, one file per population (`agents-p000.jsonl`, ...), and count them.

    When the agents called each other, each population's called runs have rows too
    (`calls-p000.jsonl`, ...). Their model calls and tasks count with the agents', since they ran
    on the population's fleet and engine; they are not agents, and have no ends of their own here.

    Args:
        files: The component's directory, `RUN_DIR/app`.

    Returns:
        Complete when there is at least one rows file. The counts hold `agents`; `ends`, the agents
        by how each ended (finished, done without its result, or the row's status: failed,
        cancelled, interrupted); `model_calls`, the called runs' included; `tasks`, per
        population, the task counts AUTONMI recorded for its agents and its called runs
        (`tasks_ok`, ...), or None when no row has them; `simulations`, per population, the
        application's own count where its rows give one; the agents whose two counts differ
        (`simulations_differ`, the first 20, and `simulations_differ_count`); and `called_runs`.
    """
    from wfMiniAPI.telemetry.run import ComponentReport

    found = sorted(Path(files).glob("agents-p*.jsonl"))
    if not found:
        return ComponentReport(False, reasons=("no agents-p*.jsonl",))
    sims: dict[str, int] = {}
    tasks: dict[str, dict[str, int]] = {}
    ends: dict[str, int] = defaultdict(int)
    differ: list[str] = []
    agents = calls = called = 0
    recorded = False
    for path in found:
        population = path.stem.split("-", 1)[1]  # agents-p000 -> p000, the population's part name
        n, counted = 0, False
        t = dict.fromkeys(TASK_COUNTS, 0)
        runs = path.with_name(f"calls-{population}.jsonl")  # the called runs it answered, if any
        for r in _jsonl(runs) if runs.exists() else ():
            called += 1
            calls += r.get("model_calls", 0)
            for k in TASK_COUNTS:
                t[k] += r.get(k) or 0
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
        "called_runs": called,
    }
    return ComponentReport(True, counts=counts)


def _end(row: dict) -> str:
    """Return how an agent ended: finished (done, with its result), done without its result, or its status."""
    status = row.get("status")
    if status == "done":
        return "finished" if row.get("finished") else "done_without_result"
    return status or "unknown"


def simulations_match(run: Run) -> tuple[bool, dict]:
    """Check each population's engine tasks against the tasks recorded for its agents.

    Per population, the tasks its engine completed and failed must equal the `tasks_ok` and
    `tasks_failed` AUTONMI recorded for its agents, and the application's own count, where its rows
    give one (`simulations`), must equal the tasks each agent completed. A population's engine runs
    only its agents' task tools, so every task it ran counts. Rows without AUTONMI's task counts
    compare the application's count with the engine's completed tasks instead. A population with
    no part (`PopulationConfig.rhapsody_telemetry=False`) is left out; one whose part was handed
    out but never reported has already made the run's telemetry incomplete.

    Args:
        run: The run, as wfMiniAPI gives it to a check: its parts and the verdict of its
            `application` component.

    Returns:
        Whether the counts match, and the detail: the engine's counts, the recorded ones, the
        application's, the agents whose count differs, and the populations left out.
    """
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


def fleet_calls_match(run: Run) -> tuple[bool, dict]:
    """Check the fleets' successful model calls in Flowgentic's export against the agents' rows.

    A call that took several requests, as after an outage, is one call.

    Args:
        run: The run, as wfMiniAPI gives it to a check: the verdicts of its `flowgentic` and
            `application` components.

    Returns:
        Whether the counts match, and the detail: both counts, and the export's failed calls,
        requests and retries.
    """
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
    """Summarize a run into `RUN_DIR/summary.json`, from its verified report and its files.

    Reads `campaign.json`, the run's MiniApp report (`launcher/*.wfminiapi.report.json`), each
    population's RHAPSODY checkpoint and `population.json`, and Flowgentic's export (`otel/`).
    Checks nothing again: without exactly one report, the summary's `telemetry_complete` check
    fails and `ok` is false.

    Returns:
        The summary, as written; the docs' run directory reference lists its keys.

    Raises:
        FileNotFoundError: The run has no `campaign.json`.
        ValueError: `campaign.json`, the report or a checkpoint is not valid JSON, as a checkpoint
            cut short when its run was killed.
    """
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
    """Return where population `name` ran: its process's node, and the nodes its engine's workers could use."""
    try:
        stats = json.loads((run / "populations" / name / "population.json").read_text())
    except (OSError, ValueError):
        return {}
    return {"node": stats.get("node"), "backend_nodes": stats.get("backend_nodes")}


def main(argv: list[str]) -> int:
    """Assemble the run directory `argv[1]`, and print the summary's headline and each check.

    Args:
        argv: The command line, as `sys.argv`: the program, then the run directory.

    Returns:
        The exit status: 0 when the summary says `ok`, else 1.
    """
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

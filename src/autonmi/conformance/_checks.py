"""The kit's checks: each reads a run directory, or compares two runs' rows, and says what it found.

Every check is a `Finding`: the run it is about, what it checks, whether it holds, what was found,
the clause of the agent contract it checks, and who fixes a failure (the application, the
framework, or either). `CLAUSES` is the contract, clause by clause, under the numbers the docs
publish (Agent definitions, "The contract"); the report prints a broken clause's text under its
failure.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from autonmi.agent import CALL_COUNTS, ROW_FIELDS, TASK_COUNTS
from autonmi.calls import CALL_CHECKS, records
from autonmi.campaign import _split
from autonmi.conformance._instrument import KIT_DIR

__all__ = ["CAMPAIGN_CHECKS", "CLAUSES", "Finding", "RunResult", "check_run", "compare"]

# The published contract: docs/concepts/agents.md holds the same clauses, word for word (a test
# compares them). A clause keeps its number when its text changes, a new clause takes the next
# number, and a number is never reused.
CLAUSES = {
    # the definition
    "C1": "The definition has `name`, `knobs`, `agents()`, `build(pop)`, `rows(pop)`, `verify(rows, store)`, "
    "`stub(replica)` and `services(run_dir, servers)`.",
    "C2": "`build(pop)` returns a `ToolAgent` (the model picks each step) or a `ScriptedAgent` (the "
    "application's code does).",
    "C3": "The definition, its factory, its task functions and what it hands to a task live at a module's top "
    "level and pickle: under Dragon each population's process receives the definition pickled.",
    "C4": "`agents()` gives the same agents, with unique string ids, in the same order, every time it is "
    "called, and their inputs pickle.",
    "C5": "`build(pop)` only sets up; per-population state goes in `pop.state`.",
    "C6": "`stub(replica)` returns a Flowgentic transport that answers from the agent and its messages only, "
    "never from timing or from the agent's population.",
    # agents, tasks and the store
    "C7": "A task's function is safe to run again for the same call: AUTONMI may run it again, as after a worker dies.",
    "C8": "A scripted agent's state is plain data that pickles and changes only through what `step` returns, "
    "and an agent's end and result do not depend on whether it suspended.",
    "C9": "A scripted agent uses each `call_id` once.",
    "C10": "Callbacks (`on_call`, `on_task`, `on_done`, and a scripted agent's `lookup`, `remember` and "
    "`report`) are quick and never block the event loop, and no code catches `asyncio.CancelledError`.",
    "C11": "The store's keys under `script/`, `loop/`, `remote/` and `calls/` are AUTONMI's: they hold "
    "suspended agents' state, remote-side agents' state and the populations' endpoints.",
    "C12": "An agent should keep what it needs to go on in its saved state and the store, so that it can "
    "resume in another process; not required until a population's agents can resume elsewhere.",
    # rows and checks
    "C13": "`rows(pop)` returns one row per id in `pop.agent_ids`, whatever the agent's end.",
    "C14": "Every row has `agent_id` (a string) and `finished` (a bool, true only when the agent's status is "
    "done), and rows serialise to JSON.",
    "C15": "A row's `simulations`, if it has one, counts its agent's tasks that completed, a failed agent's included.",
    "C16": "No row sets a field AUTONMI adds: " + ", ".join(f"`{f}`" for f in ROW_FIELDS) + ".",
    "C17": "`verify(rows, store)` returns the application's checks and does not raise; under the stub they pass.",
    "C18": "Under the stub, every agent ends done and finished.",
    # what AUTONMI guarantees
    "C19": "Every agent runs once, to an end: done, failed, cancelled or interrupted. One agent's failure never "
    "stops another.",
    "C20": "Agents start in `agents()` order, at most `max_live` live at once, suspended ones included.",
    "C21": "An agent that suspends is saved to the store and resumed in the same process once every task it "
    "named has ended; no task is submitted again, and nothing of the agent is left in the store once it ends.",
    "C22": "Every task an agent asks for is a task of its population's engine.",
    "C23": "Every model call goes through the population's fleet, and is counted once, in its agent's row.",
    "C24": "AUTONMI counts each agent's tasks by how they ended, from the tool runtime's records, and adds the "
    "counts to its row.",
    "C25": "AUTONMI writes each population's rows to `<run>/app/agents-p<index>.jsonl`, with its fields added.",
    "C26": "The run's report counts the agents by how they ended, and the campaign's check "
    "`every_done_agent_has_its_result` fails a run in which an agent ended done without its result.",
    "C27": "Each component's telemetry is complete, and the run's `MiniApp` report says so.",
    # calls between agents
    "C28": "With calls on, the definition has `can_be_called(agent_id)`, a test of which ids other agents may "
    "call, which gives the same answer for an id every time, in every process.",
    "C29": "The stub, the agent's tools and its callbacks but `on_done` also serve called runs: runs of the "
    "population's agent whose ids are not ids of `agents()` (`autonmi.calls.called(run_id)` gives the id called).",
    "C30": "A call runs as a fresh run of the agent, in the population that a2a-hpc's hash names, on a host of its "
    "own: it never waits behind the population's agents and takes none of `max_live`'s slots.",
    "C31": "Every call an agent makes ends in a reply, a failure or a refusal, and AUTONMI records it on the "
    "caller's side.",
    "C32": "AUTONMI writes a row for every called run to `<run>/app/calls-p<index>.jsonl`, and calls made match "
    "calls served, across the populations.",
    "C33": "Every population answers calls until every population's agents have ended.",
    "C34": "A called run's own calls are refused (calls go one level deep).",
}

# the campaign's own checks, which it writes beside the application's (app/checks.json, the run's report)
CAMPAIGN_CHECKS = (
    "every_agent_has_a_row",
    "every_done_agent_has_its_result",
    "every_population_ran",
    "population_telemetry_complete",
    *CALL_CHECKS,
)

# the clauses that AUTONMI's checks of a run check: the campaign's own, and those it adds to the run's
# MiniApp report (`autonmi.assemble`'s)
_RUN_CHECKS = {
    "every_agent_has_a_row": ("C13",),
    "every_done_agent_has_its_result": ("C26",),
    "every_population_ran": ("C19",),
    "population_telemetry_complete": ("C27",),
    "simulation_tasks_match_the_application": ("C15", "C22"),
    "fleet_calls_match_the_rows": ("C23",),
    "tokens_match_the_servers": ("C23",),
    "every_call_ended": ("C31",),
    "calls_made_match_calls_served": ("C30", "C32"),
    "every_called_run_has_a_row": ("C32",),
}


@dataclass
class Finding:
    """One check of the definition, of one run, or of two runs against each other.

    Attributes:
        run: What the check is about: `static` (the definition), a run's name, `<run> vs one` (a
            comparison), `dragon` (a skipped Dragon run), `script` (the mini-app script's shape) or
            `contract` (a clause the kit cannot check yet).
        name: What it checks, as a sentence.
        ok: Whether it holds. A skipped check holds.
        detail: What was found; for a skipped check, why it was skipped.
        clause: The clause or clauses of the contract it checks, comma-separated (`C13`,
            `C15, C22`), as the docs' Agent definitions page numbers them; empty for a check of the
            run itself, such as its exit status.
        fix: Who fixes a failure: `application`, `framework`, or `either`, when the cause may lie
            on either side, as when the run itself failed and the failure may follow from it.
        skipped: Whether the check was not made here (no Dragon, no clone of workflow-mini-apps).
    """

    run: str
    name: str
    ok: bool
    detail: str = ""
    clause: str = ""
    fix: str = "application"
    skipped: bool = False

    def to_dict(self) -> dict:
        """Return the finding's fields, as `conformance.json` holds them."""
        return asdict(self)


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _report(run: Path) -> dict:
    found = sorted((run / "launcher").glob("*.wfminiapi.report.json"))
    return (_json(found[0]) or {}) if len(found) == 1 else {}


def _some(items, n: int = 5) -> str:
    items = list(items)
    more = f" and {len(items) - n} more" if len(items) > n else ""
    return ", ".join(str(i) for i in items[:n]) + more


@dataclass
class RunResult:
    """What a run's checks need of it, and what the comparisons across runs use."""

    label: str
    rows: dict  # agent id -> its row, with the kit's own count of its completed tasks, `kit_tasks_ok`
    findings: list
    broke: bool = False  # the run itself failed (it raised, or a population failed): its rows may be cut short


def check_run(
    run: Path,
    label: str,
    ids: list[str],
    populations: int,
    *,
    suspended: bool = False,
    calls: bool = False,
    output: str = "",
) -> RunResult:
    """Every check of one run, from its directory; with `calls`, of the calls its agents made too."""
    out: list[Finding] = []

    def found(name: str, ok: bool, detail: str = "", clause: str = "", fix: str = "application", skipped=False):
        out.append(Finding(label, name, bool(ok), detail, clause, fix, skipped))

    kit = run / KIT_DIR
    meta = _json(kit / "run.json") or {}
    failure = _json(run / "app" / "failure.json")
    rc = meta.get("exit")
    # a run that failed only its checks still has whole rows; one that raised, or whose campaign
    # failed, may not: then a missing row or an agent that did not finish may be the framework's doing
    broke = rc is None or (rc != 0 and bool(failure or meta.get("error")))
    blame = "either" if broke else "application"
    after = "; the run failed (see its first finding)" if broke else ""
    why = []
    if rc != 0:
        why.append(f"exit status {rc}" if rc is not None else "the run left no record (conformance/run.json)")
        if failure:
            why.append(f"the campaign's failure: {json.dumps(failure)[:1500]}")
        if meta.get("error"):
            why.append("its error: " + meta["error"].strip().splitlines()[-1][:500])
        elif rc is None and output:
            lines = [ln for ln in output.strip().splitlines() if " WARNING " not in ln]
            why.append("its output ends: " + "\n".join(lines)[-1500:])
        elif rc == 1:
            why.append("the run's checks failed: the other findings say which")
        why.append(f"its output: {run / 'kit-output.txt'}")
    found("the run ends in its time limit, with exit status 0", rc == 0, "; ".join(why), "", "either")

    # --- rows ---
    expected = {f"p{i:03d}": part for i, part in enumerate(_split(ids, populations))} if ids else {}
    rows: dict[str, dict] = {}
    raw: dict[str, dict] = {}
    tasks: dict[str, dict] = {}
    tasks_by_pop: dict[str, dict] = {}
    problems = []
    for name, want in expected.items():
        path = run / "app" / f"agents-{name}.jsonl"
        if not path.exists():
            problems.append(f"{name} wrote no rows (app/agents-{name}.jsonl)")
            continue
        got = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        got_ids = [r.get("agent_id") for r in got]
        missing = [i for i in want if i not in got_ids]
        strange = [i for i in got_ids if i not in want]
        twice = sorted({i for i in got_ids if got_ids.count(i) > 1})
        if missing or strange or twice:
            parts = [f"{name} has {len(got)} rows for {len(want)} agents"]
            if missing:
                parts.append(f"missing: {_some(missing)}")
            if strange:
                parts.append(f"not its agents: {_some(strange)}")
            if twice:
                parts.append(f"twice: {_some(twice)}")
            problems.append("; ".join(parts))
        for r in got:
            rows[r.get("agent_id")] = r
        if (f := _json(kit / f"raw-rows-{name}.json")) is not None:
            raw[name] = f
        t = _json(kit / f"tasks-{name}.json") or {}
        tasks.update(t)
        tasks_by_pop[name] = t
    problems_with_rows = bool(problems) or not expected
    found(
        "one row per agent, in its population's file",
        bool(expected) and not problems,
        ("; ".join(problems) + (after if problems else "")) if expected else "no agents' ids: the static checks failed",
        "C13",
        blame,
    )
    raw_rows = [r for f in raw.values() for r in f.get("rows", [])]
    if raw:
        bad = [
            f"{r.get('agent_id', '?')}: {', '.join(k for k, t in (('agent_id', str), ('finished', bool)) if not isinstance(r.get(k), t))}"
            for r in raw_rows
            if not isinstance(r.get("agent_id"), str) or not isinstance(r.get("finished"), bool)
        ]
        unserialisable = [f"{n}: {f['error']}" for n, f in raw.items() if not f.get("serialisable")]
        detail = []
        if bad:
            detail.append(f"{len(bad)} rows lack a string agent_id or a bool finished: {_some(bad, 3)}")
        if unserialisable:
            detail.append(f"rows that do not serialise to JSON: {_some(unserialisable, 2)}")
        found("every row has agent_id and finished, and serialises", not detail, "; ".join(detail), "C14")
        reserved = sorted({k for r in raw_rows for k in r if k in ROW_FIELDS})
        found(
            "no row sets a field AUTONMI adds",
            not reserved,
            f"the application sets {', '.join(reserved)}, which AUTONMI overwrites" if reserved else "",
            "C16",
        )
    else:
        found("every row has agent_id and finished, and serialises", False, "no rows reached the kit", "C14", "either")

    for a, r in rows.items():
        r["kit_tasks_ok"] = (tasks.get(a) or {}).get("ok", 0)
    made, served, call_stats = records(run) if calls else ({}, {}, {})
    called_rows = [r for rs in served.values() for r in rs]
    if rows:
        if not any("tasks_ok" in r for r in rows.values()):
            found(
                "AUTONMI's task counts in each row equal the kit's records",
                False,
                "the rows carry none",
                "C24",
                "framework",
            )
        else:
            wrong = [
                f"{a}: {', '.join(f'{k} {r.get(k)} vs {(tasks.get(a) or {}).get(o, 0)}' for k, o in TASK_COUNTS.items() if r.get(k) != (tasks.get(a) or {}).get(o, 0))}"
                for a, r in rows.items()
                if any(r.get(k) != (tasks.get(a) or {}).get(o, 0) for k, o in TASK_COUNTS.items())
            ]
            found(
                "AUTONMI's task counts in each row equal the kit's records",
                not wrong,
                f"{len(wrong)} agents differ (row vs kit): {_some(wrong, 3)}" if wrong else "",
                "C24",
                "framework",
            )

    # --- each agent's end ---
    if rows:
        statuses = Counter(r.get("status") for r in rows.values())
        unfinished = [a for a, r in rows.items() if r.get("status") != "done" or not r.get("finished")]
        errors = Counter(str(r.get("error")).split(":", 1)[0] for r in rows.values() if r.get("error"))
        detail = ""
        if unfinished:
            first_error = next((f"{a}: {rows[a]['error']}" for a in unfinished if rows[a].get("error")), "")
            detail = (
                f"{len(unfinished)} of {len(rows)} agents did not end done and finished ({_some(unfinished)}); "
                f"statuses {dict(statuses)}; errors by type {dict(errors)}"
                + (f"; first: {first_error[:400]}" if first_error else "")
            )
        found("under the stub, every agent ends done and finished", not unfinished, detail + after, "C18", blame)
        odd = [a for a, r in rows.items() if r.get("finished") and r.get("status") != "done"]
        found(
            "finished only when the agent's status is done",
            not odd,
            f"finished, yet not done: {_some(f'{a} ({rows[a].get("status")})' for a in odd)}" if odd else "",
            "C14",
        )
        if any("simulations" in r for r in raw_rows):
            wrong = [
                f"{a}: {r.get('simulations')} counted, {r['kit_tasks_ok']} completed"
                for a, r in rows.items()
                if r.get("simulations") != r["kit_tasks_ok"]
            ]
            found(
                "simulations counts the agent's tasks that completed",
                not wrong,
                f"{len(wrong)} agents differ: {_some(wrong, 3)}" if wrong else "",
                "C15",
            )

    # --- the engines' tasks ---
    report = _report(run)
    parts = report.get("parts") or {}
    if expected and parts:
        mismatch = []
        for name in expected:
            engine = (parts.get(name) or {}).get("tasks") or {}
            ours = Counter()
            for c in tasks_by_pop.get(name, {}).values():
                ours.update(c)
            pairs = (("completed", "ok"), ("failed", "error"), ("canceled", "cancelled"))
            diff = [
                f"{e} {engine.get(e, 0)} vs {ours.get(k, 0)}" for e, k in pairs if engine.get(e, 0) != ours.get(k, 0)
            ]
            if diff:
                mismatch.append(f"{name}: engine against the agents' task records: {', '.join(diff)}")
        found(
            "each population's engine ran exactly its agents' tasks",
            not mismatch,
            "; ".join(mismatch),
            "C22",
            "framework",
        )

    # --- Flowgentic's export ---
    try:
        from flowgentic.telemetry import read_export

        export = read_export(run / "otel")
    except Exception as exc:  # noqa: BLE001
        found("Flowgentic's export reads", False, f"{type(exc).__name__}: {exc}", "C27", "framework")
        export = None
    if export is not None:
        problems = export.check()
        found(
            "Flowgentic's export is complete, with a chat span per call",
            not problems,
            "; ".join(problems)[:1500],
            "C27",
            "framework",
        )
        succeeded = export.calls - export.failed_calls
        in_rows = sum(r.get("model_calls") or 0 for r in [*rows.values(), *called_rows])  # called runs' too
        detail = (
            "" if succeeded == in_rows else f"export {succeeded} ({export.failed_calls} failed besides), rows {in_rows}"
        )
        if detail and problems_with_rows:
            detail += "; the rows are incomplete (see 'one row per agent')"
        found(
            "the rows' model calls equal the export's successful calls",
            succeeded == in_rows,
            detail,
            "C23",
            "either" if problems_with_rows else "framework",
        )
        if export.agents:
            last = export.agents[-1][1]
            live = {k: v for k, v in last.items() if k != "done" and v}
            found(
                "no agent in flight at the export's end",
                not live,
                f"at the last export: {live}" if live else "",
                "C19",
                "framework",
            )
        else:
            found(
                "no agent in flight at the export's end",
                False,
                "the export holds no flowgentic.agents",
                "C27",
                "framework",
            )

    # --- the MiniApp report ---
    if not report:
        found("the run's MiniApp report", False, "no launcher/*.wfminiapi.report.json", "C27", "framework")
    else:
        problems = []
        if not report.get("telemetry_complete"):
            problems.append(f"telemetry incomplete: {_some(report.get('reasons') or ['no reason given'], 3)}")
        if expected and sorted(parts) != sorted(expected):
            problems.append(f"parts {sorted(parts)} for populations {sorted(expected)}")
        for name, part in parts.items():
            if not part.get("telemetry_complete"):
                problems.append(f"{name}: telemetry incomplete: {_some(part.get('reasons') or [], 2)}")
        components = report.get("components") or {}
        for c in ("flowgentic", "application"):
            if c not in components:
                problems.append(f"no {c} component")
            elif not components[c].get("complete"):
                problems.append(f"{c}: {_some(components[c].get('reasons') or ['incomplete'], 3)}")
        found(
            "the run's MiniApp report: telemetry complete, a part per population, both components",
            not problems,
            "; ".join(problems)[:1500],
            "C27",
            "framework",
        )
        ends = ((components.get("application") or {}).get("counts") or {}).get("ends")
        mine_ends = Counter(_end(r) for r in rows.values())
        found(
            "the run's report counts the agents by how they ended",
            ends is not None and Counter(ends) == mine_ends,
            "the report counts no ends"
            if ends is None
            else ("" if Counter(ends) == mine_ends else f"report {ends}, rows {dict(mine_ends)}"),
            "C26",
            "framework",
        )
        own = {c["name"] for c in (_json(run / "app" / "checks.json") or [])} - set(CAMPAIGN_CHECKS)
        failing = [c for c in report.get("checks") or [] if not c.get("ok")]
        mine = [c for c in failing if c.get("name") in own]
        theirs = [c for c in failing if c.get("name") not in own]
        found(
            "the application's own checks pass",
            not mine,
            "; ".join(f"{c['name']}: {json.dumps(c.get('detail'), default=str)[:300]}" for c in mine),
            "C17",
        )
        found(
            "AUTONMI's checks of the run pass",
            not theirs,
            "; ".join(f"{c['name']}: {json.dumps(c.get('detail'), default=str)[:300]}" for c in theirs),
            _cited(c.get("name") for c in theirs) if theirs else _cited(_RUN_CHECKS),
            "either",
        )
        if (run / "launcher").is_dir():
            again = subprocess.run(
                [sys.executable, "-m", "wfMiniAPI.verify", str(run / "launcher")],
                capture_output=True,
                text=True,
                check=False,
                timeout=600,
            )
            found(
                "workflow-mini-apps' offline verifier agrees",
                again.returncode == report.get("exit_hint"),
                ""
                if again.returncode == report.get("exit_hint")
                else f"it exits {again.returncode}, the report's exit_hint is {report.get('exit_hint')}: "
                + (again.stdout + again.stderr).strip()[-600:],
                "C27",
                "framework",
            )

    if calls:
        _check_calls(run, rows, made, served, call_stats, found, blame, after)

    # --- tasks run again ---
    reruns = [r for name in expected for r in (_json(kit / f"rerun-{name}.json") or [])]
    if (kit / "run.json").exists() and (_json(kit / "run.json") or {}).get("args", {}).get("rerun"):
        failed = [f"{r['agent_id']}/{r['call_id']} ({r['tool']}): {r.get('error')}" for r in reruns if not r.get("ok")]
        same = sum(1 for r in reruns if r.get("same"))
        detail = (
            f"{len(failed)} of {len(reruns)} failed when run again: {_some(failed, 2)}"
            if failed
            else f"{len(reruns)} tasks ran again; {same} gave the same value"
            + ("" if same == len(reruns) else " (the others differ, as timings in a value do)")
        )
        found(
            "a completed task runs again for the same call",
            not failed,
            detail if reruns else "skipped: no completed task to run again",
            "C7",
            skipped=not reruns,
        )

    # --- suspension and the store ---
    store = _json(kit / "store.json")
    if store and store.get("checked"):
        left = store.get("left") or []
        found(
            "nothing of an ended agent is left in the store",
            not left,
            f"the runners' keys left: {_some(left)}" if left else "",
            "C21",
            "framework",
        )
    elif store:
        found(
            "nothing of an ended agent is left in the store",
            True,
            f"skipped: {store.get('why') or 'the store was not listed'}",
            "C21",
            "framework",
            skipped=True,
        )
    if suspended and rows:
        never = [a for a, r in rows.items() if sum((tasks.get(a) or {}).values()) and not r.get("suspensions")]
        found(
            "every agent that ran a task suspended",
            not never,
            f"{len(never)} agents ran tasks and never suspended: {_some(never)}" if never else "",
            "C21",
            "either",
        )
        diff = []
        for name in expected:
            stats = _json(run / "populations" / name / "population.json") or {}
            runner = (stats.get("runner") or {}).get("suspensions")
            in_rows = sum(rows[a].get("suspensions") or 0 for a in expected[name] if a in rows)
            in_rows += sum(r.get("suspensions") or 0 for r in served.get(name, []))  # its called runs'
            if runner != in_rows:
                diff.append(f"{name}: the runner {runner}, the rows {in_rows}")
        found("the runners' suspensions equal the rows'", not diff, "; ".join(diff), "C21", "framework")
    return RunResult(label, rows, out, broke)


def _check_calls(run: Path, rows: dict, made: dict, served: dict, stats: dict, found, blame: str, after: str) -> None:
    """Check the calls a run's agents made, beside the campaign's own checks (`autonmi.calls.checks`)."""
    calls = [r for rs in made.values() for r in rs]
    if not calls:
        found(
            "the agents call each other",
            True,
            "skipped: the stub's agents made no call, so C29 to C33 are not exercised",
            "C29, C30, C31, C32, C33",
            skipped=True,
        )
        return
    called = [r for rs in served.values() for r in rs]
    statuses = Counter(r.get("status") for r in called)
    undone = [r.get("run_id") for r in called if r.get("status") != "done"]
    first = next((f"{r.get('run_id')}: {r.get('error')}" for r in called if r.get("error")), "")
    found(
        "under the stub, every called run ends done",
        bool(called) and not undone,
        (
            f"{len(undone)} of {len(called)} called runs did not end done ({_some(undone)}); statuses {dict(statuses)}"
            + (f"; first error: {first[:400]}" if first else "")
            + after
        )
        if undone
        else ("" if called else f"{len(calls)} calls made, no called run" + after),
        "C29",
        blame,
    )
    by_caller: dict[str, Counter] = {}
    for r in calls:
        by_caller.setdefault(r.get("caller"), Counter())[r.get("outcome")] += 1
    wrong = [
        f"{a}: {', '.join(f'{k} {r.get(k)} vs {(by_caller.get(a) or {}).get(o, 0)}' for k, o in CALL_COUNTS.items())}"
        for a, r in rows.items()
        if any(r.get(k) != (by_caller.get(a) or {}).get(o, 0) for k, o in CALL_COUNTS.items())
    ]
    found(
        "AUTONMI's call counts in each row equal the calls' records",
        not wrong,
        f"{len(wrong)} agents differ (row vs records): {_some(wrong, 3)}" if wrong else "",
        "C31",
        "framework",
    )
    coordinator = _json(run / "app" / "calls.json") or {}
    problems = []
    if len(coordinator.get("done") or []) != len(stats):
        problems.append(
            f"the campaign heard {len(coordinator.get('done') or [])} of {len(stats)} populations end (app/calls.json)"
        )
    for name, s in stats.items():
        t = s.get("times") or {}
        if "agents_done" not in t or "stop" not in t or t["stop"] < t["agents_done"]:
            problems.append(f"{name} did not answer calls from its agents' end to the campaign's stop: times {t}")
    lost = [r.get("message_id") for r in calls if "endpoint was lost" in (r.get("why") or "")]
    if lost:
        problems.append(f"{len(lost)} calls found their endpoint gone: {_some(lost)}")
    found(
        "every population answers calls until every population's agents have ended",
        not problems,
        "; ".join(problems),
        "C33",
        "framework",
    )


def compare(base: RunResult, other: RunResult, stable: tuple[str, ...]) -> Finding:
    """Each agent's end and result are the same in `other` as in `base`."""
    fields = ("status", "finished", "model_calls", "simulations", "kit_tasks_ok", *TASK_COUNTS, *stable)
    diffs: dict[str, list[str]] = {}
    for a, b in base.rows.items():
        o = other.rows.get(a)
        if o is None:
            diffs[a] = ["no row"]
            continue
        d = [
            f"{f}: {b.get(f)!r} in {base.label}, {o.get(f)!r} in {other.label}" for f in fields if b.get(f) != o.get(f)
        ]
        if d:
            diffs[a] = d
    detail = ""
    if diffs:
        detail = f"{len(diffs)} of {len(base.rows)} agents differ: " + "; ".join(
            f"{a} ({', '.join(d[:2])})"[:300] for a, d in list(diffs.items())[:3]
        )
    clause = "C8" if other.label == "suspended" else "C6"
    broke = [r.label for r in (base, other) if r.broke]
    if broke and (diffs or not base.rows):
        detail = (detail or f"no rows in {base.label} to compare with") + f"; {' and '.join(broke)} failed"
    return Finding(
        f"{other.label} vs {base.label}",
        f"each agent's end and result are the same as in {base.label}",
        bool(base.rows) and not diffs,
        detail if base.rows or broke else f"no rows in {base.label} to compare with",
        clause,
        "either" if broke else "application",
    )


def _cited(checks) -> str:
    """Return the clauses that these of AUTONMI's checks of a run check, in their order."""
    cited = {c for name in checks for c in _RUN_CHECKS.get(name, ())}
    return ", ".join(sorted(cited, key=lambda c: int(c[1:])))


def _end(row: dict) -> str:
    """How an agent ended, as the run's report counts it (`autonmi.assemble`)."""
    status = row.get("status")
    if status == "done":
        return "finished" if row.get("finished") else "done_without_result"
    return status or "unknown"

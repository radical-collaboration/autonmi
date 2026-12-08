"""One step of the kit, in a process of its own: the static checks, or one run of the application.

    python -m autonmi.conformance._run static --definition pkg.module:factory --agents 24 --run-dir DIR
    python -m autonmi.conformance._run run --definition pkg.module:factory --agents 24 --populations 2 \
        --run-dir DIR [--runtime dragon] [--suspend-all] [--max-live 6] [--calls '{"serving": 2}']

A run is a workflow mini-app, with the shape workflow-mini-apps requires: the script builds the
engine and its telemetry, attaches `wfMiniAPI.api.MiniApp`, runs the workflow inside it (the
campaign's services, its populations, its checks) and owns the shutdown. Every span is exported, so
the checks can compare spans with calls. Exit status 0 when the campaign's checks pass and the run's
telemetry is complete. The kit reads the run directory afterwards (`autonmi.conformance._checks`).

The factory is named, never passed: each step imports it, as each of Dragon's processes does.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import multiprocessing
import pickle
import sys
import time
import traceback
from pathlib import Path

from autonmi.conformance._instrument import (
    KIT_DIR,
    Instrumented,
    agent_ids_after_unpickling,
    callable_after_unpickling,
    load,
)

__all__ = ["main"]

RUNNER_PREFIXES = ("script/", "loop/", "remote/")  # the store's keys the runners own (an agent's state)


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("static", "run"))
    p.add_argument("--definition", required=True, help="module:factory; factory(agents, run_dir) -> definition")
    p.add_argument("--agents", type=int, default=24)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--populations", type=int, default=1)
    p.add_argument("--runtime", choices=("local", "dragon"), default="local")
    p.add_argument("--workers", type=int, default=4, help="simulation workers per population")
    p.add_argument("--suspend-all", action="store_true", help="every task tool suspends its agent")
    p.add_argument("--max-live", type=int, default=None)
    p.add_argument("--rerun", type=int, default=0, help="run so many completed tasks again, per population")
    p.add_argument("--mcp-servers", type=int, default=2)
    p.add_argument("--timeout", type=float, default=None, help="seconds the populations may run")
    p.add_argument("--population", default="{}", help="more PopulationConfig fields, as JSON")
    p.add_argument("--calls", default=None, help="calls between the agents: Calls fields, as JSON")
    return p.parse_args(argv)


# --- the static checks -----------------------------------------------------------------------------


def static(a: argparse.Namespace) -> int:
    """Check what needs no run, and write `static.json`: the findings, the agents' ids, and whether they call."""
    out = Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    findings: list[dict] = []
    ids: list[str] = []
    calls: list[bool] = []  # one item, True, when the definition has `can_be_called`

    def found(name: str, ok: bool, detail: str, clause: str, fix: str = "application") -> bool:
        findings.append({"name": name, "ok": bool(ok), "detail": detail, "clause": clause, "fix": fix})
        return bool(ok)

    try:
        _static(a, out, found, ids, calls)
    except Exception as exc:  # noqa: BLE001 - a failure the checks did not foresee: reported, not lost
        found("the static checks run to their end", False, _error(exc), "", "either")
    finally:
        record = {"findings": findings, "ids": ids, "calls": bool(calls)}
        (out / "static.json").write_text(json.dumps(record, indent=1) + "\n")
    return 0


def _static(a: argparse.Namespace, out: Path, found, ids: list[str], calls: list[bool]) -> None:
    try:
        factory = load(a.definition)
    except Exception as exc:  # noqa: BLE001 - reported
        found("the factory imports by its name", False, _error(exc), "C3")
        return
    found("the factory imports by its name", True, a.definition, "C3")
    try:
        (out / "factory").mkdir(exist_ok=True)
        definition = factory(a.agents, out / "factory")
    except Exception as exc:  # noqa: BLE001
        found("the factory makes a definition", False, _error(exc), "C3")
        return
    members = ("name", "knobs", "agents", "build", "rows", "verify", "stub", "services")
    missing = [m for m in members if not hasattr(definition, m)]
    found(
        "the definition has every member the kit needs",
        not missing,
        f"missing: {', '.join(missing)}" if missing else ", ".join(members),
        "C1",
    )
    if missing:
        return

    try:
        first = list(definition.agents())
        second = list(definition.agents())
        ids[:] = [s.id for s in first]
        again = [s.id for s in second]
    except Exception as exc:  # noqa: BLE001
        found("agents() gives the same unique ids every time", False, _error(exc), "C4")
        return
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    problems = []
    if ids != again:
        problems.append(f"a second call gave other ids or another order (first {ids[:3]}…, then {again[:3]}…)")
    if dupes:
        problems.append(f"ids used twice: {dupes[:5]}")
    if any(not isinstance(i, str) for i in ids):
        problems.append("ids that are not strings")
    if len(ids) != a.agents:
        problems.append(f"{len(ids)} agents for the {a.agents} the factory was asked for")
    found(
        "agents() gives the same unique ids every time",
        not problems,
        "; ".join(problems) or f"{len(ids)} agents",
        "C4",
    )
    try:
        pickle.dumps([s.input for s in first])
        found("the agents' inputs pickle", True, "", "C4")
    except Exception as exc:  # noqa: BLE001
        found("the agents' inputs pickle", False, _error(exc), "C4")

    blob = None
    try:
        blob = pickle.dumps(definition)
    except Exception as exc:  # noqa: BLE001
        found("the definition pickles, and unpickles in a new process", False, _error(exc), "C3")
    else:
        try:
            with multiprocessing.get_context("spawn").Pool(1) as pool:
                there = pool.apply(agent_ids_after_unpickling, (blob,))
            found(
                "the definition pickles, and unpickles in a new process",
                there == ids,
                "" if there == ids else f"unpickled, it gives other agents: {there[:3]}…",
                "C3",
            )
        except Exception as exc:  # noqa: BLE001
            found("the definition pickles, and unpickles in a new process", False, _error(exc), "C3")

    if hasattr(definition, "can_be_called"):
        calls.append(True)
        _can_be_called(definition, ids, blob, found)
    agent = _built(definition, ids, out, found)
    if agent is not None:
        _task_tools(agent, found)
    try:
        stub = definition.stub(0)
        complete = getattr(stub, "complete", None)
        ok = complete is not None and inspect.iscoroutinefunction(complete)
        found(
            "stub(replica) is a Flowgentic transport",
            ok,
            "" if ok else f"{type(stub).__name__} has no `async def complete(messages, tools=None, **kwargs)`",
            "C6",
        )
    except Exception as exc:  # noqa: BLE001
        found("stub(replica) is a Flowgentic transport", False, _error(exc), "C6")


def _can_be_called(definition, ids: list[str], blob: bytes | None, found) -> None:
    """`can_be_called` gives the same answer for each id every time, here and in a new process."""
    name = "can_be_called gives the same answer for an id every time, in every process"
    can = definition.can_be_called
    if not callable(can):
        found(name, False, f"can_be_called is a {type(can).__name__}, not a function of an agent's id", "C28")
        return
    try:
        first = [bool(can(i)) for i in ids]
        again = [bool(can(i)) for i in ids]
    except Exception as exc:  # noqa: BLE001
        found(name, False, _error(exc), "C28")
        return
    problems = []
    if first != again:
        differ = sum(x != y for x, y in zip(first, again, strict=True))
        problems.append(f"a second pass gave other answers for {differ} ids")
    if blob is not None:
        try:
            with multiprocessing.get_context("spawn").Pool(1) as pool:
                there = pool.apply(callable_after_unpickling, (blob, ids))
            if there != first:
                differ = sum(x != y for x, y in zip(first, there, strict=True))
                problems.append(f"a new process gave other answers for {differ} ids")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"in a new process: {_error(exc)}")
    found(name, not problems, "; ".join(problems) or f"{sum(first)} of {len(ids)} agents can be called", "C28")


def _built(definition, ids: list[str], out: Path, found):
    """`build` on a scratch population of the first agents; the agent it returns, or None."""
    from autonmi.agent import PopulationContext, ToolAgent
    from autonmi.calls import Caller, Calls
    from autonmi.scripted import ScriptedAgent
    from autonmi.store import forget_store, open_store

    spec = f"memory:conformance-static-{time.time_ns()}"
    pop = PopulationContext(
        index=0,
        agent_ids=ids[: max(1, len(ids) // 2)],
        store=open_store(spec),
        store_spec=spec,
        run_dir=out / "build",
        knobs=definition.knobs,
        # a caller with no client, so that `pop.call_tool()` builds; nothing calls here
        caller=Caller(definition, Calls()) if callable(getattr(definition, "can_be_called", None)) else None,
    )
    pop.run_dir.mkdir(parents=True, exist_ok=True)
    try:
        agent = definition.build(pop)
    except Exception as exc:  # noqa: BLE001
        found("build(pop) returns a ToolAgent or a ScriptedAgent", False, _error(exc), "C2")
        return None
    finally:
        forget_store(spec)
    ok = isinstance(agent, ToolAgent | ScriptedAgent)
    found(
        "build(pop) returns a ToolAgent or a ScriptedAgent",
        ok,
        type(agent).__name__,
        "C2",
    )
    return agent if ok else None


def _task_tools(agent, found) -> None:
    """Every task tool's function lives at a module's top level, so that a worker imports it."""
    from flowgentic.tools import TaskTool

    tools = [agent.simulate] if hasattr(agent, "simulate") else agent.tools
    tools = [t for t in tools if isinstance(t, TaskTool)]  # a scripted agent may run no simulation (None)
    bad = []
    for t in tools:
        fn = t.fn
        where = f"{getattr(fn, '__module__', '?')}:{getattr(fn, '__qualname__', '?')}"
        try:
            if "<locals>" in where or "<lambda>" in where or load(where) is not fn:
                raise LookupError("not reachable by its module and name")
            pickle.dumps(fn)
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{t.name} ({where}): {type(exc).__name__}: {exc}")
    found(
        "task tools' functions live at a module's top level",
        not bad,
        "; ".join(bad) or ", ".join(t.name for t in tools) or "no task tools",
        "C3",
    )


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:1000]


# --- one run ---------------------------------------------------------------------------------------


async def make_backend(runtime: str):
    """Return the mini-app's own backend: RHAPSODY's native one under Dragon, a thread pool locally."""
    if runtime == "dragon":
        from rhapsody.backends import DragonNativeExecutionBackend

        return await DragonNativeExecutionBackend(workers_per_node=2)
    from concurrent.futures import ThreadPoolExecutor

    from rhapsody.backends import ConcurrentExecutionBackend

    return await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=4))


async def run_miniapp(a: argparse.Namespace, run_dir: Path) -> int:
    from radical.asyncflow import WorkflowEngine
    from wfMiniAPI.api import MiniApp

    backend = await make_backend(a.runtime)
    flow = await WorkflowEngine.create(backend=backend, work_dir=str(run_dir))
    telemetry = await flow.start_telemetry(checkpoint_path=str(run_dir / "launcher"))
    app = MiniApp(flow, telemetry)
    ok = False
    try:
        async with app, flow.workflow_scope("conformance"):
            ok = await miniapp_workflow(a, flow, run_dir, app)
    finally:
        try:
            await flow.shutdown()
        finally:
            await telemetry.stop()
            app.verify()
    return 0 if ok and app.report.exit_hint == 0 else 1


async def miniapp_workflow(a: argparse.Namespace, flow, run_dir: Path, app) -> bool:
    from autonmi import Calls, Campaign, CampaignConfig
    from autonmi.population import PopulationConfig
    from autonmi.telemetry import Telemetry

    definition = Instrumented(load(a.definition)(a.agents, run_dir), suspend_all=a.suspend_all, rerun=a.rerun)
    extra = json.loads(a.population)
    campaign = Campaign(
        flow,
        definition,
        CampaignConfig(
            run_dir=str(run_dir),
            populations=a.populations,
            runtime=a.runtime,
            mcp_servers=a.mcp_servers,
            toolservices=a.populations,
            telemetry=Telemetry.every_span(interval_s=0.5),
            timeout_s=a.timeout,
            population=PopulationConfig(
                **{"workers": a.workers, "stagger_interval_s": 0.0, "max_live": a.max_live, **extra}
            ),
            calls=Calls(**json.loads(a.calls)) if a.calls is not None else None,
        ),
        app=app,
    )
    try:
        await campaign.start_services()
        try:
            await campaign.run()
        finally:
            _store_left(campaign.store, run_dir / KIT_DIR / "store.json")
            await campaign.stop_services()
        return campaign.check()
    finally:
        await campaign.close()


def _store_left(store, path: Path) -> None:
    """Record the runners' keys left in the store once every agent has ended, if the store lists its keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = getattr(store, "keys", None)
    if keys is None:
        record = {"checked": False, "why": f"{type(store).__name__} does not list its keys"}
    else:
        record = {"checked": True, "left": sorted(k for k in keys() if k.startswith(RUNNER_PREFIXES))[:100]}
    path.write_text(json.dumps(record) + "\n")


def run(a: argparse.Namespace) -> int:
    run_dir = Path(a.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / KIT_DIR).mkdir(exist_ok=True)
    t0 = time.time()
    rc, error = 1, None
    try:
        rc = asyncio.run(run_miniapp(a, run_dir))
    except BaseException as exc:  # noqa: BLE001 - recorded, then the exit status says so
        error = "".join(traceback.format_exception(exc))[-4000:]
        traceback.print_exc()
    try:
        from autonmi.assemble import assemble

        assemble(run_dir)  # summary.json, for people
    except Exception:  # a broken run may lack what it reads
        logging.getLogger(__name__).warning("no summary.json for %s", run_dir, exc_info=True)
    (run_dir / KIT_DIR / "run.json").write_text(
        json.dumps({"exit": rc, "error": error, "wall_s": round(time.time() - t0, 3), "args": vars(a)}, indent=1) + "\n"
    )
    return rc


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    a = parse(argv)
    return static(a) if a.step == "static" else run(a)


if __name__ == "__main__":
    sys.exit(main())

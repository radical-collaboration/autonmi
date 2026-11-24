"""The agent contract's behaviour in the framework: a failed simulation in a scripted agent (fails the
agent, or is read as a value when the agent asks for it); the task counts AUTONMI adds to rows, and
the run's checks on them; the agents counted by how they ended."""

from __future__ import annotations

import asyncio
import importlib.util
import time

import pytest


def _missing(*modules: str) -> list[str]:
    out = []
    for m in modules:
        try:
            if importlib.util.find_spec(m) is None:
                out.append(m)
        except ModuleNotFoundError:
            out.append(m)
    return out


NEEDS = _missing("flowgentic.loop", "flowgentic.telemetry", "wfMiniAPI.api", "radical.asyncflow")
pytestmark = pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}")


def halve(x: float) -> float:
    """A simulation that fails for a negative input."""
    time.sleep(0.01)
    if x < 0:
        raise ValueError(f"no half of {x}")
    return x / 2


class Halves:
    """Each agent halves 1, -1 and 2 at once (the second fails), then reports what it read."""

    name = "halves"

    def __init__(self, n: int, task_errors: str | None, suspend: bool) -> None:
        self.n, self.task_errors, self.suspend = n, task_errors, suspend
        self.knobs: dict = {}

    def agents(self):
        from autonmi.agent import AgentSpec

        return [AgentSpec(f"a{i}", {}) for i in range(self.n)]

    def stub(self, replica):
        from autonmi.conformance.toy import ToyStub

        return ToyStub()

    def build(self, pop):
        from flowgentic.tools import task_tool

        from autonmi.scripted import Done, Report, ScriptedAgent, Simulate, SimulateAll, TaskFailed

        results = pop.state.setdefault("results", {})

        def step(s, event):
            if s["phase"] == "start":
                calls = tuple(Simulate({"x": x}, call_id=f"c{j}") for j, x in enumerate((1, -1, 2)))
                return {"phase": "read"}, SimulateAll(calls)
            if s["phase"] == "read":
                seen = [("failed", v.call_id, v.error.split(":")[0]) if isinstance(v, TaskFailed) else v for v in event]
                return {"phase": "done", "seen": seen}, Report(seen)
            return s, Done(s["seen"])

        return ScriptedAgent(
            start=lambda agent_id, spec: {"phase": "start"},
            step=step,
            simulate=task_tool(halve, name="halve", suspend=self.suspend),
            report=lambda agent_id, seen: results.__setitem__(agent_id, seen),
            **({"task_errors": self.task_errors} if self.task_errors else {}),  # None: the default
        )

    def rows(self, pop):
        results = pop.state.get("results", {})
        return [{"agent_id": a, "finished": a in results, "seen": results.get(a)} for a in pop.agent_ids]

    def verify(self, rows, store):
        return []


def _run(tmp_path, definition):
    from autonmi.demo.store import forget_store, open_store
    from autonmi.population import PopulationConfig, run_population

    spec = f"memory:contract-{tmp_path.name}"
    cfg = PopulationConfig(workers=4, stagger_interval_s=0.0)
    try:
        return asyncio.run(
            run_population(definition, 0, list(definition.agents()), tmp_path, cfg, open_store(spec), spec)
        )
    finally:
        forget_store(spec)


@pytest.mark.parametrize("suspend", [False, True])
def test_a_failed_simulation_fails_a_scripted_agent_by_default(tmp_path, suspend):
    result = _run(tmp_path, Halves(4, None, suspend))
    for r in result.rows:
        assert r["status"] == "failed" and not r["finished"], r
        assert r["error"].startswith("SimulationFailed: the simulation's task failed: ValueError: no half of -1")
        # the fan-out's barrier: its other two tasks complete before the agent fails
        assert (r["tasks_ok"], r["tasks_failed"], r["tasks_cancelled"], r["tasks_refused"]) == (2, 1, 0, 0), r


@pytest.mark.parametrize("suspend", [False, True])
def test_an_agent_may_read_a_failed_simulation_as_a_value(tmp_path, suspend):
    result = _run(tmp_path, Halves(4, "value", suspend))
    for r in result.rows:
        assert r["status"] == "done" and r["finished"], r
        assert r["seen"] == [0.5, ("failed", "c1", "ValueError"), 1.0], r  # in its slot of the fan-out
        assert (r["tasks_ok"], r["tasks_failed"], r["tasks_cancelled"], r["tasks_refused"]) == (2, 1, 0, 0), r
        assert r["suspensions"] == (1 if suspend else 0)


def test_task_errors_must_be_raise_or_value():
    from autonmi.scripted import ScriptedAgent, ScriptRunner

    agent = ScriptedAgent(start=lambda a, i: {}, step=lambda s, e: (s, None), simulate=None, task_errors="ignore")
    with pytest.raises(ValueError, match="task_errors is 'ignore'"):
        ScriptRunner(None, agent, None, None)


def _rows(tmp_path, rows: list[dict]):
    import json

    (tmp_path / "agents-p000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    from autonmi.assemble import verify_rows

    return verify_rows(tmp_path)


ROW = {"status": "done", "finished": True, "model_calls": 1, "tasks_ok": 3, "tasks_failed": 0}


def test_the_run_counts_agents_by_how_they_ended(tmp_path):
    report = _rows(
        tmp_path,
        [
            {**ROW, "agent_id": "a0"},
            {**ROW, "agent_id": "a1", "finished": False},
            {**ROW, "agent_id": "a2", "status": "failed", "finished": False},
            {**ROW, "agent_id": "a3", "status": "cancelled", "finished": False},
        ],
    )
    assert report.complete
    assert report.counts["ends"] == {"finished": 1, "done_without_result": 1, "failed": 1, "cancelled": 1}


def test_the_engines_tasks_match_autonmis_records(tmp_path):
    from types import SimpleNamespace

    from autonmi.assemble import simulations_match

    app = _rows(tmp_path, [{**ROW, "agent_id": "a0"}, {**ROW, "agent_id": "a1", "tasks_failed": 1}]).counts
    parts = {"p000": {"completed_by_executable": {"anything": 6}, "tasks": {"failed": 1}}}
    run = SimpleNamespace(parts=parts, components={"application": {"counts": app}})
    ok, detail = simulations_match(run)
    assert ok, detail  # no `simulations` in the rows: the application need not count anything
    parts["p000"]["tasks"]["failed"] = 0
    assert not simulations_match(run)[0]


def test_an_applications_own_count_must_agree_agent_by_agent(tmp_path):
    from types import SimpleNamespace

    from autonmi.assemble import simulations_match

    rows = [{**ROW, "agent_id": "a0", "simulations": 4}, {**ROW, "agent_id": "a1", "simulations": 2}]
    app = _rows(tmp_path, rows).counts  # 6 in all, as the engine's: only agent by agent do they differ
    assert app["simulations_differ"] == ["a0: 4 counted, 3 completed", "a1: 2 counted, 3 completed"]
    run = SimpleNamespace(
        parts={"p000": {"completed_by_executable": {"f": 6}}}, components={"application": {"counts": app}}
    )
    ok, detail = simulations_match(run)
    assert not ok and detail["agents_whose_count_differs"], detail

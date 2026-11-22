"""Scripted agents on a population, with a toy application: the fan-out with a barrier, steps that
call the model, suspension, and the simulations' executor.

Each agent asks the model how many simulations to run (the stub answers 3 or 4, by agent), runs them
(at once with `SimulateAll`, or one by one with `Simulate`), and reports the sum of their values.
"""

from __future__ import annotations

import asyncio
import importlib.util
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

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


def _flowgentic_main() -> list[str]:
    try:
        from flowgentic.host import current_agent  # noqa: F401
    except ImportError:
        return ["flowgentic main (flowgentic.host.current_agent)"]
    return []


NEEDS = _missing("flowgentic.loop", "wfMiniAPI.api", "radical.asyncflow") or _flowgentic_main()
pytestmark = pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}")


def double(x: float) -> dict:
    """The toy simulation: long enough that the agent finds it running and suspends."""
    time.sleep(0.02)
    return {"x": x, "y": 2 * x, "pid": os.getpid()}


def spawn_pool(workers: int) -> ProcessPoolExecutor:
    """An executor factory, as `PopulationConfig.executor` names one."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def _wanted(i: int) -> int:
    return 3 + i % 2


class ToyStub:
    """Answers how many simulations to run: by the agent it reads from Flowgentic's host."""

    model = "toy-stub"

    async def complete(self, messages, tools=None, **kwargs):
        from flowgentic.fleet import Reply, Usage
        from flowgentic.host import current_agent

        agent = current_agent()
        if agent is None:
            raise RuntimeError("the stub was called outside an agent")
        return Reply(content=str(_wanted(int(agent[1:]))), usage=Usage(prompt_tokens=8, completion_tokens=1))


class Toy:
    name = "toy"

    def __init__(self, n: int, asks: bool, suspend: bool) -> None:
        self.n, self.asks, self.suspend = n, asks, suspend
        self.knobs: dict = {}

    def agents(self):
        from autonmi.agent import AgentSpec

        for i in range(self.n):
            yield AgentSpec(f"a{i}", {"i": i})

    def services(self, run_dir, servers=1):
        return [], []

    def stub(self, replica):
        return ToyStub()

    def build(self, pop):
        from flowgentic.tools import task_tool
        from pydantic import BaseModel

        from autonmi.scripted import Done, Model, Report, ScriptedAgent, Simulate, SimulateAll

        class DoubleArgs(BaseModel):
            x: float

        results = pop.state.setdefault("results", {})
        pids = pop.state.setdefault("pids", set())
        tool = task_tool(double, name="double", args_schema=DoubleArgs, suspend=self.suspend)
        question = [{"role": "user", "content": "How many simulations?"}]

        def end(s: dict, values: list):
            pids.update(v["pid"] for v in values)
            result = {"k": s["k"], "total": sum(v["y"] for v in values), "order": [v["x"] for v in values]}
            return {**s, "phase": "done", "result": result}, Report(result)

        async def step_asks(s: dict, event, ask):  # the model inside the step; one fan-out
            if s["phase"] == "start":
                k = int(await ask(question))
                calls = tuple(Simulate({"x": s["i"] + j}, call_id=f"c{j}") for j in range(k))
                return {**s, "phase": "sum", "k": k}, SimulateAll(calls)
            if s["phase"] == "sum":
                return end(s, event)
            return s, Done(s["result"])

        def step_actions(s: dict, event):  # the model as an action; the simulations one at a time
            if s["phase"] == "start":
                return {**s, "phase": "asked"}, Model(question)
            if s["phase"] == "asked":
                s = {**s, "phase": "sim", "k": int(event), "values": []}
                return s, Simulate({"x": s["i"]})
            if s["phase"] == "sim":
                values = [*s["values"], event]
                if len(values) < s["k"]:
                    return {**s, "values": values}, Simulate({"x": s["i"] + len(values)})
                return end(s, values)
            return s, Done(s["result"])

        return ScriptedAgent(
            start=lambda agent_id, spec_input: {"phase": "start", "i": spec_input["i"]},
            step=step_asks if self.asks else step_actions,
            simulate=tool,
            report=lambda agent_id, result: results.__setitem__(agent_id, result),
            model_calls_limit=1,
        )

    def rows(self, pop):
        results = pop.state["results"]
        return [
            {
                "agent_id": a,
                "finished": a in results,
                "simulations": (results.get(a) or {}).get("k", 0),
                "result": results.get(a),
                "pids": sorted(pop.state["pids"]),
            }
            for a in pop.agent_ids
        ]

    def verify(self, rows, store):
        return []


def _run(tmp_path, asks: bool, suspend: bool, executor: str | None = None, max_live: int | None = None):
    from autonmi.population import PopulationConfig, run_population
    from rascal.store import forget_store, open_store

    toy = Toy(12, asks, suspend)
    cfg = PopulationConfig(workers=4, stagger_interval_s=0.0, executor=executor, max_live=max_live)
    spec = f"memory:toy-{asks}-{suspend}-{executor}-{max_live}"
    try:
        return asyncio.run(run_population(toy, 0, list(toy.agents()), tmp_path, cfg, open_store(spec), spec))
    finally:
        forget_store(spec)


def _check(result, suspend: bool, many: bool):
    rows = {r["agent_id"]: r for r in result.rows}
    for i in range(12):
        r, k = rows[f"a{i}"], _wanted(i)
        assert r["status"] == "done" and r["finished"], r
        assert r["result"] == {"k": k, "total": sum(2 * (i + j) for j in range(k)), "order": [i + j for j in range(k)]}
        assert r["model_calls"] == 1
        if suspend:
            assert r["suspensions"] == (1 if many else k)
        else:
            assert r["suspensions"] == 0
    runner = result.stats["runner"]
    assert runner["simulations"] == sum(_wanted(i) for i in range(12)) == result.stats["tasks"]["submitted"]
    assert runner["model_calls"] == 12
    assert runner["suspensions"] == sum(r["suspensions"] for r in result.rows)


@pytest.mark.parametrize("suspend", [True, False])
def test_a_fan_out_from_a_step_that_asks_the_model(tmp_path, suspend):
    _check(_run(tmp_path, asks=True, suspend=suspend), suspend, many=True)


@pytest.mark.parametrize("suspend", [True, False])
def test_simulations_one_at_a_time_from_actions(tmp_path, suspend):
    _check(_run(tmp_path, asks=False, suspend=suspend), suspend, many=False)


def test_at_most_max_live_agents_at_once(tmp_path):
    result = _run(tmp_path, asks=True, suspend=True, max_live=3)
    _check(result, suspend=True, many=True)


@pytest.mark.skipif(bool(_missing("cloudpickle")), reason="RHAPSODY's process pools need cloudpickle")
def test_simulations_on_an_executor_of_spawned_processes(tmp_path):
    result = _run(tmp_path, asks=True, suspend=True, executor=f"{__name__}:spawn_pool")
    _check(result, suspend=True, many=True)
    pids = set(result.rows[0]["pids"])
    assert pids and os.getpid() not in pids  # every simulation ran in a worker process

"""Scripted agents on a population, with a toy application: the fan-out with a barrier, steps that
call the model, suspension, the simulations' executor, the runner's refusals; and a campaign whose
populations fail or run out of time.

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


NEEDS = _missing("flowgentic.loop", "flowgentic.telemetry", "wfMiniAPI.api", "radical.asyncflow")
pytestmark = pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}")


def double(x: float) -> dict:
    """The toy simulation: long enough that the agent finds it running and suspends."""
    time.sleep(0.02)
    if x < 0:
        raise ValueError(f"no double of {x}")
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

    def __init__(
        self,
        n: int,
        asks: bool,
        suspend,
        hang_s: float = 0.0,
        fail_in: int | None = None,
        ids=None,
        first: int = 0,
        silent: int | None = None,
    ) -> None:
        self.n, self.asks, self.suspend, self.first = n, asks, suspend, first
        self.silent = silent  # agents i with i % silent == 0 end done without reporting their result
        self.hang_s = hang_s  # each agent's first step sleeps so long
        self.fail_in = fail_in  # the population whose build fails
        self.ids = ids  # call ids for agent i's simulation j, instead of c<j>
        self.knobs: dict = {}

    def agents(self):
        from autonmi.agent import AgentSpec

        for i in range(self.first, self.first + self.n):
            yield AgentSpec(f"a{i}", {"i": i})

    def services(self, run_dir, servers=1):
        return [], []

    def stub(self, replica):
        return ToyStub()

    def build(self, pop):
        from flowgentic.tools import task_tool
        from pydantic import BaseModel

        from autonmi.scripted import Done, Model, Remember, Report, ScriptedAgent, Simulate, SimulateAll

        class DoubleArgs(BaseModel):
            x: float

        if pop.index == self.fail_in:
            raise RuntimeError(f"population {pop.index} cannot build its agents")
        results = pop.state.setdefault("results", {})
        pids = pop.state.setdefault("pids", set())
        live = pop.state.setdefault("live", {"now": 0, "most": 0})
        tool = task_tool(double, name="double", args_schema=DoubleArgs, suspend=self.suspend)
        question = [{"role": "user", "content": "How many simulations?"}]
        ids = self.ids or (lambda i, j: f"c{j}")

        def start(agent_id, spec_input):
            live["now"] += 1
            live["most"] = max(live["most"], live["now"])
            return {"phase": "start", "i": spec_input["i"]}

        def done(s: dict):
            live["now"] -= 1
            return s, Done(s["result"])

        def end(s: dict, values: list):
            pids.update(v["pid"] for v in values)
            result = {"k": s["k"], "total": sum(v["y"] for v in values), "order": [v["x"] for v in values]}
            if self.silent and s["i"] % self.silent == 0:
                return {**s, "phase": "done", "result": result}, Remember(result)  # no report
            return {**s, "phase": "done", "result": result}, Report(result)

        async def step_asks(s: dict, event, ask):  # the model inside the step; one fan-out
            if s["phase"] == "start":
                await asyncio.sleep(self.hang_s)
                k = int(await ask(question))
                calls = tuple(Simulate({"x": s["i"] + j}, call_id=ids(s["i"], j)) for j in range(k))
                return {**s, "phase": "sum", "k": k}, SimulateAll(calls)
            if s["phase"] == "sum":
                return end(s, event)
            return done(s)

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
            return done(s)

        return ScriptedAgent(
            start=start,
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
                "most_live": pop.state["live"]["most"],
            }
            for a in pop.agent_ids
        ]

    def verify(self, rows, store):
        return []


def _run(tmp_path, asks: bool, suspend, executor: str | None = None, max_live: int | None = None, toy=None):
    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import forget_store, open_store

    toy = toy or Toy(12, asks, suspend)
    cfg = PopulationConfig(workers=4, stagger_interval_s=0.0, executor=executor, max_live=max_live)
    spec = f"memory:toy-{tmp_path.name}-{asks}-{executor}-{max_live}"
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
    assert result.rows[0]["most_live"] == 3  # suspended agents count as live


@pytest.mark.skipif(bool(_missing("cloudpickle")), reason="RHAPSODY's process pools need cloudpickle")
def test_simulations_on_an_executor_of_spawned_processes(tmp_path):
    result = _run(tmp_path, asks=True, suspend=True, executor=f"{__name__}:spawn_pool")
    _check(result, suspend=True, many=True)
    pids = set(result.rows[0]["pids"])
    assert pids and os.getpid() not in pids  # every simulation ran in a worker process


# --- what the runner refuses, and how a simulation fails ------------------------------------------


def test_a_call_id_used_again_fails_the_agent(tmp_path):
    """The tool runtime would hand back the earlier task's value for it: the runner refuses it, before
    any task of the fan-out is submitted."""
    result = _run(tmp_path, asks=True, suspend=False, toy=Toy(4, True, False, ids=lambda i, j: "same"))
    assert all(r["status"] == "failed" and "used call_id 'same' again" in r["error"] for r in result.rows)
    assert result.stats["tasks"]["submitted"] == 0


def test_a_failed_simulation_fails_its_agent_with_its_own_error(tmp_path):
    result = _run(tmp_path, asks=True, suspend=True, toy=Toy(2, True, True, first=-10))  # x < 0 fails
    assert all(r["status"] == "failed" and "SimulationFailed" in r["error"] for r in result.rows), result.rows
    assert all("no double of" in r["error"] for r in result.rows)


def test_a_suspend_policy_is_asked_for_every_call_of_a_fan_out(tmp_path):
    asked = []

    def suspend(agent_id, args):
        asked.append((agent_id, args["x"]))
        return True

    result = _run(tmp_path, asks=True, suspend=suspend)
    _check(result, suspend=True, many=True)
    assert len(asked) == sum(_wanted(i) for i in range(12))


def test_a_step_that_is_an_object_with_an_async_call_gets_ask(tmp_path):
    from autonmi.scripted import Done, ScriptedAgent, ScriptRunner

    class Step:
        async def __call__(self, state, event, ask):
            return state, Done(await ask([]))

    runner = ScriptRunner(None, ScriptedAgent(start=dict, step=Step(), simulate=None), None, None)
    assert runner._asks


def test_a_lookup_with_no_lookup_given_says_so():
    from autonmi.scripted import Lookup, ScriptedAgent, ScriptRunner

    agent = ScriptedAgent(start=lambda a, i: {}, step=lambda s, e: (s, Lookup("x")), simulate=None)
    runner = ScriptRunner(None, agent, None, None)
    with pytest.raises(TypeError, match=r"no ScriptedAgent\.lookup"):
        asyncio.run(runner._run("a0", {}, None, {"calls": 0, "sims": 0, "ids": []}))


# --- a campaign whose populations fail or run out of time ----------------------------------------


def _campaign(tmp_path, toy, timeout_s=None, check=False):
    """Two populations of the toy in this process, on an engine of their own; the campaign leaves
    OpenTelemetry alone (`telemetry=None`), as the test process may already have it."""
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import ConcurrentExecutionBackend

    from autonmi import Campaign, CampaignConfig
    from autonmi.population import PopulationConfig

    async def run():
        from concurrent.futures import ThreadPoolExecutor

        flow = await WorkflowEngine.create(
            backend=await ConcurrentExecutionBackend(ThreadPoolExecutor(2)), work_dir=str(tmp_path)
        )
        cfg = CampaignConfig(
            run_dir=str(tmp_path / "run"),
            populations=2,
            telemetry=None,
            timeout_s=timeout_s,
            cancel_grace_s=10,
            population=PopulationConfig(workers=2, stagger_interval_s=0.0),
        )
        campaign = Campaign(flow, toy, cfg)
        try:
            await campaign.start_services()
            t0 = time.monotonic()
            try:
                await campaign.run()
                if check:
                    campaign.check()
            finally:
                elapsed = time.monotonic() - t0
                await campaign.stop_services()
                await campaign.close()
        finally:
            await flow.shutdown()
        return campaign, elapsed

    return asyncio.run(run())


def test_a_population_that_fails_cancels_the_others(tmp_path):
    import json

    with pytest.raises(RuntimeError, match="population p001 failed: RuntimeError: population 1 cannot build"):
        _campaign(tmp_path, Toy(4, True, False, hang_s=60, fail_in=1))
    failure = json.loads((tmp_path / "run" / "app" / "failure.json").read_text())
    assert failure["cancelled"] == ["p000"] and list(failure["failed"]) == ["p001"]


def test_a_campaign_past_its_time_is_cancelled(tmp_path):
    import json

    with pytest.raises(TimeoutError, match="timeout_s=1"):
        _campaign(tmp_path, Toy(4, True, False, hang_s=60), timeout_s=1)
    failure = json.loads((tmp_path / "run" / "app" / "failure.json").read_text())
    assert failure["timed_out"] == ["p000", "p001"] and not failure["failed"]
    assert (tmp_path / "run" / "campaign-stacks.txt").stat().st_size > 0


@pytest.mark.parametrize("why", ["fails", "times out"])
def test_cancelled_populations_end_before_the_services_stop(tmp_path, monkeypatch, why):
    """AsyncFlow's future for a cancelled block is done at once; the campaign waits for the block's
    own run to unwind, so no population still uses the services when they stop."""
    from autonmi import population
    from autonmi.campaign import Campaign

    events = []
    stop, stop_services = population._Engine.stop, Campaign.stop_services

    async def engine_stopped(self):
        await stop(self)
        events.append("population")

    async def services_stopped(self):
        events.append("services")
        await stop_services(self)

    monkeypatch.setattr(population._Engine, "stop", engine_stopped)
    monkeypatch.setattr(Campaign, "stop_services", services_stopped)
    toy = Toy(4, True, False, hang_s=60, fail_in=1 if why == "fails" else None)
    with pytest.raises(RuntimeError if why == "fails" else TimeoutError):
        _campaign(tmp_path, toy, timeout_s=None if why == "fails" else 1)
    assert events == ["population", "population", "services"]


def test_an_agent_done_without_its_result_fails_the_run(tmp_path):
    """An agent that ended `done` but never delivered its result (`finished` false) fails the
    framework's check; failed agents do not, and its detail names both."""
    toy = Toy(8, True, False, first=-2, silent=4)  # a-2 and a-1 fail their simulations; a0, a4 report nothing
    campaign, _ = _campaign(tmp_path / "silent", toy, check=True)
    check = {c.name: c for c in campaign.checks}["every_done_agent_has_its_result"]
    assert not check.ok
    assert check.detail["done_without_result"] == ["a0", "a4"] and check.detail["count"] == 2
    assert check.detail["failed"] == ["a-1", "a-2"] and check.detail["cancelled"] == []

    campaign, _ = _campaign(tmp_path / "failed", Toy(4, True, False, first=-2), check=True)
    check = {c.name: c for c in campaign.checks}["every_done_agent_has_its_result"]
    assert check.ok and check.detail["failed"] == ["a-1", "a-2"]


# --- the framework alone ---------------------------------------------------------------------------


def test_the_framework_imports_neither_the_demo_nor_langgraph():
    """Every framework module loads without the demo (`autonmi.demo`, or its old name `rascal`) and
    without LangGraph or LangChain."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import autonmi, autonmi.agent, autonmi.assemble, autonmi.campaign, autonmi.models, autonmi.population\n"
        "import autonmi.runtime, autonmi.scripted, autonmi.store, autonmi.telemetry, autonmi.toolservice, autonmi.vllm\n"
        "from autonmi import Campaign, CampaignConfig\n"
        "bad = ('rascal', 'langgraph', 'langchain', 'langchain_core', 'langchain_openai')\n"
        "demo = sorted(m for m in sys.modules if m == 'autonmi.demo' or m.startswith('autonmi.demo.'))\n"
        "print(sorted({m.split('.')[0] for m in sys.modules} & set(bad)) + demo)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "[]"

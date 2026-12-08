"""Scripted agents on a population, with a toy application: the fan-out with a barrier, steps that
call the model, suspension, the simulations' executor, the runner's refusals; and a campaign whose
populations fail or run out of time.

Each agent asks the model how many simulations to run (the stub answers 3 or 4, by agent), runs them
(at once with `SimulateAll`, or one by one with `Simulate`), and reports the sum of their values.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pytest


def double(x: float) -> dict:
    """The toy simulation: long enough that the agent finds it running and suspends."""
    time.sleep(0.02)
    if x < 0:
        raise ValueError(f"no double of {x}")
    return {"x": x, "y": 2 * x, "pid": os.getpid()}


def spawn_pool(workers: int) -> ProcessPoolExecutor:
    """An executor factory, as `PopulationConfig.executor` names one."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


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
        from autonmi.conformance.toy import ToyStub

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


def _run(population, asks: bool, suspend, toy=None, **settings):
    return population(toy or Toy(12, asks, suspend), workers=4, **settings)


def _check(result, suspend: bool, many: bool):
    from autonmi.conformance.toy import wanted

    rows = {r["agent_id"]: r for r in result.rows}
    for i in range(12):
        r, k = rows[f"a{i}"], wanted(i)
        assert r["status"] == "done" and r["finished"], r
        assert r["result"] == {"k": k, "total": sum(2 * (i + j) for j in range(k)), "order": [i + j for j in range(k)]}
        assert r["model_calls"] == 1
        if suspend:
            assert r["suspensions"] == (1 if many else k)
        else:
            assert r["suspensions"] == 0
    runner = result.stats["runner"]
    assert runner["simulations"] == sum(wanted(i) for i in range(12)) == result.stats["tasks"]["submitted"]
    assert runner["model_calls"] == 12
    assert runner["suspensions"] == sum(r["suspensions"] for r in result.rows)


@pytest.mark.parametrize("suspend", [True, False])
def test_a_fan_out_from_a_step_that_asks_the_model(population, suspend):
    _check(_run(population, asks=True, suspend=suspend), suspend, many=True)


@pytest.mark.parametrize("suspend", [True, False])
def test_simulations_one_at_a_time_from_actions(population, suspend):
    _check(_run(population, asks=False, suspend=suspend), suspend, many=False)


def test_at_most_max_live_agents_at_once(population):
    result = _run(population, asks=True, suspend=True, max_live=3)
    _check(result, suspend=True, many=True)
    assert result.rows[0]["most_live"] == 3  # suspended agents count as live


def test_simulations_on_an_executor_of_spawned_processes(population):
    result = _run(population, asks=True, suspend=True, executor=f"{__name__}:spawn_pool")
    _check(result, suspend=True, many=True)
    pids = set(result.rows[0]["pids"])
    assert pids and os.getpid() not in pids  # every simulation ran in a worker process


def test_a_suspending_agent_awaits_a_slow_store_off_the_event_loop(tmp_path):
    """Each suspension's put, and each resume's get and delete, wait as for a slow node's manager
    (`loop_watch`): the population's event loop, and with it every other agent, runs on meanwhile."""
    from loop_watch import Ticks, WaitingStore, run_watched

    ticks = Ticks()
    store = WaitingStore(ticks, waits=("get", "put", "delete"))
    result = run_watched(Toy(4, True, True), store, ticks, tmp_path, workers=4)
    assert all(r["status"] == "done" and r["suspensions"] == 1 for r in result.rows), result.rows
    assert sorted(name for name, _ in store.seen) == ["delete"] * 4 + ["get"] * 4 + ["put"] * 4
    assert all(seen >= 3 for _, seen in store.seen), store.seen  # the loop ticked while each call waited


# --- what the runner refuses, and how a simulation fails ------------------------------------------


def test_a_call_id_used_again_fails_the_agent(population):
    """The tool runtime would hand back the earlier task's value for it: the runner refuses it, before
    any task of the fan-out is submitted."""
    result = _run(population, asks=True, suspend=False, toy=Toy(4, True, False, ids=lambda i, j: "same"))
    assert all(r["status"] == "failed" and "used call_id 'same' again" in r["error"] for r in result.rows)
    assert result.stats["tasks"]["submitted"] == 0


def test_a_failed_simulation_fails_its_agent_with_its_own_error(population):
    result = _run(population, asks=True, suspend=True, toy=Toy(2, True, True, first=-10))  # x < 0 fails
    assert all(r["status"] == "failed" and "SimulationFailed" in r["error"] for r in result.rows), result.rows
    assert all("no double of" in r["error"] for r in result.rows)


def test_a_suspend_policy_is_asked_for_every_call_of_a_fan_out(population):
    asked = []

    def suspend(agent_id, args):
        asked.append((agent_id, args["x"]))
        return True

    from autonmi.conformance.toy import wanted

    result = _run(population, asks=True, suspend=suspend)
    _check(result, suspend=True, many=True)
    assert len(asked) == sum(wanted(i) for i in range(12))


def test_a_step_that_is_an_object_with_an_async_call_gets_ask():
    from autonmi.scripted import Done, ScriptedAgent, _ScriptRunner

    class Step:
        async def __call__(self, state, event, ask):
            return state, Done(await ask([]))

    runner = _ScriptRunner(None, ScriptedAgent(start=dict, step=Step(), simulate=None), None, None)
    assert runner._asks


def test_a_lookup_with_no_lookup_given_says_so():
    from autonmi.scripted import Lookup, ScriptedAgent, _ScriptRunner

    agent = ScriptedAgent(start=lambda a, i: {}, step=lambda s, e: (s, Lookup("x")), simulate=None)
    runner = _ScriptRunner(None, agent, None, None)
    with pytest.raises(TypeError, match=r"no ScriptedAgent\.lookup"):
        asyncio.run(runner._run("a0", {}, None, {"calls": 0, "sims": 0, "ids": []}))


# --- each action's event, and what fails an agent -------------------------------------------------


class Steps:
    """A definition of one agent, a0, that runs `step` with the `ScriptedAgent` settings given; its
    simulation is `double`, whose value goes through `output`."""

    name = "steps"

    def __init__(self, step, output=None, **agent) -> None:
        self.step, self.output, self.agent = step, output, agent
        self.knobs: dict = {}

    def agents(self):
        from autonmi.agent import AgentSpec

        yield AgentSpec("a0", {"i": 0})

    def services(self, run_dir, servers=1):
        return [], []

    def stub(self, replica):
        from autonmi.conformance.toy import ToyStub

        return ToyStub()

    def build(self, pop):
        from flowgentic.tools import task_tool
        from pydantic import BaseModel

        from autonmi.scripted import ScriptedAgent

        class DoubleArgs(BaseModel):
            x: float

        tool = task_tool(double, name="double", args_schema=DoubleArgs, output=self.output)
        return ScriptedAgent(start=lambda agent_id, spec: {}, step=self.step, simulate=tool, **self.agent)

    def rows(self, pop):
        return [{"agent_id": a, "finished": True} for a in pop.agent_ids]

    def verify(self, rows, store):
        return []


def _script(*actions):
    """A step that returns `actions` one by one, and the events it was given."""
    events, rest = [], iter(actions)

    def step(state, event):
        events.append(event)
        return state, next(rest)

    return step, events


def test_lookup_remember_and_report_give_their_events(population):
    """The first event is None. `Lookup`'s event is what the agent's `lookup` returns; `Remember` and
    `Report` give their value to their callbacks, and their event is None. `Done`'s output goes to
    `on_done`."""
    from autonmi.scripted import Done, Lookup, Remember, Report

    calls, ended = [], []

    async def lookup(agent_id, what):
        calls.append(("lookup", agent_id, what))
        return f"found {what}"

    step, events = _script(Lookup("x"), Remember({"m": 1}), Report({"r": 2}), Done("out"))
    result = population(
        Steps(
            step,
            lookup=lookup,
            remember=lambda agent_id, value: calls.append(("remember", agent_id, value)),
            report=lambda agent_id, result: calls.append(("report", agent_id, result)),
            on_done=lambda result, output: ended.append((result.status, output)),
        )
    )
    assert events == [None, "found x", None, None]
    assert calls == [("lookup", "a0", "x"), ("remember", "a0", {"m": 1}), ("report", "a0", {"r": 2})]
    assert ended == [("done", "out")]
    assert result.rows[0]["status"] == "done" and result.stats["runner"]["lookups"] == 1


def test_remember_and_report_with_no_callback_do_nothing(population):
    from autonmi.scripted import Done, Remember, Report

    step, events = _script(Remember(1), Report(2), Done())
    result = population(Steps(step))
    assert events == [None, None, None] and result.rows[0]["status"] == "done"


def test_model_and_ask_count_together_toward_the_limit(population):
    """A step's `ask` and the `Model` action are both model calls: the third, past a limit of two,
    fails the agent before it reaches the fleet. `on_call` hears each call that was made."""
    from autonmi.scripted import Model

    question = [{"role": "user", "content": "How many simulations?"}]
    replies = []

    async def step(state, event, ask):
        if not state:
            return {"asked": 1}, Model(question)
        await ask(question)
        return state, Model(question)

    result = population(Steps(step, model_calls_limit=2, on_call=lambda record, reply: replies.append(reply.content)))
    row = result.rows[0]
    assert row["status"] == "failed" and "reached its limit of 2 model calls" in row["error"], row
    assert row["model_calls"] == 2 and replies == ["3", "3"]


@pytest.mark.parametrize(
    ("step", "error"),
    [
        (lambda state, event: (state, "jump"), "TypeError: unknown action 'jump'"),
        (lambda state, event: asyncio.sleep(0), "TypeError: the agent's step returned an awaitable"),
    ],
    ids=["unknown action", "plain step returning an awaitable"],
)
def test_a_step_that_returns_no_action_fails_its_agent(population, step, error):
    result = population(Steps(step))
    assert result.rows[0]["status"] == "failed" and result.rows[0]["error"].startswith(error)


def test_a_simulation_without_a_call_id_is_named_by_its_count(population):
    """Simulations without a `call_id` are `sim<n>`, n counting the agent's earlier ones, across
    actions; each value goes through the tool's `output`."""
    from autonmi.scripted import Done, Simulate, SimulateAll

    ids = []
    step, events = _script(Simulate({"x": 1}), SimulateAll((Simulate({"x": 2}), Simulate({"x": 3}))), Done())
    result = population(
        Steps(step, output=lambda value: value["y"], on_task=lambda record: ids.append(record.info.call_id))
    )
    assert result.rows[0]["status"] == "done"
    assert events == [None, 2.0, [4.0, 6.0]]
    assert sorted(ids) == ["sim0", "sim1", "sim2"]


# --- a campaign whose populations fail or run out of time ----------------------------------------


def test_a_population_that_fails_cancels_the_others(tmp_path, local_campaign):
    import json

    with pytest.raises(RuntimeError, match="population p001 failed: RuntimeError: population 1 cannot build"):
        local_campaign(Toy(4, True, False, hang_s=60, fail_in=1), tmp_path, populations=2)
    failure = json.loads((tmp_path / "run" / "app" / "failure.json").read_text())
    assert failure["cancelled"] == ["p000"] and list(failure["failed"]) == ["p001"]


def test_a_campaign_past_its_time_is_cancelled(tmp_path, local_campaign):
    import json

    with pytest.raises(TimeoutError, match="timeout_s=1"):
        local_campaign(Toy(4, True, False, hang_s=60), tmp_path, populations=2, timeout_s=1)
    failure = json.loads((tmp_path / "run" / "app" / "failure.json").read_text())
    assert failure["timed_out"] == ["p000", "p001"] and not failure["failed"]
    assert (tmp_path / "run" / "campaign-stacks.txt").stat().st_size > 0


@pytest.mark.parametrize("why", ["fails", "times out"])
def test_cancelled_populations_end_before_the_services_stop(tmp_path, monkeypatch, local_campaign, why):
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
        local_campaign(toy, tmp_path, populations=2, timeout_s=None if why == "fails" else 1)
    assert events == ["population", "population", "services"]


def test_an_agent_done_without_its_result_fails_the_run(tmp_path, local_campaign):
    """An agent that ended `done` but never delivered its result (`finished` false) fails the
    framework's check; failed agents do not, and its detail names both."""
    toy = Toy(8, True, False, first=-2, silent=4)  # a-2 and a-1 fail their simulations; a0, a4 report nothing
    campaign = local_campaign(toy, tmp_path / "silent", check=True, populations=2)
    check = {c.name: c for c in campaign.checks}["every_done_agent_has_its_result"]
    assert not check.ok
    assert check.detail["done_without_result"] == ["a0", "a4"] and check.detail["count"] == 2
    assert check.detail["failed"] == ["a-1", "a-2"] and check.detail["cancelled"] == []

    campaign = local_campaign(Toy(4, True, False, first=-2), tmp_path / "failed", check=True, populations=2)
    check = {c.name: c for c in campaign.checks}["every_done_agent_has_its_result"]
    assert check.ok and check.detail["failed"] == ["a-1", "a-2"]


def test_a_share_of_the_agents_may_miss(tmp_path, local_campaign):
    """`agents_may_miss`: the checks that count their agents pass up to that share, and say so."""
    toy = Toy(8, True, False, silent=4)  # a0 and a4 report nothing: 2 of 8
    campaign = local_campaign(toy, tmp_path / "allowed", check=True, populations=2, agents_may_miss=0.25)
    checks = {c.name: c for c in campaign.checks}
    assert all(c.ok for c in campaign.checks), campaign.checks
    detail = checks["every_done_agent_has_its_result"].detail
    assert (detail["missed"], detail["allowed"]) == (2, 2)
    assert detail["found"]["done_without_result"] == ["a0", "a4"]

    campaign = local_campaign(toy, tmp_path / "too-many", check=True, populations=2, agents_may_miss=0.2)
    check = {c.name: c for c in campaign.checks}["every_done_agent_has_its_result"]
    assert not check.ok and check.missed == 2 and check.detail["count"] == 2
    # app/checks.json records the count and the allowance of the checks that count their agents
    written = {c["name"]: c for c in json.loads((tmp_path / "too-many" / "run" / "app" / "checks.json").read_text())}
    assert {k: written["every_done_agent_has_its_result"][k] for k in ("ok", "missed", "allowed")} == {
        "ok": False,
        "missed": 2,
        "allowed": 1,
    }
    assert "missed" not in written["every_agent_has_a_row"]

    with pytest.raises(ValueError, match="agents_may_miss"):
        local_campaign(toy, tmp_path / "refused", populations=2, agents_may_miss=1.5)


def test_a_failed_check_with_no_agent_missed_stays_failed():
    """A failed check passes within the allowance only when it found agents at fault: one with
    `missed` 0 or None failed for another reason, and stays failed at any share."""
    from autonmi.agent import Check
    from autonmi.campaign import _within

    for missed in (0, None):
        for allowed in (0, 1, 100):
            assert not _within(Check("x", False, {}, missed), allowed).ok, (missed, allowed)
    assert _within(Check("x", False, {}, 2), 2).ok and not _within(Check("x", False, {}, 3), 2).ok
    assert _within(Check("x", True, {}, 0), 0).ok


# --- the framework alone ---------------------------------------------------------------------------


def test_every_module_imports_without_langgraph():
    """Every module loads without LangGraph or LangChain, even where they are installed."""
    import subprocess
    import sys

    code = (
        "import importlib, pkgutil, sys\n"
        "import autonmi\n"
        "for m in pkgutil.walk_packages(autonmi.__path__, 'autonmi.'):\n"
        "    if not m.name.endswith('.__main__'):\n"
        "        importlib.import_module(m.name)\n"
        "bad = ('langgraph', 'langchain', 'langchain_core', 'langchain_openai')\n"
        "print(sorted({m.split('.')[0] for m in sys.modules} & set(bad)))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "[]"

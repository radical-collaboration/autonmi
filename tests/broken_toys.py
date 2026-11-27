"""Definitions that break the agent contract, one clause each: the conformance kit must catch them.

Each is the kit's toy (`autonmi.conformance.toy`) with one thing wrong, and a factory the kit names.
"""

from __future__ import annotations

import dataclasses
import threading

from autonmi.agent import AgentSpec
from autonmi.conformance.toy import Toy, ToyStub


class MissingRow(Toy):
    """C13: rows(pop) leaves out an agent of each population."""

    def rows(self, pop):
        return super().rows(pop)[:-1]


class ReservedField(Toy):
    """C16: the rows set a field AUTONMI adds."""

    def rows(self, pop):
        return [{**r, "model_calls": 0} for r in super().rows(pop)]


class WrongSimulations(Toy):
    """C15: `simulations` is not the agent's tasks that completed."""

    def rows(self, pop):
        return [{**r, "simulations": r["simulations"] + 1} for r in super().rows(pop)]


class ChangingIds(Toy):
    """C4: agents() gives another order every time it is called."""

    calls = 0

    def agents(self):
        ChangingIds.calls += 1
        order = range(self.knobs["agents"])
        for i in order if ChangingIds.calls % 2 else reversed(order):
            yield AgentSpec(f"a{i}", {"i": i})


class UnpicklableDefinition(Toy):
    """C3: the definition holds a lock, so it cannot go into a population's process under Dragon."""

    def __init__(self, agents: int) -> None:
        super().__init__(agents)
        self.lock = threading.Lock()


class UnpicklableState(Toy):
    """C8: the state holds a function, so it cannot be saved when the agent suspends. Its own tool
    never suspends, so it runs; the kit's run in which every task suspends finds it."""

    def build(self, pop):
        agent = super().build(pop)
        agent.simulate = dataclasses.replace(agent.simulate, suspend=False)
        agent.start = lambda agent_id, spec: {"phase": "start", "i": spec["i"], "later": lambda: None}
        return agent


class LocalTaskFunction(Toy):
    """C3: the task's function is made inside build, so a worker in another process cannot import it."""

    def build(self, pop):
        agent = super().build(pop)
        inner = agent.simulate.fn

        def double_here(x: float) -> dict:
            return inner(x)

        agent.simulate = dataclasses.replace(agent.simulate, fn=double_here)
        return agent


class CountingStub(ToyStub):
    """Its first call gets 3, the others 4: its answers depend on which agents share it."""

    def __init__(self) -> None:
        self.served = 0

    async def complete(self, messages, tools=None, **kwargs):
        from flowgentic.fleet import Reply, Usage

        self.served += 1
        return Reply(content="3" if self.served == 1 else "4", usage=Usage(prompt_tokens=8, completion_tokens=1))


class PopulationStub(Toy):
    """C6: the stub answers by how many calls it has served, so an agent's result depends on its
    population."""

    def stub(self, replica):
        return CountingStub()

    def verify(self, rows, store):
        return []


def missing_row(agents, run_dir):
    return MissingRow(agents)


def reserved_field(agents, run_dir):
    return ReservedField(agents)


def wrong_simulations(agents, run_dir):
    return WrongSimulations(agents)


def changing_ids(agents, run_dir):
    return ChangingIds(agents)


def unpicklable_definition(agents, run_dir):
    return UnpicklableDefinition(agents)


def unpicklable_state(agents, run_dir):
    return UnpicklableState(agents)


def local_task_function(agents, run_dir):
    return LocalTaskFunction(agents)


def population_stub(agents, run_dir):
    return PopulationStub(agents)


def double_once(x: float, path: str) -> dict:
    """The toy's simulation, which refuses to run twice for one call: it claims a file of its own."""
    from autonmi.conformance.toy import double

    with open(path, "x") as f:  # a second run for the same call raises FileExistsError
        f.write("claimed")
    return double(x)


class NotRerunnable(Toy):
    """C7: a task that cannot run again for the same call."""

    def build(self, pop):
        agent = super().build(pop)
        marks = pop.run_dir / "marks"
        marks.mkdir(parents=True, exist_ok=True)

        def prepare(agent_id, call_id, args):
            return {**args, "path": str(marks / f"{agent_id}-{call_id}")}

        agent.simulate = dataclasses.replace(agent.simulate, fn=double_once, prepare=prepare)
        return agent


def not_rerunnable(agents, run_dir):
    return NotRerunnable(agents)


class DoneWithoutResult(Toy):
    """C18: agent a0 ends done without reporting its result."""

    def build(self, pop):
        agent = super().build(pop)
        report = agent.report
        agent.report = lambda agent_id, result: None if agent_id == "a0" else report(agent_id, result)
        return agent


def done_without_result(agents, run_dir):
    return DoneWithoutResult(agents)


class NoServices:
    """C1: the definition has no `services`, which a campaign calls at `start_services()`."""

    def __init__(self, agents: int) -> None:
        self.toy = Toy(agents)
        self.name, self.knobs = self.toy.name, self.toy.knobs

    def agents(self):
        return self.toy.agents()

    def stub(self, replica):
        return self.toy.stub(replica)

    def build(self, pop):
        return self.toy.build(pop)

    def rows(self, pop):
        return self.toy.rows(pop)

    def verify(self, rows, store):
        return self.toy.verify(rows, store)


def no_services(agents, run_dir):
    return NoServices(agents)


class NoSimulations(Toy):
    """Conforms: a scripted agent that asks the model and runs no simulation (`simulate=None`)."""

    def build(self, pop):
        from autonmi.scripted import Done, Model, Report, ScriptedAgent

        results = pop.state.setdefault("results", {})

        def step(s, event):
            if s["phase"] == "start":
                return {**s, "phase": "answer"}, Model([{"role": "user", "content": "How many?"}])
            if s["phase"] == "answer":
                return {**s, "phase": "done", "k": int(event)}, Report({"k": int(event)})
            return s, Done({"k": s["k"]})

        return ScriptedAgent(
            start=lambda agent_id, spec: {"phase": "start", "i": spec["i"]},
            step=step,
            simulate=None,
            report=lambda agent_id, result: results.__setitem__(agent_id, result),
        )

    def rows(self, pop):
        results = pop.state.get("results", {})
        return [{"agent_id": a, "finished": a in results, "result": results.get(a)} for a in pop.agent_ids]

    def verify(self, rows, store):
        from autonmi.agent import Check
        from autonmi.conformance.toy import wanted

        wrong = [r["agent_id"] for r in rows if (r["result"] or {}).get("k") != wanted(int(r["agent_id"][1:]))]
        return [Check("every_answer_is_right", not wrong, {"wrong": wrong[:10]})]


def no_simulations(agents, run_dir):
    return NoSimulations(agents)

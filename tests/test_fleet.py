"""The fleet client (Flowgentic's, with rascal's records): stable routing, the admission cap,
timings and deviation counts."""

import asyncio
import subprocess
import sys

from flowgentic import _agents
from flowgentic.fleet import AgentAffinity, ReplicaLoad, stable_hash
from langchain_core.messages import AIMessage, HumanMessage

from rascal.fleet import Fleet
from rascal.telemetry import HOST, MODEL, AgentStates


def route(thread_id: str, replicas: int) -> int:
    return AgentAffinity().choose(thread_id, [ReplicaLoad(0, 0, 0)] * replicas)


def test_routing_is_stable_across_processes():
    here = [route(f"mat-{i:06d}", 4) for i in range(50)]
    code = (
        "from flowgentic.fleet import AgentAffinity, ReplicaLoad;"
        "print([AgentAffinity().choose(f'mat-{i:06d}', [ReplicaLoad(0, 0, 0)] * 4) for i in range(50)])"
    )
    there = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert str(here) == there.strip()
    assert stable_hash("x") == stable_hash("x")


def test_routing_spreads_agents_over_replicas():
    counts = [0] * 4
    for i in range(4000):
        counts[route(f"mat-{i:06d}", 4)] += 1
    assert min(counts) > 850


class Slow:
    """A chat model that records how many calls it serves at once."""

    def __init__(self, reply=None):
        self.now = 0
        self.most = 0
        self.reply = reply or AIMessage("DONE")

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.now += 1
        self.most = max(self.most, self.now)
        await asyncio.sleep(0.01)
        self.now -= 1
        return self.reply


def test_admission_cap_and_timings():
    models = [Slow(), Slow()]
    agents = [f"mat-{i:06d}" for i in range(40)]
    states = AgentStates(agents)
    fleet = Fleet(models, cap=3, states=states)

    async def one(agent):
        _agents.set_current_agent(agent, states)  # as Flowgentic's agent host does
        states.enter(agent, HOST)
        await fleet.ainvoke(agent, [HumanMessage("hi")])

    async def go():
        await asyncio.gather(*(asyncio.create_task(one(a)) for a in agents))

    asyncio.run(go())
    assert all(m.most <= 3 for m in models)
    m = fleet.metrics()
    assert m["calls"] == 40 and sum(m["calls_per_replica"]) == 40
    assert m["admission_wait_s"]["max"] > 0
    assert m["replies_final"] == 40 and m["deviations"] == {}
    assert states.counts()[HOST] == 40  # all back in the host
    assert states.agent_seconds()[MODEL] > 0  # time in model requests was counted


def test_deviations_are_counted():
    bad = AIMessage('<tool_call>{"name": "simulate"}</tool_call>')
    fleet = Fleet([Slow(bad)], cap=1)
    asyncio.run(fleet.ainvoke("mat-000001", [HumanMessage("hi")]))
    assert fleet.metrics()["deviations"] == {"unparsed_tool_call_text": 1}

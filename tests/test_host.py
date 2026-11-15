"""The agent host's runner: what it keeps while an agent runs on."""

import gc
import weakref

import pytest
from flowgentic.host import Agent, Finished

from rascal.host.agent_host import AgentRecord, _Runner


class Snapshot:
    next = ("tools",)


class Graph:
    """The two calls the runner makes: the state read back, then the resumed run, which checks
    whether the state read back is still alive while the agent runs on."""

    def __init__(self) -> None:
        self.read: weakref.ref | None = None
        self.alive_while_running: bool | None = None

    async def aget_state(self, config):
        snapshot = Snapshot()
        self.read = weakref.ref(snapshot)
        return snapshot

    async def ainvoke(self, value, config, durability=None):
        self.alive_while_running = self.read() is not None
        return {"messages": []}


class Host:
    def __init__(self) -> None:
        self.records = {"a": AgentRecord("a", report={"done": True})}


@pytest.mark.anyio
async def test_resume_drops_the_state_it_read_back_before_the_agent_runs_on():
    """The check reads the agent's whole state back from the store. Kept while the agent runs on,
    through its model calls' admission waits, it doubled each waiting agent's state in memory."""
    graph, host = Graph(), Host()
    runner = _Runner(host, graph)
    gc.disable()
    try:
        step = await runner.resume(Agent("a", None), {"i": {"flowgentic_done": "a/c"}})
    finally:
        gc.enable()
    assert isinstance(step, Finished)
    assert host.records["a"].resumes_from_store == 1
    assert graph.alive_while_running is False

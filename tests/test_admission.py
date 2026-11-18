"""Admission that keeps the contexts of the agents being served in the prefix cache: a resident
agent's call goes ahead of a newcomer's, and newcomers become resident only while the residents'
contexts fit the budget."""

import asyncio

import pytest
from flowgentic.fleet import Gate
from langchain_core.messages import AIMessage, HumanMessage

from rascal.fleet import Fleet
from rascal.fleet.admission import CacheAdmission, CacheGate


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


async def ask(gate: CacheGate, agent: str, n: int, log: list) -> None:
    """One request of `agent`, `n` tokens: admitted, logged, held until released by the test."""
    await gate.acquire(n, agent)
    log.append(agent)


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def release(gate: CacheGate, agent: str, n: int) -> None:
    """Release the request with the arguments it was admitted with, as Flowgentic's fleet does."""
    gate.release(n, agent)


def test_a_resident_agent_goes_ahead_of_a_newcomer():
    """A asked first and is resident; B asked next. A's next call, after a quick tool, is admitted
    before B's first, although B has waited longer."""

    async def go():
        gate = CacheGate(tokens=None, requests=1, resident_tokens=1_000, keep_s=30.0, clock=Clock())
        log: list[str] = []
        await ask(gate, "A", 600, log)  # admitted at once, now resident
        b = asyncio.create_task(ask(gate, "B", 600, log))
        await settle()
        release(gate, "A", 600)  # A goes to a quick tool
        await settle()
        assert log == ["A"], "B must not take A's place while A's context fills the budget"
        a2 = asyncio.create_task(ask(gate, "A", 700, log))  # A is back
        await settle()
        assert log == ["A", "A"]
        release(gate, "A", 700)
        gate.agent_done("A")  # A's agent ended
        await settle()
        assert log == ["A", "A", "B"]
        release(gate, "B", 600)
        await asyncio.gather(a2, b)
        s = gate.stats()
        assert s["admitted_resident"] == 1 and s["admitted_new"] == 2
        assert s["residents"] == 1 and s["dropped_done"] == 1

    asyncio.run(go())


def test_residents_go_first_and_newcomers_in_order():
    """With room in the budget newcomers become resident at once; when both wait, a resident's call
    is admitted first, and newcomers keep their order."""

    async def go():
        gate = CacheGate(tokens=None, requests=1, resident_tokens=10_000, keep_s=30.0, clock=Clock())
        log: list[str] = []
        await ask(gate, "A", 100, log)
        c = asyncio.create_task(ask(gate, "C", 100, log))  # waits: the request cap is full
        await settle()
        release(gate, "A", 100)
        await settle()
        assert log == ["A", "C"]  # room in the budget: C becomes resident
        b = asyncio.create_task(ask(gate, "B", 100, log))  # a newcomer
        d = asyncio.create_task(ask(gate, "D", 100, log))  # another
        await settle()
        a2 = asyncio.create_task(ask(gate, "A", 100, log))  # a resident, after both
        await settle()
        release(gate, "C", 100)
        await settle()
        assert log == ["A", "C", "A"]
        release(gate, "A", 100)
        await settle()
        release(gate, "B", 100)
        await settle()
        assert log == ["A", "C", "A", "B", "D"]
        release(gate, "D", 100)
        await asyncio.gather(a2, b, c, d)

    asyncio.run(go())


def test_a_resident_away_longer_than_keep_s_gives_up_its_place():
    async def go():
        gate = CacheGate(tokens=None, requests=4, resident_tokens=1_000, keep_s=0.1)
        log: list[str] = []
        await ask(gate, "A", 800, log)
        release(gate, "A", 800)  # A goes to a long simulation
        b = asyncio.create_task(ask(gate, "B", 800, log))
        await asyncio.sleep(0.05)
        assert log == ["A"]  # A may come back: B waits
        await asyncio.sleep(0.1)  # past keep_s the gate's timer drops A and admits B
        assert log == ["A", "B"]
        assert gate.stats()["dropped_away"] == 1
        release(gate, "B", 800)
        await b

    asyncio.run(go())


def test_the_request_and_token_caps_still_hold():
    async def go():
        gate = CacheGate(tokens=1_000, requests=2, resident_tokens=100_000, keep_s=30.0, clock=Clock())
        log: list[str] = []
        await ask(gate, "A", 600, log)
        b = asyncio.create_task(ask(gate, "B", 600, log))  # over the token cap
        await settle()
        assert log == ["A"] and gate.load().waiting == 1
        release(gate, "A", 600)
        await settle()
        assert log == ["A", "B"]
        release(gate, "B", 600)
        await b
        assert gate.load().tokens == 0 and gate.load().requests == 0

    asyncio.run(go())


def test_the_shared_prefix_counts_once():
    """With the shared prefix known, each request counts only its own tokens against the caps and
    the budget; a request admitted before it was known releases what it took."""

    async def go():
        gate = CacheGate(tokens=1_400, requests=8, resident_tokens=100_000, keep_s=30.0, clock=Clock())
        log: list[str] = []
        await ask(gate, "A", 900, log)  # counted whole: the prefix is not known yet
        gate.shared_tokens = 500
        await ask(gate, "B", 900, log)  # 400 of its own: 900 + 400 fits the cap
        assert gate.load().tokens == 1_300
        c = asyncio.create_task(ask(gate, "C", 900, log))  # 1,300 + 400 does not
        await settle()
        assert log == ["A", "B"]
        release(gate, "A", 900)  # releases the 900 it took
        await settle()
        assert log == ["A", "B", "C"] and gate.load().tokens == 800
        release(gate, "B", 900)
        release(gate, "C", 900)
        await c
        assert gate.load().tokens == 0
        assert gate.stats()["resident_tokens"] == 900 + 400 + 400

    asyncio.run(go())


def test_the_fleet_routes_calls_through_the_cache_gate():
    """End to end: the fleet tells the gate whose call it is, records whether the call was a
    resident's, and forgets an agent that ended."""

    class Model:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            await asyncio.sleep(0.005)
            return AIMessage("DONE", usage_metadata={"input_tokens": 50, "output_tokens": 5, "total_tokens": 55})

    async def go():
        admission = CacheAdmission(tokens=None, requests=1, resident_tokens=10_000, keep_s=30.0)
        fleet = Fleet([Model()], cap=1, admission=admission)
        for _ in range(3):
            await fleet.ainvoke("mat-000001", [HumanMessage("hi")])
        fleet.agent_done("mat-000001")
        m = fleet.metrics()
        gate = m["gates"][0]
        assert gate["policy"] == "cache" and gate["admitted_new"] == 1 and gate["admitted_resident"] == 2
        assert gate["dropped_done"] == 1
        assert list(fleet.rec["resident"]) == [0, 1, 1]

    asyncio.run(go())


def test_the_gate_is_a_flowgentic_gate_and_sees_whose_call_it_admits():
    """Flowgentic's fleet passes each call's agent to the gate: no context variable is needed, so
    calls made through Flowgentic's own chat model are admitted as their agent's too."""

    async def go():
        gate = CacheGate(tokens=None, requests=4, resident_tokens=10_000, keep_s=30.0, clock=Clock())
        assert isinstance(gate, Gate)
        await gate.acquire(100, "A")
        assert not gate.admitted_as_resident("A")  # its first call: a newcomer
        gate.release(100, "A")
        await gate.acquire(120, "A")
        assert gate.admitted_as_resident("A")
        gate.release(120, "A")
        gate.agent_done("A")
        assert not gate.admitted_as_resident("A") and gate.stats()["residents"] == 0
        assert gate.load().tokens == 0 and gate.load().requests == 0

    asyncio.run(go())


def test_a_call_cancelled_after_admission_releases_what_it_took():
    async def go():
        gate = CacheGate(tokens=None, requests=1, resident_tokens=10_000, keep_s=30.0, clock=Clock())
        log: list[str] = []
        await ask(gate, "A", 300, log)
        b = asyncio.create_task(ask(gate, "B", 200, log))
        await settle()
        gate.shared_tokens = 100  # learned while B waited: B still releases what it took
        release(gate, "A", 300)  # admits B; B is cancelled before it runs
        b.cancel()
        with pytest.raises(asyncio.CancelledError):
            await b
        assert gate.load().tokens == 0 and gate.load().requests == 0

    asyncio.run(go())


def test_the_cache_admission_is_off_by_default():
    fleet = Fleet([object()], cap=4)
    assert fleet.metrics()["gates"][0].get("policy") is None


@pytest.mark.parametrize("bad", [{"resident_tokens": 0}, {"keep_s": -1.0}, {"requests": 0}])
def test_bad_settings_are_refused(bad):
    kw = {"tokens": None, "requests": 1, "resident_tokens": 1_000, "keep_s": 30.0} | bad
    with pytest.raises(ValueError):
        CacheGate(**kw)


def test_residents_that_outgrow_the_budget_demote_the_newest():
    """At a campaign's start every first call is small, so many agents become resident; as their
    contexts grow, the newest residents not in flight are demoted until the rest fit."""

    async def go():
        gate = CacheGate(tokens=None, requests=8, resident_tokens=1_000, keep_s=30.0, clock=Clock())
        log: list[str] = []
        for a in "ABC":
            await ask(gate, a, 300, log)  # 900: all three fit
            release(gate, a, 300)
        await ask(gate, "A", 500, log)  # 1,100: C, the newest, is demoted
        s = gate.stats()
        assert s["demoted"] == 1 and s["residents"] == 2 and s["resident_tokens"] == 800
        c = asyncio.create_task(ask(gate, "C", 300, log))  # C is a newcomer again: no room
        await settle()
        assert log == ["A", "B", "C", "A"]
        await ask(gate, "B", 400, log)  # B is still resident: 900 fits
        assert log == ["A", "B", "C", "A", "B"]
        release(gate, "B", 400)
        gate.agent_done("B")
        await settle()
        assert log == ["A", "B", "C", "A", "B", "C"]  # 500 + 300 fits
        release(gate, "A", 500)
        release(gate, "C", 300)
        await c

    asyncio.run(go())


def test_a_demoted_residents_waiting_call_goes_first_among_newcomers():
    async def go():
        gate = CacheGate(tokens=None, requests=1, resident_tokens=1_000, keep_s=30.0, clock=Clock())
        log: list[str] = []
        for a in "AB":
            await ask(gate, a, 300, log)
            release(gate, a, 300)
        await ask(gate, "C", 300, log)  # in flight
        b = asyncio.create_task(ask(gate, "B", 300, log))  # waits among the residents
        d = asyncio.create_task(ask(gate, "D", 100, log))  # a newcomer, held: 1,000 is full
        await settle()
        a = asyncio.create_task(ask(gate, "A", 500, log))  # 1,100: B, newest not in flight, is demoted
        await settle()
        assert gate.stats()["demoted"] == 1
        release(gate, "C", 300)  # A goes first: a resident
        await settle()
        assert log == ["A", "B", "C", "A"]
        release(gate, "A", 500)
        gate.agent_done("C")
        await settle()
        assert log == ["A", "B", "C", "A", "B"]  # B ahead of D, which asked first
        release(gate, "B", 300)
        await settle()
        assert log == ["A", "B", "C", "A", "B", "D"]
        release(gate, "D", 100)
        await asyncio.gather(a, b, d)

    asyncio.run(go())

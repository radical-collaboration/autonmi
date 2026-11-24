"""Flowgentic's checkpointer on the demo's store: an interrupted graph resumes from the store, and old
checkpoints are dropped."""

import asyncio

from flowgentic.langgraph import KeyValueSaver as StoreSaver
from langgraph.graph import END, START, MessagesState, StateGraph

from autonmi.demo.store import MemoryStore


def graph(saver):
    async def a(state: MessagesState):
        return {"messages": [("ai", "a")]}

    async def b(state: MessagesState):
        return {"messages": [("ai", "b")]}

    g = StateGraph(MessagesState)
    g.add_node("a", a)
    g.add_node("b", b)
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    return g.compile(checkpointer=saver, interrupt_before=["b"])


def test_interrupt_checkpoint_and_resume_from_store():
    store = MemoryStore()
    saver = StoreSaver(store)
    config = {"configurable": {"thread_id": "mat-000001"}}

    async def go():
        out = await graph(saver).ainvoke({"messages": [("human", "hi")]}, config, durability="exit")
        assert [m.content for m in out["messages"]] == ["hi", "a"]
        # a fresh graph and saver over the same store: nothing in memory carries over
        fresh = graph(StoreSaver(store))
        snap = await fresh.aget_state(config)
        assert snap.next == ("b",)
        out = await fresh.ainvoke(None, config, durability="exit")
        return out

    out = asyncio.run(go())
    assert [m.content for m in out["messages"]] == ["hi", "a", "b"]
    assert saver.checkpoints_put == 1
    # keep_last=1: one checkpoint per thread is left, under its head key, and no older one
    assert sum(1 for k in store.keys() if k.endswith("/head")) == 1
    assert not any("/c/" in k for k in store.keys())


def test_store_times_calls_and_misses():
    store = MemoryStore()
    store.put("k", {"x": 1})
    assert store.get("k") == {"x": 1}
    assert store.get("missing", None) is None
    store.put_tensor("t", [1.0, 2.0])
    assert list(store.get_tensor("t")) == [1.0, 2.0]
    store.delete_if_present("k")
    assert not store.contains("k")
    m = store.metrics()
    assert {"put", "get", "get_miss", "put_tensor", "get_tensor", "contains", "delete"} <= set(m["calls_us"])

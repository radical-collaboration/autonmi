"""The agent graph: a ReAct loop with the simulation in a node of its own, so the graph can stop before it.

    model -> simulate | simulate_now (the reply asks for a simulation) or tools (anything else) -> model

The tool nodes run every call in the reply. Before each simulation the agent suspends with
probability `bench.suspend_fraction` (`physics.suspends`, a seeded draw per agent and simulation):
then the reply goes to `simulate`, which the graph is compiled to interrupt before, so LangGraph
saves a checkpoint there (with `exit` durability, the only one before the run's end) and the host
resumes the agent from the store when the simulation ends. Otherwise it goes to `simulate_now`, and
the agent waits for its simulation in memory.
"""

from __future__ import annotations

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from rascal.config import Benchmark
from rascal.workflow import physics


def simulations_done(messages: list) -> int:
    return sum(1 for m in messages if isinstance(m, ToolMessage) and m.name == "simulate")


def build_graph(fleet, tools: list, checkpointer, bench: Benchmark):
    fleet.bind_tools(tools)
    tool_node = ToolNode(tools, handle_tool_errors=True)

    async def call_model(state: MessagesState, config: RunnableConfig) -> dict:
        thread_id = config["configurable"]["thread_id"]
        return {"messages": [await fleet.ainvoke(thread_id, state["messages"])]}

    async def call_tools(state: MessagesState, config: RunnableConfig) -> dict:
        return await tool_node.ainvoke(state, config)

    def route(state: MessagesState, config: RunnableConfig) -> str:
        messages = state["messages"]
        calls = messages[-1].tool_calls
        if not calls:
            return END
        if not any(c["name"] == "simulate" for c in calls):
            return "tools"
        n = simulations_done(messages) + 1
        return "simulate" if physics.suspends(config["configurable"]["thread_id"], n, bench) else "simulate_now"

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("simulate", call_tools)
    graph.add_node("simulate_now", call_tools)
    graph.add_node("tools", call_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, ["simulate", "simulate_now", "tools", END])
    for node in ("simulate", "simulate_now", "tools"):
        graph.add_edge(node, "model")
    return graph.compile(checkpointer=checkpointer, interrupt_before=["simulate"])

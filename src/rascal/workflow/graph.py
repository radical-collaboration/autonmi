"""The agent graph: a ReAct loop with the simulation in a node of its own, so the graph can stop before it.

    model -> simulate (when the reply asks for a simulation) or tools (anything else) -> model

Both tool nodes run every call in the reply. With `suspend`, the graph is compiled with an
interrupt before `simulate`: LangGraph saves a checkpoint there (with `exit` durability, the only
one before the run's end), and the host resumes the agent from the store when the simulation ends.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode


def build_graph(fleet, tools: list, checkpointer, suspend: bool = True):
    fleet.bind_tools(tools)
    tool_node = ToolNode(tools, handle_tool_errors=True)

    async def call_model(state: MessagesState, config: RunnableConfig) -> dict:
        thread_id = config["configurable"]["thread_id"]
        return {"messages": [await fleet.ainvoke(thread_id, state["messages"])]}

    async def call_tools(state: MessagesState, config: RunnableConfig) -> dict:
        return await tool_node.ainvoke(state, config)

    def route(state: MessagesState) -> str:
        calls = state["messages"][-1].tool_calls
        if not calls:
            return END
        return "simulate" if any(c["name"] == "simulate" for c in calls) else "tools"

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("simulate", call_tools)
    graph.add_node("tools", call_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, ["simulate", "tools", END])
    graph.add_edge("simulate", "model")
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer, interrupt_before=["simulate"] if suspend else None)

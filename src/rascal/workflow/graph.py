"""The agent graph: a ReAct loop, each tool call its own task.

    model -> tools, one task per call (Flowgentic's route_tool_calls) -> model

Each tool call runs as its own task, so when an agent resumes from a suspension, LangGraph runs only
the call that suspended again: the others' results were saved with the checkpoint. The `simulate`
tool suspends the agent itself (a Flowgentic task tool): with `exit` durability LangGraph saves a
checkpoint there, the only one before the run's end, and Flowgentic's agent host resumes the agent
from the store when the simulation ends.
"""

from __future__ import annotations

from flowgentic.langgraph import route_tool_calls
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from rascal.config import Benchmark


def simulations_done(messages: list) -> int:
    return sum(1 for m in messages if isinstance(m, ToolMessage) and m.name == "simulate")


def build_graph(fleet, tools: list, checkpointer, bench: Benchmark):
    fleet.bind_tools(tools)

    async def call_model(state: MessagesState, config: RunnableConfig) -> dict:
        thread_id = config["configurable"]["thread_id"]
        return {"messages": [await fleet.ainvoke(thread_id, state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route_tool_calls, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)

"""The agent graph: a ReAct loop, each tool call its own task.

    model -> tools, one task per call (Flowgentic's route_tool_calls) -> model

Each tool call runs as its own task, so when an agent resumes from a suspension, LangGraph runs only
the call that suspended again: the others' results were saved with the checkpoint. The `simulate`
tool suspends the agent itself (a Flowgentic task tool): with `exit` durability LangGraph saves a
checkpoint there, the only one before the run's end, and Flowgentic's agent host resumes the agent
from the store when the simulation ends.

The reasoning knob. A decision call (`decision_call`) follows a reference lookup or an analysis, or
is the first call of an agent with no lookups: it chooses the next simulation or stops. With
`bench.think_budget` set, the model node gives a decision call the agent's thinking budget
(`physics.think_budget`) and every other call none. For each simulation the reply asks for, it
hands the budget the gain counts (`physics.gain_budget`: the budget, or the thinking tokens used if
fewer) to `on_budget(thread_id, tool_call_id, budget)`; the agent host keeps it with the
simulation's result, where `analyze` reads it. Without the knob the graph is the one before it.
"""

from __future__ import annotations

from collections.abc import Callable

from flowgentic.langgraph import route_tool_calls
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from rascal.config import Benchmark
from rascal.workflow import physics

DECIDES_AFTER = ("lookup_reference", "analyze")


def simulations_done(messages: list) -> int:
    return sum(1 for m in messages if isinstance(m, ToolMessage) and m.name == "simulate")


def decision_call(messages: list, bench: Benchmark) -> bool:
    """Whether the next model call decides: it follows a reference lookup or an analysis, or, with no
    lookups, it is the agent's first call (which chooses the first simulation)."""
    last = messages[-1] if messages else None
    if isinstance(last, ToolMessage):
        return last.name in DECIDES_AFTER
    if bench.lookup_calls == 0 and isinstance(last, HumanMessage):
        return not any(isinstance(m, AIMessage) for m in messages)
    return False


def build_graph(
    fleet,
    tools: list,
    checkpointer,
    bench: Benchmark,
    on_budget: Callable[[str, str, int], None] | None = None,
):
    fleet.bind_tools(tools)

    async def call_model(state: MessagesState, config: RunnableConfig) -> dict:
        thread_id = config["configurable"]["thread_id"]
        messages = state["messages"]
        if not bench.think_budget:
            return {"messages": [await fleet.ainvoke(thread_id, messages)]}
        b = physics.think_budget(physics.index_of(thread_id), bench) if decision_call(messages, bench) else 0
        reply = await fleet.ainvoke(thread_id, messages, think_budget=b)
        if b and on_budget is not None:
            used = ((getattr(reply, "usage_metadata", None) or {}).get("output_token_details") or {}).get("reasoning")
            gain = physics.gain_budget(b, int(used or 0), bench)
            for call in reply.tool_calls:
                if call["name"] == "simulate" and gain:
                    on_budget(thread_id, call["id"], gain)
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route_tool_calls, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)

"""The agent graph: a ReAct loop with the simulation in a node of its own, so the graph can stop before it.

    model -> simulate | simulate_now (the reply asks for a simulation) or tools (anything else) -> model

The tool nodes run every call in the reply. Before each simulation the agent suspends with
probability `bench.suspend_fraction` (`physics.suspends`, a seeded draw per agent and simulation):
then the reply goes to `simulate`, which the graph is compiled to interrupt before, so LangGraph
saves a checkpoint there (with `exit` durability, the only one before the run's end) and the host
resumes the agent from the store when the simulation ends. Otherwise it goes to `simulate_now`, and
the agent waits for its simulation in memory.

The reasoning knob. A decision call (`decision_call`) follows a reference lookup or an analysis, or
is the first call of an agent with no lookups: it chooses the next simulation or stops. With
`bench.think_budget` set, the model node gives a decision call the agent's thinking budget
(`physics.think_budget`) and every other call none, and records the budget of the call it made and
the thinking tokens it used in the agent's state (`think_budget`, `think_used`), where the
`simulate` tool reads them: so they survive a suspension, in the checkpoint. Without the knob the
state is the one before it.

Notes (`bench.plan_calls` N). Each decision point starts with N calls to the `note` tool, so the
decision call is the one after the N-th note that follows a reference lookup or an analysis (or,
with no lookups, the N-th note of the agent's first calls). With several lookups only the last one
leads to a decision point. Every decision call that answers without a tool call is counted
(`fleet.decided`), with the knob or without.
"""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from rascal.config import Benchmark
from rascal.workflow import physics

DECIDES_AFTER = ("lookup_reference", "analyze")
NOTE = "note"


class AgentState(MessagesState, total=False):
    think_budget: int  # the thinking budget of the agent's last model call (set only with the knob)
    think_used: int  # the thinking tokens that call used


def simulations_done(messages: list) -> int:
    return sum(1 for m in messages if isinstance(m, ToolMessage) and m.name == "simulate")


def trailing_notes(messages: list) -> tuple[int, ToolMessage | None]:
    """The `note` results since the conversation's last other tool result, and that result (None when
    there is none since the task or a nudge)."""
    k = 0
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            if m.name != NOTE:
                return k, m
            k += 1
        elif isinstance(m, HumanMessage):
            break
    return k, None


def note_runs(messages: list, bench: Benchmark) -> tuple[list[int], int]:
    """The notes at each decision point of a conversation, in order, and the notes found elsewhere.

    A decision point follows a reference lookup or an analysis that answered, or, with no lookups, is
    the conversation's start. A tool result that is an error (a failed lookup, a wrong key) opens
    none, and neither does a lookup right after a lookup with no note between them, or a second
    analysis of the same result. Notes the model asked for in one reply count one by one."""
    runs: list[int] = []
    keys: list[str] = []  # what opened each decision point: the tool, and an analysis's result key
    open_: int | None = None
    if bench.lookup_calls == 0:
        runs, keys, open_ = [0], ["start"], 0
    misplaced = 0
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        if m.name == NOTE:
            if open_ is None:
                misplaced += 1
            else:
                runs[open_] += 1
            continue
        try:
            data = json.loads(m.content) if isinstance(m.content, str) else {}
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        if m.name in DECIDES_AFTER:
            if "error" in data:
                continue
            key = m.name if m.name != "analyze" else f"analyze/{data.get('result_key')}"
            if keys and ((key == keys[-1] and m.name == "analyze") or (key == keys[-1] and runs[-1] == 0)):
                open_ = len(runs) - 1  # the same decision point
                continue
            runs.append(0)
            keys.append(key)
            open_ = len(runs) - 1
        elif "error" not in data:
            open_ = None
    return runs, misplaced


def decision_call(messages: list, bench: Benchmark) -> bool:
    """Whether the next model call decides: it follows a reference lookup or an analysis, or, with no
    lookups, it is the agent's first call (which chooses the first simulation). With notes
    (`bench.plan_calls` N), it follows the N-th note of such a decision point."""
    last = messages[-1] if messages else None
    if bench.plan_calls:
        if not (isinstance(last, ToolMessage) and last.name == NOTE):
            return False
        k, before = trailing_notes(messages)
        if k != bench.plan_calls:
            return False
        if before is None:
            return bench.lookup_calls == 0 and not any(isinstance(m, ToolMessage) and m.name != NOTE for m in messages)
        return before.name in DECIDES_AFTER
    if isinstance(last, ToolMessage):
        return last.name in DECIDES_AFTER
    if bench.lookup_calls == 0 and isinstance(last, HumanMessage):
        return not any(isinstance(m, AIMessage) for m in messages)
    return False


def build_graph(fleet, tools: list, checkpointer, bench: Benchmark):
    fleet.bind_tools(tools)
    tool_node = ToolNode(tools, handle_tool_errors=True)

    async def call_model(state: AgentState, config: RunnableConfig) -> dict:
        thread_id = config["configurable"]["thread_id"]
        messages = state["messages"]
        decides = decision_call(messages, bench)
        if not bench.think_budget:
            reply = await fleet.ainvoke(thread_id, messages)
            if decides:
                fleet.decided(reply)
            return {"messages": [reply]}
        b = physics.think_budget(physics.index_of(thread_id), bench) if decides else 0
        reply = await fleet.ainvoke(thread_id, messages, think_budget=b)
        if decides:
            fleet.decided(reply)
        used = ((getattr(reply, "usage_metadata", None) or {}).get("output_token_details") or {}).get("reasoning")
        return {"messages": [reply], "think_budget": b, "think_used": int(used or 0)}

    async def call_tools(state: AgentState, config: RunnableConfig) -> dict:
        return await tool_node.ainvoke(state, config)

    def route(state: AgentState, config: RunnableConfig) -> str:
        messages = state["messages"]
        calls = messages[-1].tool_calls
        if not calls:
            return END
        if not any(c["name"] == "simulate" for c in calls):
            return "tools"
        n = simulations_done(messages) + 1
        return "simulate" if physics.suspends(config["configurable"]["thread_id"], n, bench) else "simulate_now"

    graph = StateGraph(AgentState if bench.think_budget else MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("simulate", call_tools)
    graph.add_node("simulate_now", call_tools)
    graph.add_node("tools", call_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, ["simulate", "simulate_now", "tools", END])
    for node in ("simulate", "simulate_now", "tools"):
        graph.add_edge(node, "model")
    return graph.compile(checkpointer=checkpointer, interrupt_before=["simulate"])

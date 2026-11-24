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

Notes (`bench.plan_calls` N). Each decision point starts with N calls to the `note` tool, so the
decision call is the one after the N-th note that follows a reference lookup or an analysis (or,
with no lookups, the N-th note of the agent's first calls). With several lookups only the last one
leads to a decision point. A call after more than N notes decides too: a model that writes another
note where it should act gets the budget again on the call that acts, so the simulation it chooses
carries its gain. Every decision call is counted (`fleet.decided`), with the knob or without, and so
is a reply at a decision point before its N-th note that calls no tool: the agent ends there.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from flowgentic.langgraph import route_tool_calls
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from autonmi.demo.config import Benchmark
from autonmi.demo.workflow import physics

DECIDES_AFTER = ("lookup_reference", "analyze")
NOTE = "note"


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


def notes_at_decision_point(messages: list, bench: Benchmark) -> int | None:
    """The notes written so far at the decision point the next model call is at, or None when it is at
    none. A decision point follows a reference lookup or an analysis or, with no lookups, is the
    conversation's start."""
    last = messages[-1] if messages else None
    start = bench.lookup_calls == 0 and not any(isinstance(m, ToolMessage) and m.name != NOTE for m in messages)
    if isinstance(last, HumanMessage):
        return 0 if start and not any(isinstance(m, AIMessage) for m in messages) else None
    if not isinstance(last, ToolMessage):
        return None
    k, before = trailing_notes(messages)
    if before is None:
        return k if start else None
    return k if before.name in DECIDES_AFTER else None


def decision_call(messages: list, bench: Benchmark) -> bool:
    """Whether the next model call decides: it follows a reference lookup or an analysis, or, with no
    lookups, it is the agent's first call (which chooses the first simulation). With notes
    (`bench.plan_calls` N), it follows at least N notes of such a decision point."""
    last = messages[-1] if messages else None
    if bench.plan_calls:
        k = notes_at_decision_point(messages, bench)
        return k is not None and k >= bench.plan_calls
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
        decides = decision_call(messages, bench)
        # with notes, a call at a decision point before its N-th note: counted if it ends the agent
        early = bool(bench.plan_calls) and not decides and notes_at_decision_point(messages, bench) is not None
        if not bench.think_budget:
            reply = await fleet.ainvoke(thread_id, messages)
            if decides or (early and not reply.tool_calls):
                fleet.decided(reply)
            return {"messages": [reply]}
        b = physics.think_budget(physics.index_of(thread_id), bench) if decides else 0
        reply = await fleet.ainvoke(thread_id, messages, think_budget=b)
        if decides or (early and not reply.tool_calls):
            fleet.decided(reply)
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

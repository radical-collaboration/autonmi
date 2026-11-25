# Agent definitions

An application gives AUTONMI an agent definition: an object that says what its agents are, how they
decide, what they record, and how the run checks them. The protocol is `autonmi.agent.AgentDefinition`;
the module's docstring holds the full contract, clause by clause ([API](../api/autonmi/agent.md)).

## Members

| Member | Called | Returns |
|---|---|---|
| `name`, `knobs` | when the campaign is made | the application's name; its settings, recorded with the run |
| `agents()` | at `run()`, and again at `check()` | every agent as an `AgentSpec(id, input)`, in order |
| `services(run_dir, servers)` | at `start_services()`, with `run_dir` the run's `services/` | the MCP servers it started: `(processes, urls)`; `([], [])` for none |
| `build(pop)` | once in each population's process, before any agent starts | the population's agent: a `ToolAgent` or a `ScriptedAgent` |
| `stub(replica)` | for each stub replica, in the population's process | a stub model, as a Flowgentic transport |
| `rows(pop)` | once every agent of the population has ended | one row per agent |
| `verify(rows, store)` | at `check()` | the application's checks, a list of `Check(name, ok, detail)` |

`pop` is a `PopulationContext`: the population's index, its agent ids, the store and its spec, the
run directory, the knobs, and `state`, a dictionary for the application's own per-population state.

## Two kinds of agents

Who picks each step decides the kind. Roles, such as a screener or a planner, are the application's:
prompts, tools and a place in its workflow, on either kind.

**A tool-calling agent** (`autonmi.agent.ToolAgent`): the model picks each step. Flowgentic's
`LoopRunner` runs it on OpenAI-format messages. It has a system prompt, tools (Flowgentic `task_tool`
and `mcp_tool` declarations, and inline functions) and a limit of model calls (25 by default). A task
tool runs as a task on the population's engine, an MCP tool through the tool service, an inline
function in the agent's process. A failed task's error goes back to the model, which may call again.
`nudge`, if given, may send an agent that ended without a tool call one more message, once.

**A scripted agent** (`autonmi.scripted.ScriptedAgent`): the application's code picks each step, and
the model is one of its services. It is a step function over a state that pickles:

```python
state = agent.start(agent_id, input)
state, action = agent.step(state, event)  # event: the result of the previous action
state, action = await agent.step(state, event, ask)  # or a coroutine, which may call the model
```

| Action | What it does | The next event |
|---|---|---|
| `Model(messages)` | a model call through the fleet | the reply's text |
| `Simulate(args, call_id)` | a task of the `simulate` tool on the population's engine; the agent suspends while it runs if the tool says so | the task's value |
| `SimulateAll(calls)` | several tasks at once, a fan-out with a barrier | their values, in order |
| `Lookup(what)` | the agent's `lookup` callback, inline | its result |
| `Remember(value)`, `Report(result)` | the `remember` and `report` callbacks | None |
| `Done(output)` | the agent ends | |

A step that is a coroutine gets `ask(messages, **kwargs)`, the fleet bound to its agent, and can call
the model in the middle of its own code. Only simulations need to be actions: they are where an agent
suspends. A simulation that fails or is cancelled fails its agent (`task_errors="raise"`, the
default); with `task_errors="value"` the step gets a `TaskFailed` in the value's place and decides.

## Rows

`rows(pop)` gives one row per agent of the population, whatever its end. The application sets:

- `agent_id`, and `finished`: whether the agent delivered its result (true only when its status is
  done);
- optionally `simulations`, its own count of the agent's tasks that completed: the run checks it
  against AUTONMI's, agent by agent;
- anything else it keeps, as long as the row serialises to JSON.

AUTONMI adds `status` (done, failed, cancelled or interrupted), `error`, `t_start`, `t_end`,
`suspensions`, `model_calls`, `model_wait_s`, `model_service_s`, and the agent's tasks by how they
ended: `tasks_ok`, `tasks_failed`, `tasks_cancelled`, `tasks_refused`. The application sets none of
these.

## What each side guarantees

AUTONMI:

- runs each agent once, to an end; one agent's failure never stops another;
- starts agents in `agents()` order, at most `max_live` live at once;
- saves an agent that suspends to the store, and resumes it in the same process once every task it
  named has ended; no task is submitted again, since tasks are keyed by agent, step and call;
- runs every task on the population's engine, and sends every model call through the population's
  fleet.

The application:

- keeps the definition, its factory and its task functions at a module's top level, where they
  pickle: under Dragon a population's process receives the definition pickled;
- gives the same agents, with unique string ids, in the same order, on every call of `agents()`;
- makes `build` only set up, with per-population state in `pop.state`;
- makes every task safe to run again for the same call: AUTONMI may run it again, as after a worker
  dies;
- makes the stub answer from the agent and its messages only;
- keeps callbacks quick, never blocks the event loop, and never catches `asyncio.CancelledError`;
- makes `verify` return checks, not raise.

A scripted agent also promises that its state changes only through what `step` returns, and that a
`call_id` is used once per agent. An application should keep everything an agent needs to go on in
its state and the store, not in the population's memory: not required yet, it will be once a
population's agents can resume in another process.

[The conformance kit](../guides/write-an-application.md) checks a definition against this contract.

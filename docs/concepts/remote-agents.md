# Remote-side agents

A design, with its seams in the code. Nothing in it runs yet: a campaign that asks for remote-side
agents stops with `NotImplementedError` before it starts anything. Local-side agents stay the default,
and a run that does not ask for remote-side agents runs as before.

## Local-side and remote-side

**Local-side agents** are what AUTONMI runs today. A population runs its agents in its own process,
on Flowgentic: the agent host (`AgentHost`) starts them and caps how many are live, and the loop
(`LoopRunner`, for a `ToolAgent`) runs each one. Every model call goes through the population's fleet
(Flowgentic's `Fleet`) to a vLLM server over HTTP, or to the application's stub, with the agent's
whole conversation. The fleet admits, routes and counts each call. The tools run on AUTONMI's side: task tools as tasks on the
population's engine, MCP tools through the tool service.

**Remote-side agents:** each agent is a long-lived session of Dragon's Agent Batch Generator, reached
through RHAPSODY. The session holds the agent's conversation, and its turns run on Dragon's side. The
generator's dependency graph keeps each agent's turns in order.

AUTONMI never calls Dragon: it reaches Dragon only through RHAPSODY's API. The path is AUTONMI,
Flowgentic, RHAPSODY, Dragon.

```text
             local-side                                remote-side
             ----------                                -----------
AUTONMI      population                                population
               |                                         |
Flowgentic   AgentHost > LoopRunner > Fleet              AgentHost > LoopRunner > Fleet
               |            |           |                  |            |           |
               |            |      HTTPTransport           |            |      session transport
               |            |           |                  |            |           |
RHAPSODY       |            |           |                  |            |      agent sessions
               |            |           |                  |            |           |
Dragon         |            |           |                  |            |      Agent Batch Generator,
               |            |           |                  |            |      inference pipelines
               |            |      vLLM server             |            |
               |            |                              |            |
             tools: task tools on the population's engine (RHAPSODY tasks),
                    MCP tools through the tool service, on both sides
```

## Where Flowgentic sits

Between AUTONMI and RHAPSODY, as it does for local-side agents. Only the fleet's transport changes.

- **The agent host** still starts the agents, staggers the first wave, caps the live ones
  (`max_live`), counts them by state, and reports each one's end to `on_done`. A remote-side agent is
  live from its session's opening to its closing, so `max_live` also bounds the sessions open at once.
- **The loop** still runs each agent: it sends a turn, runs the turn's tool calls, and sends their
  results in the next turn, until the model answers or `max_model_calls` runs out.
- **The fleet** still admits, routes and counts each turn, as it does each call to a model server.
  Its replicas become session transports instead of `HTTPTransport`s: one per inference pipeline,
  so that its caps hold per pipeline. This is how the fleet keeps admission control.

Each turn sends only the messages the session lacks, never the whole conversation, and the
conversation stays in one place on Dragon's side.

**If the generator runs the whole agent,** its model calls and its tool calls both, then Flowgentic
has nothing to do per call. The fleet sees no model call to admit, and the loop no tool call to run.
Only the host's cap on live agents is left. Three things would follow:

- simulations could no longer be task tools: AUTONMI would need an MCP server that submits them as
  RHAPSODY tasks, which does not exist;
- the application's MCP servers listen on 127.0.0.1 on the mini-app's node, so they would have to
  listen where Dragon's side reaches them;
- admission would be Dragon's alone.

This design assumes the first case: a turn ends at the model's reply. Which case the generator
offers is the first open question below.

## Choosing, per population

`PopulationConfig.remote` (`CampaignConfig.population.remote`) chooses:

- `None`, the default: local-side agents, as before.
- `autonmi.remote.RemoteAgents(model=...)`: remote-side agents. Its other fields are `max_tokens`
  and `timeout_s` per turn, and `service`, the service's handle, which the campaign fills in.

A population's model calls go either to model servers or to sessions, not both: `remote` with
`model` raises `ValueError`.

## The interface at RHAPSODY's boundary

`autonmi.remote.AgentSessions` is what RHAPSODY's agent sessions would offer. Its messages, tool
schemas and replies are OpenAI Chat Completions JSON, as a vLLM server's, so that Flowgentic's
existing parser reads the replies (`flowgentic.fleet.parse_completion`).

| Call | What goes in | What comes back |
|---|---|---|
| `open(agent_id, model=, system_prompt=, tools=)` | the agent's id, the model, the system prompt, the tools' JSON schemas | the session's id |
| `turn(session, number, messages, **sampling)` | the messages the conversation lacks: the first input, or the last turn's tool results; the turn's number; the sampling (`max_tokens`, `temperature`, `extra_body`) | the reply: its content, its tool calls, its finish reason, and the usage (prompt, completion and cached tokens) |
| `close(session)` | | the session's counts: turns, tokens, and the times the service measured |

- **Limits:** a turn's tokens are `max_tokens`; the agent's turns are the loop's `max_model_calls`,
  counted by Flowgentic; a turn's time is `timeout_s`.
- **Order:** a session runs its turns one at a time, in the order they arrive.
- **Repeats:** a turn sent again with a number the session has run returns that turn's reply and
  adds nothing. The fleet sends a call again after a failure, and the call must not be added twice.
- **Tools:** a session never calls a tool. It returns the model's tool calls, and the next turn brings
  their results.
- **The agent's end** is Flowgentic's to decide (done, failed, cancelled or interrupted), as for
  local-side agents. The session only closes.

## Tools

They reach remote-side agents as they reach local-side ones. A turn returns the model's tool calls,
and the loop runs them through the population's `ToolRuntime`. MCP tools go through the tool service
to the application's MCP servers. Inline tools run in the population's process. The session sees
only the tools' schemas.

## Simulations

They stay RHAPSODY tasks. A task tool still runs as a task on the population's engine, on RHAPSODY's
backend. An agent that suspends on a task still has its state saved to the store, and the host still
resumes it when the task ends. Its session stays open meanwhile, and the turn after the task sends
only the task's result.

## Results, rows and checks

The rows come from three places, all in the population's process, so they do not change:

- the host's `on_done` gives each agent's `status`, `error`, times and `suspensions`;
- the fleet's listener gives `model_calls`, `model_wait_s` and `model_service_s`, one call per turn;
- the tool runtime's records give the task counts (`tasks_ok`, ...).

`definition.rows(pop)` and `definition.verify(rows, store)` run as before.

The run's checks (`autonmi.assemble`):

- `simulation_tasks_match_the_application`, `every_agent_has_a_row` and
  `every_done_agent_has_its_result` are unchanged.
- `fleet_calls_match_the_rows` holds, since each turn is a fleet call with its `chat` span.
- `tokens_match_the_servers` compares with vLLM's own counters, which a run without vLLM servers does
  not sample. The campaign does not register it then, as for the stub. The service's own counts
  could become a component of the run, with a verifier of its own.

## What stays and what changes

| | Stays | Changes |
|---|---|---|
| Checkpointing and suspension | The loop saves a suspended agent's messages and model-call count to the store; the host resumes it in the same process | The session stays open while its agent waits. If the service lost it meanwhile, the transport opens a new one with the saved conversation |
| Telemetry | Flowgentic's export: a `chat` span per turn, with the usage the turn reports; each population engine's RHAPSODY checkpoint; the rows | The service's own records: per turn, its time queued and its time running. Where they land is an open question |
| Recovery | A failed agent, a lost simulation and a failed population behave as for local-side agents | No model job to wait for: the fleet's `Recovery` asks the service, not the model job's `endpoints` file. A turn sent again is not added twice (its number) |
| Admission | The fleet's `TokenAdmission` or `RequestAdmission`, per replica, with each population's share | A replica is an inference pipeline, not a vLLM server. The caps that suit a pipeline are to be measured |
| GPU placement | The simulations' GPUs: `simulation_gpus`, pinned per node | The model's GPUs are the inference pipelines', placed by RHAPSODY on Dragon, not by the model job (`jobs/model.sh`). On a node that both use, `simulation_gpus` lists only the GPUs the pipelines leave |

## The seams

| Where | What it does now | Who wires it |
|---|---|---|
| `autonmi.remote.RemoteAgents` | the settings | |
| `autonmi.remote.AgentSessions` | the interface, a `Protocol` | Aymen: RHAPSODY's agent sessions on Dragon's Agent Batch Generator, a RHAPSODY backend with `initialize()` and `shutdown()`, whose handle pickles into a population's process |
| `autonmi.remote.start_service`, called by `Campaign.start_services` | raises `NotImplementedError`, before anything starts | Andrew: start the service through RHAPSODY's API; stop it in `Campaign.close` |
| `autonmi.remote.transports`, called by `run_population` | raises `NotImplementedError` | Andrew: Flowgentic's session transport, one per pipeline; `agent_done` reaching a transport, to close the agent's session |
| `PopulationConfig.remote` | chooses; `None` is local-side | |

## Open questions

For Andrew and Aymen, from the Agent Batch Generator's code:

1. **Where a turn ends.** Does the generator yield after each model reply, with its tool calls, or
   does it run the tool calls itself? This design needs the first.
2. **Pipelines.** Is a session pinned to one inference pipeline, where its context is cached, and can
   the client choose which? The fleet would then have one replica per pipeline, and route each agent
   to one of them.
3. **Admission.** What does a pipeline do past its own limits: queue, or refuse? Which caps on tokens
   and requests in flight keep it below them?
4. **Sessions at scale.** Can 100,000 sessions be open at once? What does a session hold while its
   agent waits minutes on a simulation: the text, or the cached context too?
5. **Repeats.** Can the generator recognise a turn sent again, by its number?
6. **The handle.** Under Dragon each population is a process of its own. Does the service's handle
   pickle into it, as Dragon queues do?
7. **Telemetry.** Which times does the service measure per turn (queued, prefill, decode)? Should
   RHAPSODY's inference events land in each population's checkpoint?

Two more, for later:

- **Scripted agents** call the model with messages that need not extend their conversation. The
  transport would open a new session at each such call. Do scripted agents stay local-side?
- **Streaming.** A turn returns the whole reply. Nothing in AUTONMI reads tokens as they stream.

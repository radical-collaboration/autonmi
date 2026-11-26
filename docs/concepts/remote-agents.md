# Remote-side agents

A design, with its seams in the code. Nothing in it runs yet: a campaign that asks for remote-side
agents stops with `NotImplementedError` before it starts anything. Local-side agents stay the default,
and a run that does not ask for remote-side agents runs as before.

It is written against Dragon's Agent Batch code (`dragon.ai.agent.batch`) as of 26 Nov 2026, which is
not released.

## Local-side and remote-side

**Local-side agents** are what AUTONMI runs today. A population runs its agents in its own process,
on Flowgentic:

- the agent host (`AgentHost`) starts them, caps how many are live, and reports each one's end;
- the loop (`LoopRunner`, for a `ToolAgent`) runs each one;
- every model call goes through the population's fleet (Flowgentic's `Fleet`), to a vLLM server over
  HTTP or to the application's stub, with the agent's whole conversation; the fleet admits, routes
  and counts each call;
- the tools run on AUTONMI's side: task tools as tasks on the population's engine, MCP tools through
  the tool service.

**Remote-side agents:** each agent is a long-lived session of Dragon's Agent Batch Generator, reached
through RHAPSODY.

- **Sessions.** Dragon's Batch places each session and runs its inputs in order.
- **Turns.** A turn takes one user message. Dragon's agent runtime then makes the model calls and the
  tool calls on Dragon's side, until the model answers or the turn's rounds run out.
  - The model calls go to the inference pipeline on the session's node.
  - The tool calls go to Python tools registered on Dragon's side, or to MCP servers by URL.
- **A turn's result** is the answer, or the error, and the messages the turn added.
- **The conversation** lives in the session's memory only.
- **One runtime per node.** The sessions on a node share one runtime: one client per pipeline and
  one connection per MCP server, with caps on the turns, model requests and MCP calls in flight.

AUTONMI never calls Dragon: it reaches Dragon only through RHAPSODY's API. The path is AUTONMI,
Flowgentic, RHAPSODY, Dragon.

```text
             local-side                               remote-side
             ----------                               -----------
AUTONMI      population                               population
               |                                        |
Flowgentic   AgentHost > LoopRunner > Fleet             AgentHost > session runner
                             |          |                               |
                        ToolRuntime     |                               |
                             |          |                               |
RHAPSODY         task tools: the        |                         agent sessions
                 population's engine    |                               |
                             |          |                               |
Dragon                       |          |                   Batch generator sessions, each turn:
                             |          |                     model calls > the node's pipeline
                             |          |                     tool calls  > MCP servers, by URL
             MCP tools > tool service   |
                                   vLLM server
```

## Where Flowgentic sits

**Per agent, the host. Per model call or tool call, nothing:** a session makes its agent's calls
inside its turn, on Dragon's side, where Flowgentic does not see them.

- **The agent host** still starts the agents, staggers the first wave, caps the live ones
  (`max_live`) and counts them by state. A remote-side agent is live while its session is open, so
  `max_live` also bounds the sessions open at once. The host reports each agent's end to `on_done`, so
  the rows keep coming from it. Flowgentic 0.7's agents on demand (`AgentHost.submit`) would let a
  population open sessions as agents arrive.
- **A session runner** takes the loop's place: it opens the agent's session, sends the agent's input
  as one turn, ends the agent with the turn's result, and closes the session.
- **The fleet** has no call to admit. Admission is Dragon's: caps per process on the turns and the
  model requests in flight.
- **The tool runtime** has no call to run: sessions call the MCP servers themselves. It would have
  some if it served the task tools over MCP ("Simulations").

### Keeping the fleet's admission

The fleet would keep admission control, as for local-side agents, in either of two ways. Neither is
in Dragon's code today.

1. **A turn that ends at the model's reply,** returning its tool calls. The loop stays in Flowgentic:
   each turn is one model call through the fleet, and the tools run on AUTONMI's side as for
   local-side agents. This needs a change in Dragon's agent runtime.
2. **Flowgentic's fleet as the sessions' model client.** Dragon's agent runtime builds its model
   client through a factory that its process can replace. RHAPSODY's backend could install one that
   sends each call through a Flowgentic fleet over the node's pipeline. That fleet would then admit
   the calls of every session on the node. It would run in Dragon's Batch processes, one per node,
   and split its caps across them with Flowgentic 0.7's exact shares.

Which one, if either, is open question 1.

## Choosing, per population

`PopulationConfig.remote` (`CampaignConfig.population.remote`) chooses:

- `None`, the default: local-side agents, as before.
- `autonmi.remote.RemoteAgents(...)`: remote-side agents. Its fields:
  - `pipeline`: the inference pipelines the sessions' model calls go to;
  - `timeout_s`: the time per turn;
  - `service`: the service's handle, which the campaign fills in.

A population's model calls go either to model servers or to sessions, not both: `remote` with `model`
raises `ValueError`. Remote-side agents are tool-calling agents (`ToolAgent`): a scripted agent's code
picks its steps on AUTONMI's side.

## The interface at RHAPSODY's boundary

`autonmi.remote.AgentSessions` is what RHAPSODY's agent sessions would offer, mapped onto the
generator's sessions. Messages are OpenAI Chat Completions JSON.

| Call | What goes in | What comes back |
|---|---|---|
| `open(agent_id, pipeline=, system_prompt=, mcp_servers=, max_rounds=, timeout_s=)` | the agent's id; the pipeline; the system prompt; the tools, as the URLs of their MCP servers; the limits: model calls per turn (the agent's `max_model_calls`) and time per turn | the session's id |
| `send(session, message)` | one user message | the turn's number, its answer or its error, the messages it added (the model's tool calls and their results included), its time |
| `close(session)` | | |

- **Order:** a session runs its turns one at a time, in the order they are sent.
- **A failed turn** adds nothing to the conversation, and the session goes on.
- **The agent's end:** the runner ends the agent as done, with the turn's answer and messages, or as
  failed, with the turn's error.
- **Sampling:** a session takes none of its own. The pipeline's settings apply.
- **Usage:** a turn reports no tokens (open question 2).

## Tools

- **MCP tools.** Sessions call the application's MCP servers by URL. Today the servers listen on
  127.0.0.1 on the mini-app's node (`AgentDefinition.services`), and the tool services relay the agents'
  calls to them over queues. For remote-side agents, the servers must listen on an address the
  sessions' nodes reach. The tool services are then not used.
- **Inline tools** run in the population's process, so they have no place on the remote side. Dragon's
  side can run Python tools registered in a module importable on every node. This interface leaves
  them out.
- **Task tools** are the simulations, below.

## Simulations

A session's call to a simulation can stay a RHAPSODY task only if it reaches a population's engine.
Nothing does that yet. Two ways are open (open question 4):

- **Flowgentic's `ToolRuntime` as an MCP server.** It serves the population's task tools over MCP,
  and the generator calls it by URL, as any MCP server. Each call becomes a task on the population's
  engine, with Flowgentic's placement and retries: `ToolRuntime(place=...)` and
  `TaskTool(retries=..., retry_on=...)`, in review for Flowgentic 0.7. The task's record keeps the
  agent that called it, so the rows' task counts and the check `simulation_tasks_match_the_application`
  hold. It needs the server to listen on an address the sessions' nodes reach, not on 127.0.0.1.
- **RHAPSODY gives the sessions the task tools another way.**

**No suspension on AUTONMI's side.** An agent does not suspend there: its session waits inside its
turn, on Dragon's side, while the task runs. The store's suspensions are not used.

Without either, remote-side agents have MCP tools only.

## Results, rows and checks

- **The end:** `status`, `error`, `t_start` and `t_end` come from the host, as before, once the runner
  ends the agent with its turn's result.
- **Model calls:** `model_calls` would be counted from the turn's messages, one per model reply.
  `model_wait_s` and `model_service_s` have no source: a turn reports neither.
- **Tasks:** `tasks_ok` and the other task counts come from the simulations' tasks, once they reach
  the population's engine.
- **The application's side:** `definition.rows(pop)` and `definition.verify(rows, store)` run as
  before. Its tools must write their results where `rows` reads them, such as the store, by its spec.

The run's checks (`autonmi.assemble`):

- `every_agent_has_a_row` and `every_done_agent_has_its_result` are unchanged.
- `simulation_tasks_match_the_application` holds once the simulations are tasks on the population's
  engine.
- `fleet_calls_match_the_rows` compares the fleet's calls with the rows'. The fleet makes none, so
  the campaign must not register it for remote-side populations.
- `tokens_match_the_servers` needs vLLM's counters. A run without vLLM servers does not sample them,
  and the campaign does not register it then.

## What stays and what changes

| | Stays | Changes |
|---|---|---|
| Checkpointing and suspension | | No suspension on AUTONMI's side: a session waits on Dragon's side. The conversation lives only in the session's memory and is not durable. The runner can keep each turn's messages in the store, but a lost session cannot be opened again with them (open question 3) |
| Telemetry | The host's states and spans; the rows; each population engine's RHAPSODY checkpoint, with the simulations' tasks | No `chat` spans: the fleet makes no call. Dragon's runtime counts turns, model calls and their time, tool calls and MCP calls, per process, not per agent, and no tokens |
| Recovery | One agent's failure never stops another; a failed population stops the run, as before | A failed turn is reported, and the session goes on. A lost session or node fails its agent. The fleet's waiting out of a model server does not apply: the pipeline's own handling does |
| Admission | | Dragon's caps per process, on turns and on model requests per pipeline, unless the fleet keeps it ("Keeping the fleet's admission") |
| GPU placement | The simulations' GPUs: `simulation_gpus`, pinned per node | The model's GPUs are the pipelines', one pipeline per node, and a session uses its own node's. So where Batch places a session decides which pipeline serves its agent. On a node that both use, `simulation_gpus` lists only the GPUs the pipelines leave |

## The seams

| Where | What it does now | Who wires it |
|---|---|---|
| `PopulationConfig.remote` | chooses; `None` is local-side | |
| `autonmi.remote.RemoteAgents` | the settings | |
| `autonmi.remote.AgentSessions` | the interface, a `Protocol` | Aymen: RHAPSODY's agent sessions on Dragon's Agent Batch Generator, a RHAPSODY backend with `initialize()` and `shutdown()` that starts the pipelines and whose handle pickles into a population's process |
| `autonmi.remote.start_service`, called by `Campaign.start_services` | raises `NotImplementedError`, before anything starts | Andrew: start the service through RHAPSODY's API; stop it in `Campaign.close` |
| `autonmi.remote.runner`, called by `run_population` in the loop's place | raises `NotImplementedError` | Andrew: Flowgentic's session runner; the rows' model calls from the turns' messages; `fleet_calls_match_the_rows` left out for remote-side populations |
| `AgentDefinition.services` | the MCP servers listen on 127.0.0.1 | the servers on an address the sessions' nodes reach |
| the simulations' way to the population's engine | none | open question 4 |

## Open questions

For Andrew and Aymen, and Matteo for the first:

1. **Admission.** Should the fleet keep admission control, through a turn that ends at the model's
   reply or through Flowgentic's fleet as the sessions' model client ("Keeping the fleet's admission")?
   Or are Dragon's caps per process enough?
2. **Usage and times.** Can a turn report each model call's tokens (prompt, completion, cached) and
   its times? The rows, the token check and cache-aware admission need them.
3. **Opening with a conversation.** Can a session open with earlier messages, so that an agent whose
   session was lost goes on?
4. **Simulations.** Flowgentic's `ToolRuntime` serving the task tools as an MCP server, or RHAPSODY
   giving sessions the task tools another way ("Simulations")?
5. **Sessions at scale.** What does each session cost a node: a thread, memory, an I/O slot of Batch?
   Can 100,000 be open at once?
6. **The handle.** A Batch client in each population's process, or one in the campaign's that the
   populations reach through RHAPSODY?
7. **Input.** A turn takes a string. What about an agent whose input is a list of messages?

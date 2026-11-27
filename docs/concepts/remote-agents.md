# Remote-side agents

!!! warning "Experimental"
    Remote-side agents are opt-in and outside the stability promise of AUTONMI's releases: their
    interface (`autonmi.remote`) may change in any release. Local-side agents stay the default, and a
    run that does not ask for remote-side agents runs as before.

A design, with its seams in the code.

- **What runs:** the session runner (`autonmi.remote.SessionRunner`), with any agent-sessions service
  you give it (`autonmi.remote.AgentSessions`).
- **What does not, yet:** RHAPSODY's agent sessions on Dragon's Agent Batch Generator.
  `autonmi.remote.start_service` raises `NotImplementedError` until they are wired.

The design is written against Dragon's Agent Batch code (`dragon.ai.agent.batch`) as of 26 Nov 2026,
which is not released.

## Local-side and remote-side

**Local-side agents** are what AUTONMI runs today. The campaign is an AsyncFlow graph, and each
population is a node of it, with an AsyncFlow engine of its own. A population runs its agents in its
own process, on Flowgentic:

- the agent host (`AgentHost`) starts them, caps how many are live, and reports each one's end;
- the loop (`LoopRunner`, for a `ToolAgent`) runs each one;
- every model call goes through the population's fleet (Flowgentic's `Fleet`), to a vLLM server over
  HTTP or to the application's stub, with the agent's whole conversation; the fleet admits, routes
  and counts each call;
- the tools run on AUTONMI's side: task tools as AsyncFlow tasks on the population's AsyncFlow
  engine, which submits them through RHAPSODY's execution backend (under Dragon, its native Dragon
  backend) to Dragon's worker processes; MCP tools through the tool service.

**Remote-side agents:** each agent is a long-lived session of Dragon's Agent Batch Generator, reached
through RHAPSODY.

- **Sessions.** Dragon's Batch places each session and runs its inputs in order.
- **Turns.** A turn takes one user message. Dragon's agent runtime then makes the model calls and the
  tool calls on Dragon's side, until the model answers or the turn's rounds run out.
  - The model calls go to the inference pipeline on the session's node.
  - The tool calls go to Python tools registered on Dragon's side, or to MCP servers by URL.
- **A turn's result** is the answer, or the error, and the messages the turn added.
- **The conversation** lives in the session's memory only.
- **One runtime per Batch process.** The sessions in a process share one runtime: one model client per
  pipeline and one connection per MCP server, with caps on the turns, model requests and MCP calls in
  flight.

AUTONMI never calls Dragon: it reaches Dragon only through RHAPSODY's API. The stack is AUTONMI,
Flowgentic, AsyncFlow, RHAPSODY, Dragon.

## Proposal

Two pieces, so that every model call and every simulation of a remote-side agent goes through
Flowgentic on its way down the stack (AUTONMI, Flowgentic, AsyncFlow, RHAPSODY, Dragon). The other
options stay below as alternatives.

**1. Model calls: a Flowgentic fleet as the sessions' model client.** Dragon's agent runtime builds its
model client through a factory, which its process can replace. RHAPSODY's backend installs, through
that factory, a client that sends each call through a Flowgentic fleet over the node's pipeline. The
fleet then:

- admits, routes and caps each call, per agent, as it does for local-side agents. Dragon's runtime
  marks the agent whose turn is running, so the client can tell the fleet which agent calls;
- holds one fleet per Batch process. With several processes on one pipeline, Flowgentic 0.7's exact
  shares (`Fleet(process=...)`, in review) split the caps between them;
- counts each call's tokens. A turn does not report them, but Dragon's pipeline client can return
  them with each reply.

The client must speak the interface Dragon's tool dispatcher calls. That interface asks for the
reply's text, and has the model request tools through guided decoding (a JSON schema), not through
OpenAI tool calls.

**2. Tools: Flowgentic's `ToolRuntime` as an MCP server.** The population's tool runtime serves its
task tools over MCP, and each session calls it by URL, as any MCP server. Each call is an AsyncFlow
task on the population's AsyncFlow engine, which submits it through RHAPSODY's execution backend to
Dragon's worker processes, as for local-side agents. So simulations stay tasks, with Flowgentic's
placement and retries (in review for Flowgentic 0.7):

- placement: `ToolRuntime(place=...)`;
- retries: `TaskTool(retries=..., retry_on=...)`, and `TaskOrder.again`, which lets a population-wide
  budget refuse a run again.

It needs the server on an address the sessions' nodes reach, not on 127.0.0.1. Each session's MCP
call must outlast its simulation, and so must its turn's timeout.

**With both,** Flowgentic does on the remote side what it does on the local side:

- the host starts the sessions and caps the live ones. Flowgentic 0.7's agents on demand
  (`AgentHost.submit`, in review) open them as agents arrive;
- the fleet admits every model call;
- the tool runtime runs every simulation.

Dragon needs nothing new beyond the factory it has, if that factory may be used this way: Dragon
documents it for tests (question 2 below).

**Questions on the proposal:**

- **For RHAPSODY:** can its Agent Batch integration install a client through that factory, in every
  Batch process, before the process's first session?
- **For Dragon's Agent Batch:** is this the path to connect down? May the factory be used this way?
- **For both:** a process's sessions share one connection per MCP server, so a call to the tool
  runtime does not say which agent made it, and the rows count tasks per agent. How should a call name
  its agent? Dragon's runtime knows the agent whose turn is running, and the same factory hook builds
  its MCP clients, so a client installed there could add the agent's id to each call.

```text
             agents                       model calls             task tools (the simulations)
AUTONMI      population
               |
Flowgentic   AgentHost > session runner   fleet client <------+   ToolRuntime, as an MCP server <-+
               |                            |                 |     |                             |
AsyncFlow      |  campaign graph            |                 |   population engine               |
               |                            |                 |     |                             |
RHAPSODY     agent sessions                 |                 |   execution backend               |
               |                            v                 |     v                             |
Dragon       generator sessions           the node's pipeline |   worker processes                |
               a turn's model calls --------------------------+                                   |
               a turn's task tool calls, MCP by URL ----------------------------------------------+
               a turn's other MCP tool calls > the application's MCP servers
```

The campaign graph runs each population as one of its nodes. The population's engine is its own
AsyncFlow engine: it submits each task tool through RHAPSODY's execution backend (under Dragon, the
native Dragon backend) to Dragon's worker processes, for local-side and remote-side agents alike.

## Where Flowgentic sits

**Per agent, the host.** It starts the agents, staggers the first wave, caps the live ones
(`max_live`) and counts them by state. A remote-side agent is live while its session is open, so
`max_live` also bounds the sessions open at once. The host reports each agent's end to `on_done`, so
the rows keep coming from it.

**The session runner** (`autonmi.remote.SessionRunner`) takes the loop's place: it opens the agent's
session, sends the agent's input as one turn, ends the agent with the turn's result, and closes the
session however the turn ends.

**Per call, only through the proposal.** A session makes its agent's calls inside its turn, on
Dragon's side. Without the proposal, Flowgentic does not see them: the fleet has no call to admit, and
the tool runtime none to run.

### Alternatives for the model calls

1. **A turn that ends at the model's reply,** returning its tool calls. The loop stays in Flowgentic:
   each turn is one model call through the fleet, and the tools run on AUTONMI's side as for
   local-side agents. This needs a change in Dragon's agent runtime.
2. **Dragon's caps alone:** per process, on the turns and the model requests in flight. Then no
   Flowgentic fleet admits or counts, and a turn reports no tokens.

## Choosing, per population

`PopulationConfig.remote` (`CampaignConfig.population.remote`) chooses:

- `None`, the default: local-side agents, as before.
- `autonmi.remote.RemoteAgents(...)`: remote-side agents. Its fields:
  - `sessions`: the agent-sessions service whose sessions run the agents;
  - `pipeline`: the inference pipelines the sessions' model calls go to, `"default"` by default;
  - `mcp_servers`: the URLs of the MCP servers whose tools every session may call, none by default;
  - `timeout_s`: the time per turn, 600 s by default.

```python
from autonmi import PopulationConfig
from autonmi.remote import RemoteAgents

population = PopulationConfig(remote=RemoteAgents(sessions, mcp_servers=("http://node1:8000/mcp",)))
```

- A population's model calls go either to model servers or to sessions, not both: `remote` with
  `model` raises `ValueError`.
- Remote-side agents are tool-calling agents (`ToolAgent`): a scripted agent's code picks its steps
  on AUTONMI's side, so a population of scripted agents with `remote` raises `TypeError`.
- A session gets the agent's system prompt, and its `max_model_calls` as the turn's rounds. The
  agent's own tools are not given to the sessions, which call `mcp_servers`, and its `nudge` is not
  used.
- `sessions` must pickle: under Dragon each population's process gets a copy, and a campaign copies
  its settings to record them (`campaign.json` holds the service's `str`).

## The interface at RHAPSODY's boundary

`autonmi.remote.AgentSessions` is what RHAPSODY's agent sessions would offer, mapped onto the
generator's sessions. Messages are OpenAI Chat Completions JSON.

| Call | What goes in | What comes back |
|---|---|---|
| `open(agent_id, pipeline=, system_prompt=, mcp_servers=, max_rounds=, timeout_s=)` | the agent's id; the pipeline; the system prompt; the tools, as the URLs of their MCP servers (the population's tool runtime among them, with the proposal); the limits: model calls per turn (the agent's `max_model_calls`) and time per turn | the session's id |
| `send(session, message)` | one user message | an `autonmi.remote.Turn`: its answer or its error, the messages it added (the model's tool calls and their results included), its number and its time |
| `close(session)` | | |

- **Order:** a session runs its turns one at a time, in the order they are sent.
- **A failed turn** returns its error, adds nothing to the conversation, and the session goes on.
- **The agent's input** is one user message: a string, or a single user message. Any other input
  fails the agent before its session opens.
- **The agent's end:** the runner ends the agent as done, with the `Turn` as its output, or as failed:
  - with the turn's error (`RuntimeError`); a `Turn` has an answer or an error;
  - with the service's own error, when `open` or `send` raises;
  - with `TimeoutError`, when the session has not opened, or the turn has not returned, after
    `timeout_s`. A session whose `open` timed out or was cancelled is the service's to free.
- **Closing:** the runner closes the session however the agent ends, cancellation included. A
  population waits for its sessions still closing, for at most `timeout_s`, before it ends. A close
  that fails is logged and counted (`close_errors`), and does not change the agent's end.
- **Sampling:** a session takes none of its own. The pipeline's settings apply.
- **Usage:** a turn reports no tokens. With the proposal, the fleet counts them.

## Tools

- **MCP tools.** Sessions call MCP servers by URL. Today the application's servers listen on 127.0.0.1
  on the mini-app's node (`AgentDefinition.services`), and the tool services relay the agents' calls
  to them over queues. For remote-side agents, every MCP server must listen on an address the
  sessions' nodes reach, and the tool services are not used.
- **Inline tools** run in the population's process, so they have no place on the remote side. Dragon's
  side can run Python tools registered in a module importable on every node. This interface leaves
  them out.
- **Task tools** are the simulations, below.

## Simulations

They stay AsyncFlow tasks on the population's AsyncFlow engine, submitted through RHAPSODY's execution
backend, with the proposal's second piece. The alternative is that RHAPSODY gives the
sessions the task tools another way.

**No suspension on AUTONMI's side.** An agent does not suspend there: its session waits inside its
turn, on Dragon's side, while the task runs. The store's suspensions are not used.

Without either, remote-side agents have MCP tools only.

## Results, rows and checks

- **The end:** `status`, `error`, `t_start` and `t_end` come from the host, as before, once the runner
  ends the agent with its turn's result.
- **Model calls:** a row's `model_calls`, `model_wait_s` and `model_service_s` count the population
  fleet's calls, which remote-side agents do not make: they are 0. The session runner's stats (the
  population's `runner` stats) count, per population:
  - the sessions opened and closed, and those that did not close (`close_errors`);
  - the turns that returned (`turns`), and those of them that failed (`turn_errors`);
  - the agents whose session did not open or whose turn did not return, in time (`timeouts`) or
    because the service raised (`service_errors`);
  - the model calls and tool calls in the turns' messages.

  An application that keeps them per agent reads them from the `Turn` its `on_done` gets. With the
  proposal, the fleet in Dragon's processes measures them.
- **Tasks:** `tasks_ok` and the other task counts come from the simulations' tasks, once they reach
  the population's AsyncFlow engine and name their agent.
- **The application's side:** `definition.rows(pop)` and `definition.verify(rows, store)` run as
  before. Its tools must write their results where `rows` reads them, such as the store, by its spec.

The run's checks (`autonmi.assemble`):

- `every_agent_has_a_row` and `every_done_agent_has_its_result` are unchanged.
- `simulation_tasks_match_the_application` holds once the simulations are AsyncFlow tasks on the
  population's engine, counted per agent.
- `fleet_calls_match_the_rows` compares the fleets' calls, in Flowgentic's export, with the rows'.
  - Without the proposal, no fleet makes a call and no row counts one, so it holds.
  - With the proposal, it holds once each fleet's export lands in the run directory, and the rows
    count the fleet's calls in Dragon's processes.
- `tokens_match_the_servers` needs vLLM's counters. A run without vLLM servers does not sample them,
  and the campaign does not register it then.

## What stays and what changes

| | Stays | Changes |
|---|---|---|
| Checkpointing and suspension | | No suspension on AUTONMI's side: a session waits on Dragon's side. The conversation lives only in the session's memory and is not durable. The runner can keep each turn's messages in the store, but a lost session cannot be opened again with them (open question 1) |
| Telemetry | The host's states and spans; the rows; the RHAPSODY checkpoint of each population's AsyncFlow engine, with the simulations' tasks | With the proposal, the fleets' `chat` spans and tokens come from Dragon's processes. Dragon's runtime counts turns, model calls and their time, tool calls and MCP calls, per process, not per agent, and no tokens |
| Recovery | One agent's failure never stops another; a failed population stops the run, as before. With the proposal, a lost simulation runs again under `TaskTool(retries=...)` | A failed turn is reported, and the session goes on. A lost session or node fails its agent. The fleet's waiting out of a model server does not apply: the pipeline's own handling does |
| Admission | With the proposal: the fleet, per agent, with each process's share | Without it: Dragon's caps per process, on turns and on model requests per pipeline |
| GPU placement | The simulations' GPUs: `simulation_gpus`, pinned per node; with the proposal, `ToolRuntime(place=...)` | The model's GPUs are the pipelines', one pipeline per node, and a session uses its own node's. So where Batch places a session decides which pipeline serves its agent. On a node that both use, `simulation_gpus` lists only the GPUs the pipelines leave |

## The seams

| Where | What it does now | Wired in |
|---|---|---|
| `PopulationConfig.remote` | chooses; `None` is local-side | |
| `autonmi.remote.RemoteAgents` | the settings | |
| `autonmi.remote.AgentSessions`, `autonmi.remote.Turn` | the interface, a `Protocol`, and a turn's result | RHAPSODY: its agent sessions on Dragon's Agent Batch Generator, a RHAPSODY backend with `initialize()` and `shutdown()` that starts the pipelines and whose handle pickles into a population's process |
| `autonmi.remote.start_service` | raises `NotImplementedError`; nothing calls it yet | AUTONMI: start the service through RHAPSODY's API, from the campaign, and stop it when the campaign closes |
| `autonmi.remote.runner`, called by `run_population` in the loop's place | returns a `SessionRunner`, which runs each agent as one turn of a session | |
| the sessions' model client (proposal, 1) | none | Flowgentic: a fleet client with the interface Dragon's tool dispatcher calls. RHAPSODY: its backend installs it through Dragon's factory, in every Batch process |
| the population's task tools over MCP (proposal, 2) | none | Flowgentic: its `ToolRuntime` as an MCP server; AUTONMI: its URL among each session's MCP servers |
| `AgentDefinition.services` | the MCP servers listen on 127.0.0.1 | the servers on an address the sessions' nodes reach |

## Open questions

The questions on the proposal are in [Proposal](#proposal). The others:

1. **Opening with a conversation.** Can a session open with earlier messages, so that an agent whose
   session was lost goes on?
2. **Sessions at scale.** Each session is a thread in its node's Batch manager process. What else does
   it cost a node: memory, an I/O slot of Batch? Can 100,000 be open at once?
3. **The handle.** A Batch client in each population's process, or one in the campaign's that the
   populations reach through RHAPSODY?
4. **Input.** A turn takes a string. What about an agent whose input is a list of messages?

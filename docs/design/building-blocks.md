# Building blocks

AUTONMI is assembled from building blocks, each with one capability and one interface
([Principles](principles.md#building-blocks)). This page describes each block: what it does, the
interface AUTONMI uses and in which module, what AUTONMI uses it for, and where its own
documentation is.

| Block | What it does for AUTONMI | Control or ownership |
|---|---|---|
| [AsyncFlow](#asyncflow) | The application's graph: each population is a node; its simulations are tasks of its own engine | control |
| [Flowgentic](#flowgentic) | The agent host and loop, task and MCP tools, the fleet client for model servers, the OpenTelemetry records | control |
| [RHAPSODY](#rhapsody) | The backends: tasks on a thread or process pool, or on Dragon; agents on Dragon's agent engines | the interface between |
| [Dragon](#dragon) | The runtime on one node or several: processes, queues, placement, a distributed dictionary, inference pipelines and agents | ownership; control too, for its own agents |
| [RaDEX](#radex) | The agents' state and the simulations' results, in Dragon's distributed dictionary | ownership |
| [vLLM](#vllm) | The model servers | ownership |
| [Workflow Mini-Apps](#workflow-mini-apps) | `MiniApp`: assembles and verifies a run of many engines | neither: checks |
| [a2a-hpc](#a2a-hpc) | Calls between agents | neither: messages |

## Where AUTONMI sits

![Where AUTONMI sits: the systems it runs on, which hold control and which ownership, and the seams where another tool fits](../images/stack.svg)

--8<-- "README.md:stack"

## AsyncFlow

[AsyncFlow](https://radical-cybertools.github.io/radical.asyncflow/) runs graphs of asynchronous
tasks on a backend.

- **Interface:** `radical.asyncflow.WorkflowEngine`, on a RHAPSODY execution backend.
- **In AUTONMI:** the mini-app's script owns the application's engine, and the campaign adds a node
  to its graph for each population (`autonmi.campaign`). Each population has an engine of its own,
  where every task tool, such as a simulation, is a task (`autonmi.population`).

## Flowgentic

[Flowgentic](https://stride-research.github.io/flowgentic/) runs agents, and holds their clients to
model servers, tools and stores. AUTONMI runs its local-side agents on Flowgentic, and drives its
remote-side agents, Dragon's agents, through Flowgentic's `flowgentic.remote`.

For each population, AUTONMI makes Flowgentic's clients and passes them in
(`autonmi.population`):

- **The model servers** (local-side agents only). The fleet (`flowgentic.fleet.Fleet`) sends an
  agent's model calls to model server replicas: it keeps each agent on one replica, admits calls
  under each replica's caps, and, with a `Recovery`, waits out a replica that goes away.
- **The tools.** The tool runtime (`ToolRuntime`) runs task tools as tasks of the population's
  AsyncFlow engine, and calls MCP tools through the
  [tool service](https://stride-research.github.io/flowgentic/features/tool-service/), which calls
  them for many agent processes (`autonmi._toolservice`).
- **State.** A key-value store, in memory or on RaDEX, keeps a suspended agent's state
  (`autonmi.store`).

So the same local-side agent code runs on a laptop and on an allocation under Dragon.

- **Local-side agents.** Flowgentic's agent host (`AgentHost`) runs a population's agents in its
  process, each through a runner: Flowgentic's `LoopRunner` for a tool-calling agent, AUTONMI's own
  for a scripted one.
- **Remote-side agents**, through
  [`flowgentic.remote`](https://github.com/stride-research/flowgentic/blob/main/docs/features/remote-agents.md),
  experimental in Flowgentic and in AUTONMI. Dragon's agents make each turn's model calls and tool
  calls, and keep the agent's conversation while it lives. Flowgentic's `RemoteRunner` starts and
  stops each agent and sends its turns through RHAPSODY's agent contract; its `ToolBridge` serves the
  population's tools to the agents over MCP, from the campaign's process (`autonmi.remote`).

What Flowgentic brings to [1 to N runtimes](deployment.md):

- **Model servers shared by several runtimes.** For local-side agents,
  `Fleet(process=(index, processes))` splits each replica's caps exactly among agent processes,
  which agree on their parts without talking to each other
  ([Many agent processes](https://stride-research.github.io/flowgentic/features/fleet/#many-agent-processes)).
  With the processes numbered across every runtime, and each given the same replicas in the same
  order, several runtimes could share the same model servers within their caps. AUTONMI does not use
  this yet: it gives each population a share of the caps within one campaign
  ([The model fleet](../concepts/services.md#the-model-fleet)).
- **Records that outlive a runtime.** Flowgentic's `Campaign` (`flowgentic.campaign`, on
  Flowgentic's main, in no release yet) keeps a durable record of a campaign's agents
  ([Campaigns](https://github.com/stride-research/flowgentic/blob/main/docs/features/campaigns.md)).
  In a store that outlives the allocation, a `FileStore` or Flowgentic's store service, the record
  outlives the run; AUTONMI's stores today live inside it. One process holds a Flowgentic campaign at
  a time: while its lease is live, another is refused. So each runtime would hold a campaign of its
  own. The campaigns could share one store, each under its own name, for a summary across runtimes
  to read. AUTONMI's campaigns do not use Flowgentic's `Campaign` yet, and several runtimes writing
  one store has not been tested.

An idea, not planned: the fleet calls each model server through a transport
(`flowgentic.fleet.Transport`). A transport over Dragon's inference queues could let local-side
agents call Dragon's inference pipelines without HTTP.

## RHAPSODY

[RHAPSODY](https://radical-cybertools.github.io/rhapsody/) runs tasks and agents on backends behind
one interface, and records what they did.

- **Execution backends**, which AsyncFlow takes:
    - `ConcurrentExecutionBackend`: tasks on a `concurrent.futures` executor, for a population run
      locally, and for a remote-side population's task tools.
    - `DragonNativeExecutionBackend`: tasks on Dragon's processes, placement policies and queues,
      for a population under Dragon (`PopulationConfig.backend="dragon"`, `autonmi.population`).
      RHAPSODY decides where each task runs, and Dragon runs it.
    - `DragonExecutionBackend`: tasks on Dragon's Batch layer, which decides how they run. AUTONMI
      starts it as the Batch runtime that runs Dragon's agents (`autonmi.remote`).
- **Agent backends**, behind RHAPSODY's agent contract (`rhapsody.backends.agents`), for
  remote-side agents: `DragonAgentBackend` (`engine="dragon"`) and `DragonBatchAgentBackend`
  (`engine="dragon-batch"`, on Dragon's agent batch API). A RHAPSODY `Session` holds the engine.
- **Other backends:** `DragonVllmInferenceBackend` starts the vLLM inference pipelines of
  remote-side agents (`autonmi.remote`); `DragonDataBackend` starts the distributed dictionary under
  RaDEX (`autonmi._runtime`).

The agent contract and both Dragon agent backends are in no RHAPSODY release yet
([Remote-side agents](../concepts/remote-agents.md#what-it-needs)).

## Dragon

[Dragon](https://dragonhpc.github.io/dragon/doc/_build/html/index.html) is a runtime for distributed
Python across nodes. AUTONMI uses these parts of it:

- **The runtime:** processes, queues, and
  [placement policies](https://dragonhpc.github.io/dragon/doc/_build/html/ref/policy.html). A
  campaign with `runtime="dragon"` starts its populations, tool services and queues as Dragon
  objects, placed on nodes by hostname (`autonmi._runtime`, `autonmi._placement`).
- **[Batch](https://dragonhpc.github.io/dragon/doc/_build/html/uses/batch.html):** the Batch runtime
  that runs Dragon's agents, through RHAPSODY's `DragonExecutionBackend`.
- **Agents:** remote-side agents are Dragon's agents, on its agent batch API
  (`dragon.ai.agent.batch`), through RHAPSODY's agent backends. The agent batch API is in no Dragon
  release yet ([Remote-side agents](../concepts/remote-agents.md#what-it-needs)); Dragon's
  [agent framework guide](https://dragonhpc.github.io/dragon/doc/_build/html/uses/agent.html)
  describes its released agent framework.
- **[Inference pipelines](https://dragonhpc.github.io/dragon/doc/_build/html/uses/inference.html):**
  vLLM served across a runtime's GPUs, for remote-side agents.
- **[The distributed dictionary](https://dragonhpc.github.io/dragon/doc/_build/html/ref/data/index.html):**
  the memory under RaDEX.

## RaDEX

[RaDEX](https://github.com/radical-cybertools/radex) is a data exchange layer on Dragon's
distributed dictionary.

- **Interface:** Flowgentic's `RadexStore`, a `KeyValueStore`, with tensors.
- **In AUTONMI:** the store under Dragon (`radex:<descriptor>`, `autonmi.store`): the agents' state,
  the simulations' results, and the endpoints the populations publish. Locally, a dictionary in the
  process takes its place ([The store](../concepts/services.md#the-store)).

## vLLM

[vLLM](https://docs.vllm.ai/) serves models over an OpenAI-compatible HTTP API.

- **Local-side agents** call model servers in a job of their own (`jobs/model.sh`), through the
  fleet. AUTONMI waits for each server's `/health`, and waits out a server that goes away
  (`autonmi.models`, [Model servers](../guides/model-servers.md)). Any server that speaks the API
  fits; only vLLM is tested.
- **Remote-side agents** call vLLM inference pipelines that Dragon runs, started through RHAPSODY.
- **The servers' counters.** A run can sample vLLM's Prometheus metrics, and check its token counts
  against them (`autonmi.vllm`, [Telemetry and checks](../concepts/telemetry.md)).

## Workflow Mini-Apps

[Workflow Mini-Apps](https://radical-cybertools.github.io/workflow-mini-apps/) assembles a run of
many engines and verifies it.

- **Interface:** `wfMiniAPI.api.MiniApp`.
- **In AUTONMI:** the mini-app's script owns the `MiniApp`; the campaign registers what the run must
  produce, and each population is a part of it (`autonmi.campaign`). The conformance kit checks an
  application's run against its shape ([Write an application](../guides/write-an-application.md)).
  A run can go without it (`app=None`).

## a2a-hpc

a2a-hpc carries messages between agents on HPC. It is not public yet.

- **In AUTONMI:** calls between a campaign's agents (`autonmi.calls`). Each population runs an
  a2a-hpc endpoint that answers calls, and makes its agents' calls through one a2a-hpc client
  ([Calls between agents](../concepts/calls.md)).

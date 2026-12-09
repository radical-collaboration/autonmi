# Deployment on Dragon

How an AUTONMI run maps onto Dragon runtimes: the design AUTONMI is heading for, what runs today, and
how to choose.

A run is a *campaign*: one script's process, the agents it splits into *populations* (groups of
agents run together), and one run directory. Agents are of two kinds:

- [Remote-side agents](remote-agents.md) run as Dragon's agents (`dragon.ai.agent.batch`), in a
  Dragon Batch runtime, and make their model calls to vLLM inference pipelines that Dragon runs.
- [Local-side agents](populations.md), the default, run in AUTONMI's populations (under Dragon, each
  a Dragon process) and call OpenAI-compatible model servers outside Dragon.

In short:

- **The design.** A deployment is a set of N Dragon runtimes, each over a group of nodes, each
  running one campaign. N is chosen per run, from 1, one runtime over the whole allocation, to the
  number of nodes, one runtime per node. The design supports both ends and every size between. One
  runtime over the whole allocation is a first-class deployment, the right choice for some runs, not
  a fallback.
- **Today.** Remote-side agents run with one runtime per node only, and nothing adds the per-node
  runs up. Local-side agents also run in one runtime across nodes.
- **The roadmap.** AUTONMI 0.3.0 makes runtimes over several nodes work for remote-side agents, lets
  a run set the group size, and adds a summary across runtimes.

The page is mostly about remote-side agents; [local-side agents](#local-side-agents) and
[Flowgentic's part](#flowgentics-part) are at the end.

## The design: 1 to N runtimes, chosen per run

![The design: the allocation split into groups of nodes, one Dragon runtime and one campaign per group, a pipeline on each host, and one summary across the runtimes](../images/deployment-design.svg)

For remote-side agents, only one runtime per node runs today
([Today](#today-one-runtime-per-node)); the rest of this section is the plan for AUTONMI 0.3.0
([The roadmap](#the-roadmap-autonmi-030)).

- **Groups.** The run splits its nodes into groups. Each group runs one Dragon runtime, and one
  campaign in it, with its own run directory. The groups do not share nodes.
- **The size of a group** will be a setting of the run, with a default
  ([The choice](#the-choice-and-its-default)). One group of every node is N = 1; groups of one node
  are N = the number of nodes.
- **One summary across runtimes** will add the groups' run directories up, so that N runtimes read
  as one run.

Inside a runtime over several nodes:

- **The campaign** keeps the runtime `"local"` and runs under the Dragon launcher across the group's
  nodes, as a remote-side campaign does today on one node. Its process runs on one node of the group.
- **The Batch runtime** that runs Dragon's agents spans every host of the group (`RemoteAgents.batch`).
- **A pipeline on each host, with its own queue.** Each `Pipeline` the campaign names gets one
  inference pipeline per host, on that host's GPUs, each with its own input queue.
- **Each host's agents call their own host's pipeline.** Dragon's agent options take one inference
  queue per host (`inference_queues`, a dict from host to queue). AUTONMI will give each host the
  queue of the pipeline on that host, so that an agent's model calls stay on the node it runs on.
- **The tool bridges listen on an address every node of the group reaches.** Each population with
  tools serves them with Flowgentic's tool bridge, in the campaign's process. The bridge serves plain
  HTTP with a bearer token, so the address must be on a network only the runtime's nodes reach
  ([Remote-side agents](remote-agents.md#what-it-does-not-run)).
- **Task tools stay on the campaign's node.** A remote-side population runs its task tools, such as
  simulations, on RHAPSODY's Concurrent backend, in the campaign's process. Spreading them over the
  group is not part of this plan.

Turns, from the campaign's process to the agents, and tool calls, back to it, cross the network for
agents on the group's other nodes. Model calls do not. Nothing crosses from one group to another.

## When one runtime fits

In the design, one runtime over the whole allocation (N = 1) is a first-class deployment. Local-side
agents run this way today; remote-side agents will from AUTONMI 0.3.0. It is the right choice when the
work crosses nodes:

- **Agents that call each other.** Calls between agents stay within a campaign
  ([Calls between agents](calls.md)), so agents that must reach any other agent need one campaign,
  and so one runtime. Calls are local-side only today: remote-side agents do not call each other yet.
- **Shared state.** A campaign has one store; agents in different runtimes share nothing.
- **Steering from global results.** An application that decides its next steps from the results of
  every agent sees them all only within one campaign.
- **Mixed resources.** A run that needs nodes of different kinds, such as GPU nodes for the models and
  CPU nodes for simulations, needs them in one runtime to use them together, as the groups do not
  share nodes. AUTONMI does not place work by kind of node yet ([Placement](placement.md)), and a
  remote-side campaign runs its simulations on its own node.
- **One view of the run.** One campaign has one store, one set of checks and one `summary.json`.

## Why several runtimes, especially at scale

Several runtimes, one per group of nodes, each with its own campaign, are the better choice for other
runs, more so the more nodes a run has:

- **How much a failure takes down.** The more nodes and the longer the run, the likelier a node fails
  during it. If losing a node ends the Dragon runtime, it ends the whole run when one runtime spans
  the allocation, and one group's run when each group has its own. Whether a runtime survives losing
  a node is not something AUTONMI has tested. If it survives, what a lost node costs within a campaign
  depends on the agents. With local-side agents, the population on that node fails, and the campaign then cancels
  the others and the run fails ([Failures](failures.md#a-population-that-fails)). With remote-side
  agents, the agents on that node fail, each on its own, and losing the campaign's own node ends the
  campaign. With a runtime per node started as the Dragon guide shows (`srun --kill-on-bad-exit=0`),
  a node's campaign that ends does not end the others.
- **Load on one process.** For remote-side agents, a campaign's process runs every population's agent
  host, runners, tool bridges and task tools, on one event loop
  ([Remote-side agents](remote-agents.md#scale)). Several campaigns spread that work over several
  processes, on several nodes. AUTONMI has not tested millions of agents through one campaign's
  process, nor Dragon's start-up and global services over hundreds of nodes.
- **Scheduling.** If each group is submitted as a job of its own, the smaller jobs may start sooner on
  a busy machine than one large job, as the scheduler can fit them piece by piece. Groups within one
  allocation start together.
- **Independent work.** Each runtime runs its own script, with its own settings, model, store, checks
  and run directory. Separate experiments can share one allocation without sharing a run.
- **Debugging.** A failure in a run of a few nodes is easier to reproduce and study than one in a run
  of hundreds.

What several runtimes cost:

- Without the summary across runtimes, nothing sums the runs: each campaign writes its own
  `summary.json`, and you add them up yourself.
- Agents of one campaign do not call agents of another, and share no store.
- Each runtime needs its own pipelines (remote-side), or its own model servers or share of them
  (local-side).

## The choice and its default

The recommended design makes the deployment a choice of the run, with a sensible default:

- **A setting for the group size**, from the whole allocation (N = 1) to one node (N = the number of
  nodes).
- **The default:** one runtime up to a size measured to work well, and groups of that size beyond it.
  The size is not measured yet.
- **One summary across runtimes**, so that a run of N runtimes reads as one run.

To set the default size, measure:

- the runtime's start time against the number of nodes;
- the load on a campaign's process, in turns and tool calls per second;
- how often nodes fail, per node-hour, on the machines AUTONMI runs on.

## Today: one runtime per node

![Today: a single-node Dragon runtime on each node, each with its own campaign, pipelines and tool bridges](../images/deployment-today.svg)

Today remote-side agents run at one end of the design only: N = the number of nodes. A campaign of
remote-side agents runs under the Dragon launcher on one node (`dragon -s`), with the runtime
`"local"` ([Turn it on](remote-agents.md#turn-it-on)). On a job of several nodes, each node runs its
own runtime and its own campaign, with its own Batch runtime, pipelines, tool bridges and run
directory. To scale, add nodes. Nothing sums the runs. The
[Dragon guide](../guides/dragon.md#one-runtime-on-each-node) shows how to start a single-node runtime
on each node of a Slurm job, with the example mini-app, whose agents are local-side. For remote-side
agents, start your own script the same way, once per node.

Two things keep runtimes over several nodes from being a way to run remote-side agents yet:

- **One queue for every host.** AUTONMI builds each pipeline's agent options with
  `inference_queues=dict.fromkeys(hosts, queue)`: every host of the Batch runtime gets the pipeline's
  one input queue (`src/autonmi/remote.py`, `AgentService._start_dragon`). By default
  (`HardwareConfig(num_nodes=-1)`) Dragon spreads a pipeline over every node of the runtime, and its
  instance on any node may take a call from that queue. With one host per runtime, the calls stay on
  the agents' node. With several hosts, they leave it.
- **Tool bridges on loopback.** `RemoteAgents.bridge_host` defaults to `127.0.0.1`, which only the
  campaign's own node reaches. When the Batch runtime has more than one host and the agents have
  tools, a population refuses a loopback `bridge_host` (`ValueError`), as agents on the other nodes
  could not reach it.

Remote-side agents have not yet run in one runtime across nodes.

## The roadmap: AUTONMI 0.3.0

Steps 1 to 4 make runtimes over several nodes work for remote-side agents; steps 5 to 7 make the
deployment a choice of the run.

1. start one pipeline per host, each with its own input queue;
2. map each host to its own pipeline's queue in `inference_queues`;
3. put the tool bridges on an address every node of the runtime reaches;
4. test on two nodes or more, on both engines, against one runtime per node;
5. add the group size as a setting of the run;
6. launch one runtime per group (today a job script starts one per node); several runtimes over
   several nodes each, in one allocation, have not been tested;
7. add a summary across runtimes.

The measurements that set the default size come after steps 1 to 4, which they need, and 0.3.0 does
not wait for them. In 0.3.0 the default group size will be one node, what runs today, until the
measurements set it.

## Both engines

Both remote-side engines follow the same deployment, today and in the design:

- `engine="dragon"`: RHAPSODY's `DragonAgentBackend`.
- `engine="dragon-batch"`: RHAPSODY's `DragonBatchAgentBackend`, on Dragon's agent batch API.

The campaign starts the same Batch runtime and pipelines for both, and gives both the same agent
options, `inference_queues` included. The engines differ in how they start, run and stop the agents
and in what their turns report ([Remote-side agents](remote-agents.md#what-it-needs)), not in where
the agents, the pipelines and the tool bridges run.

## Local-side agents

Local-side agents make their model calls through each population's fleet, to model servers outside
Dragon. Their campaign already runs in one runtime across nodes (`runtime="dragon"`): its populations
are placed over the nodes, each a Dragon process of its own, and its store has managers on every node
([Placement](placement.md)). The model servers are not placed: every population sends to every server
its endpoints file lists, so with the servers of every node in that file, most model calls cross the
network. In the runs measured in the [Dragon guide](../guides/dragon.md#one-runtime-on-each-node), a
single-node runtime on each node kept a single node's rate of model calls on 8 and on 32 nodes, and
one runtime across 2 to 8 nodes made fewer calls per second than one node alone. AUTONMI does not keep
a node's model calls on that node's servers within one runtime.

| Deployment | Local-side agents | Remote-side agents |
|---|---|---|
| One runtime over the allocation (N = 1) | runs today | AUTONMI 0.3.0 |
| One runtime per group of nodes | not tested | AUTONMI 0.3.0 |
| One runtime per node (N = the number of nodes) | runs today | runs today |
| A summary across runtimes | AUTONMI 0.3.0 | AUTONMI 0.3.0 |

## Flowgentic's part

Two things decide how an agent runs: what runs its loop (its model calls, tool calls, suspensions
and retries), and which runtime or process hosts it. AUTONMI runs its local-side agents on
[Flowgentic](https://github.com/stride-research/flowgentic/blob/main/docs/architecture.md), and drives its remote-side agents, Dragon's agents, through
Flowgentic's `flowgentic.remote`.

For each population, AUTONMI makes Flowgentic's clients and passes them in:

- **The model servers** (local-side agents only). Flowgentic's fleet (`flowgentic.fleet.Fleet`)
  sends an agent's model calls to model server replicas: it keeps each agent on one replica, admits
  calls under each replica's caps, and, with a `Recovery`, waits out a replica that goes away.
- **The tools.** Flowgentic's tool runtime (`ToolRuntime`) runs task tools as tasks of the
  population's AsyncFlow engine, and calls MCP tools through the
  [tool service](https://github.com/stride-research/flowgentic/blob/main/docs/features/tool-service.md), which calls them for many agent processes.
- **State.** A key-value store, in memory or on RaDEX, keeps a suspended agent's state.

So the same local-side agent code runs on a laptop and on an allocation under Dragon.

- **Local-side agents.** Flowgentic's agent host (`AgentHost`) runs a population's agents in its
  process, each through a runner: Flowgentic's `LoopRunner` for a tool-calling agent, AUTONMI's own
  for a scripted one. Under Dragon (`runtime="dragon"`), AUTONMI places those processes over the
  nodes, and Dragon runs each on its node ([Placement](placement.md)). The model servers run outside
  Dragon today.
- **Remote-side agents**, through [`flowgentic.remote`](https://github.com/stride-research/flowgentic/blob/main/docs/features/remote-agents.md),
  experimental in Flowgentic and in AUTONMI. Dragon's agents make each turn's model calls and tool
  calls, and keep the agent's conversation while it lives. Flowgentic's `RemoteRunner` starts and
  stops each agent and sends its turns through RHAPSODY's agent contract; its `ToolBridge` serves the
  population's tools to the agents over MCP, from the campaign's process.

What Flowgentic brings to 1 to N runtimes:

- **Model servers shared by several runtimes.** For local-side agents,
  `Fleet(process=(index, processes))` splits each replica's caps exactly among agent processes,
  which agree on their parts without talking to each other
  ([Many agent processes](https://github.com/stride-research/flowgentic/blob/main/docs/features/fleet.md#many-agent-processes)). With the processes
  numbered across every runtime, and each given the same replicas in the same order, several
  runtimes could share the same model servers within their caps. AUTONMI does not use this yet: it
  gives each population a share of the caps within one campaign
  ([The model fleet](services.md#the-model-fleet)).
- **Records that outlive a runtime.** Flowgentic's `Campaign` (`flowgentic.campaign`, on
  Flowgentic's main, in no release yet) keeps a durable record of a campaign's agents
  ([Campaigns](https://github.com/stride-research/flowgentic/blob/main/docs/features/campaigns.md)). In a store that outlives the allocation, a `FileStore`
  or Flowgentic's store service, the record outlives the run; AUTONMI's stores today live inside
  it. One process holds a Flowgentic campaign at a time: while its lease is live, another is
  refused. So each runtime would hold a campaign of its own. The campaigns could share one store,
  each under its own name, for a summary across runtimes to read. AUTONMI's campaigns do not use
  Flowgentic's `Campaign` yet, and several runtimes writing one store has not been tested.

An idea, not planned: the fleet calls each model server through a transport
(`flowgentic.fleet.Transport`). A transport over Dragon's inference queues could let local-side
agents call Dragon's inference pipelines without HTTP.

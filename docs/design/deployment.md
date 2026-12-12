# Deployment on Dragon

How an AUTONMI run maps onto Dragon runtimes, in the design. [Status and roadmap](status.md) says
what runs today and what comes in AUTONMI 0.3.0.

A run is a *campaign*: one script's process, the agents it splits into *populations* (groups of
agents run together), and one run directory. Its agents are local-side or remote-side
([A continuum of agents](principles.md#a-continuum-of-agents)):

- [Local-side agents](../concepts/populations.md) run their loop in AUTONMI's populations (under
  Dragon, each a Dragon process) and call OpenAI-compatible model servers.
- [Remote-side agents](../concepts/remote-agents.md) run as Dragon's agents (`dragon.ai.agent.batch`),
  in a Dragon Batch runtime, and call vLLM inference pipelines that Dragon runs. (For tests, the
  engine can also be a factory's, such as RHAPSODY's echo engine.)

In the design, a deployment is a set of N Dragon runtimes, each over a *partition* (a group of
nodes), each running one campaign. N is chosen per run, from 1, one runtime over the whole
allocation, to the number of nodes, one runtime per node. Coupling decides it: one runtime where
agents are tightly coupled across the allocation, partitions where they are not.

## Partitions sized by coupling

AUTONMI's design assumes that at scale most workflows are loosely coupled. An agent works with its
own node's model and simulations; only steering and results cross between partitions. So partitions
are the default at scale, even within one job:

- **Failures stay local.** On hundreds of nodes for hours, losing a node or a runtime service is to
  be expected. If such a loss ends a Dragon runtime, it ends the whole run when one runtime spans the
  allocation, and one partition when each has its own. Whether a runtime survives losing a node is
  not something AUTONMI has tested. A partition that ends could start again and resume from the
  campaign's records, while the others go on. AUTONMI cannot resume a population yet
  ([Failures](../concepts/failures.md#a-population-that-fails)).
- **The control plane is sharded.** Each runtime's central services, and each campaign's process,
  handle a share of the machine's agents instead of all of them. For remote-side agents, a campaign's
  process runs every population's runners and tool bridges on one event loop, and their task tools
  beside it, so every agent's tool calls go through it
  ([Remote-side agents](../concepts/remote-agents.md#scale)). Over several nodes, that process becomes
  a point of contention once model calls stay on their node. AUTONMI has not measured how a Dragon
  runtime's own services scale to hundreds of nodes, nor millions of agents through one campaign's
  process.
- **What you test is what you run.** A partition validated on a few nodes scales by replication. One
  runtime over the whole machine is first tested at its full size.
- **Locality is the default.** A partition whose agents call their own nodes' models keeps a node's
  rate of model calls. In the runs measured in the
  [Dragon guide](../guides/dragon.md#one-runtime-on-each-node), local-side agents in one runtime
  across 2 to 8 nodes made fewer model calls per second than one node alone. Each agent's calls went
  to one server picked by a hash of its id, from the servers of every node, so most crossed the
  network. A single-node runtime on each node, with its own node's servers, kept a single node's rate
  on 8 and on 32 nodes. These runs measure that layout, in which most model calls and the tool
  services' traffic crossed nodes; they do not isolate a cost of Dragon across nodes. Within one
  runtime, keeping calls on their node takes work: a queue per host for remote-side agents
  (AUTONMI 0.3.0), and, for local-side agents, a fleet of each node's own servers, which AUTONMI does
  not build yet.
- **Partitions can differ:** in models, in vLLM or Dragon settings, in size and in lifetime.
- **Beyond one job,** each piece needs a runtime of its own anyway: work at several facilities,
  allocations over time, and independent experiments that share an allocation.

### When one runtime fits

One runtime over the whole allocation (N = 1) is a first-class deployment, the right one when agents
are tightly coupled across it:

- **Agents that call each other.** Calls between agents stay within a campaign
  ([Calls between agents](../concepts/calls.md)), so agents that must reach any other agent need one
  campaign, and so one runtime. Calls are local-side only today.
- **Shared state.** A campaign has one store; agents in different runtimes share no store.
- **Steering from global results.** An application that decides its next steps from the results of
  every agent sees them all within one campaign, or, across partitions, only through a summary.
- **Mixed resources.** A run that needs nodes of different kinds, such as GPU nodes for the models
  and CPU nodes for simulations, uses them together within one runtime only for the work that
  runtime places: populations, simulations and remote-side pipelines. Partitions do not share
  nodes. Local-side agents' model servers run in a job of their own, outside any runtime. AUTONMI does not place work by kind of node yet ([Placement](../concepts/placement.md)).
- **One view of the run.** One campaign has one store, one set of checks and one `summary.json`.

### What partitions cost

- Without a summary across runtimes, nothing sums the runs: each campaign writes its own
  `summary.json`, and you add them up yourself.
- Agents of one campaign do not call agents of another, and share no store.
- Each runtime needs its own pipelines (remote-side), or its own model servers or a share of them
  (local-side).

## An example: a self-driving materials campaign

!!! note "Illustrative"
    This example shows how the principles combine. Parts of it do not exist yet: in-situ swarms of
    agents, model servers that Dragon places for local-side agents, remote-side runtimes over many
    nodes, one workflow with agents of several kinds, a steering agent that works across runtimes,
    and resuming a partition.

![An example deployment: one allocation with screening partitions, each a Dragon runtime, and one runtime per MD run with its in-situ swarm, all under a steering agent that reads the results across runtimes](../images/deployment-example.svg)

A campaign searches for new materials. Its agents are of three kinds, each placed by its coupling:

- **A steering agent** reads the results across runtimes and decides which families of materials to
  explore next, so the application's graph changes at run time. It runs in AUTONMI, above every
  partition.
- **Screening populations,** thousands of agents a node. Each agent proposes a candidate, runs a
  relaxation as a task, suspends while it runs, and resumes with the result. Its pick is checked
  before it becomes an expensive MD run. Local-side agents: Flowgentic runs their loop, and Dragon
  hosts their processes. One runtime per partition of, say, 16 nodes: the agents need only their
  partition's models and simulations, so a lost node costs one partition.
- **In-situ swarms.** Beside each long MD run, a small group of agents reads the simulation's output
  in memory and coordinates over low-latency messages to decide when to stop or branch it. Dragon's
  agents: their loop and their host are Dragon's. AUTONMI starts and stops each swarm as a population
  and records its verdict. The coupling is tight, so the MD run and its swarm share one runtime, sized
  to the run and living as long as it.

One workflow, several runtimes, each sized by its coupling. Work at other facilities, or in later
allocations, adds more runtimes of the same kinds.

## Choosing N, and the default

The design makes the deployment a choice of the run, with a default:

- **A setting for the partition size**, from the whole allocation (N = 1) to one node (N = the
  number of nodes).
- **The default:** one runtime up to a size measured to work well, and partitions of that size
  beyond it. The size is not measured yet ([Measurements](status.md#measurements)).
- **One summary across runtimes**, so that a run of N runtimes reads as one run.

## Inside a runtime over several nodes

![Inside the design: the allocation split into partitions, one Dragon runtime and one campaign per partition, a pipeline on each host, and one summary across the runtimes](../images/deployment-design.svg)

For remote-side agents, this is the plan for AUTONMI 0.3.0 ([Status and roadmap](status.md)). Today
one runtime over several nodes runs with settings only, with one queue per pipeline for every host,
and with limits
([Status and roadmap](status.md#remote-side-agents-one-runtime-over-several-nodes)):

- **The campaign** keeps the runtime `"local"` and runs under the Dragon launcher across the
  partition's nodes. Its process runs on one node of the partition.
- **The Batch runtime** that runs Dragon's agents spans every host of the partition
  (`RemoteAgents.batch`).
- **A pipeline on each host, with its own queue.** Each `Pipeline` the campaign names gets one
  inference pipeline per host, on that host's GPUs, each with its own input queue.
- **Each host's agents call their own host's pipeline.** Dragon's agent options take one inference
  queue per host (`inference_queues`, a dict from host to queue). AUTONMI will give each host the
  queue of the pipeline on that host, so that an agent's model calls stay on its node.
- **The tool bridges listen on an address every node of the partition reaches.** Each population
  with tools serves them with Flowgentic's tool bridge, in the campaign's process. The bridge serves
  plain HTTP with a bearer token, so the address must be on a network only the runtime's nodes reach
  ([Remote-side agents](../concepts/remote-agents.md#what-it-does-not-run)).
- **Task tools stay on the campaign's node.** A remote-side population runs its task tools, such as
  simulations, on RHAPSODY's Concurrent backend, from the campaign's process, on its node. Spreading
  them over the partition is not part of this plan.

Turns, from the campaign's process to the agents, and tool calls, back to it, cross the network for
agents on the partition's other nodes. Model calls do not. Every agent's tool calls reach the
campaign's one process, which can then set the pace of a partition: the measurements of the load on
it ([Measurements](status.md#measurements)) bound the partition's size. Nothing crosses from one
partition to another.

Both remote-side engines, `engine="dragon"` (RHAPSODY's `DragonAgentBackend`) and
`engine="dragon-batch"` (RHAPSODY's `DragonBatchAgentBackend`, on Dragon's agent batch API), follow
this deployment: the campaign starts the same Batch runtime and pipelines for both, and gives both
the same agent options, `inference_queues` included.

Local-side agents already run in one runtime across nodes (`runtime="dragon"`). AUTONMI places their
populations over the nodes, each a Dragon process of its own, and the store has managers on every
node ([Placement](../concepts/placement.md)). The model servers are not placed: every population
sends to every server its endpoints file lists.

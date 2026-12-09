# Deployment on Dragon

How an AUTONMI run maps onto Dragon runtimes: the target, what runs today, and when several runtimes
are the right choice.

A run is a *campaign*: one script's process, the agents it splits into *populations* (groups of
agents run together), and one run directory. Agents are of two kinds:

- [Remote-side agents](remote-agents.md) run as Dragon's agents (`dragon.ai.agent.batch`), in a
  Dragon Batch runtime, and make their model calls to vLLM inference pipelines that Dragon runs.
- [Local-side agents](populations.md), the default, run in AUTONMI's population processes and call
  OpenAI-compatible model servers outside Dragon.

The target is **one Dragon runtime across the whole allocation**. Today, remote-side agents run with
**one single-node runtime on each node**, each running a campaign of its own. One runtime across the
allocation is on the roadmap for AUTONMI 0.3.0. After it, runs with 1 to N runtimes all remain valid:
one runtime for the allocation is the deployment to aim for, and a runtime per node, or per group of
nodes, is a choice a run can make. The page is mostly about remote-side agents;
[local-side agents](#local-side-agents) are at the end.

## The target: one runtime across the allocation

![The target: one Dragon runtime across the allocation, a pipeline on each host, and tool bridges every node reaches](../images/deployment-target.svg)

One Dragon runtime spans every node of the job, and one campaign runs in it:

- **The campaign** keeps the runtime `"local"` and runs under the Dragon launcher across the
  allocation, as a remote-side campaign does today on one node. Its process runs on one node.
- **The Batch runtime** that runs Dragon's agents spans every host (`RemoteAgents.batch`).
- **A pipeline on each host, with its own queue.** Each `Pipeline` the campaign names has one
  inference pipeline per host, on that host's GPUs, each with its own input queue.
- **Each host's agents call their own host's pipeline.** Dragon's agent options take one inference
  queue per host (`inference_queues`, a dict from host to queue). AUTONMI gives each host the queue
  of the pipeline on that host, so an agent's model calls stay on the node it runs on.
- **The tool bridges listen on an address every node reaches.** Each population with tools serves
  them with Flowgentic's tool bridge, in the campaign's process. Agents on other nodes reach it over
  the network. The bridge serves plain HTTP with a bearer token, so the address must be on a network
  only the runtime's nodes reach ([Remote-side agents](remote-agents.md#what-it-does-not-run)).

Turns, from the campaign's process to the agents, and tool calls, back to it, cross the network for
agents on the other nodes. Model calls do not.

This is the deployment Dragon's agent batch API is designed for. The work for AUTONMI 0.3.0:

1. start one pipeline per host, each with its own input queue;
2. map each host to its own pipeline's queue in `inference_queues`;
3. put the tool bridges on an address every node reaches;
4. test on two nodes or more, on both engines, against one runtime per node.

## Today: one runtime per node

![Today: a single-node Dragon runtime on each node, each with its own campaign, pipelines and tool bridges](../images/deployment-today.svg)

A campaign of remote-side agents runs under the Dragon launcher on one node (`dragon -s`), with the
runtime `"local"` ([Turn it on](remote-agents.md#turn-it-on)). On a job of several nodes, each node
runs its own runtime and its own campaign, with its own Batch runtime, pipelines, tool bridges and run
directory. To scale, add nodes. The
[Dragon guide](../guides/dragon.md#one-runtime-on-each-node) shows how to start a single-node runtime
on each node of a Slurm job, with the example mini-app, whose agents are local-side. For remote-side
agents, start your own script the same way, once per node.

Two things make one runtime across nodes not yet the way to run remote-side agents:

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

## One to N runtimes

One runtime across the allocation is the target. Several runtimes, one per node or one per group of
nodes, each with its own campaign, stay a valid way to run, for reasons that hold after 0.3.0 too:

- **Failure isolation.** A campaign's populations run as one: when one population fails, the
  campaign cancels the others and the run fails ([Failures](failures.md#a-population-that-fails)).
  With a runtime per node, a failure ends that node's campaign only. Started as the Dragon guide
  shows (`srun --kill-on-bad-exit=0`), the other nodes' campaigns run on.
- **Independent campaigns.** Each runtime runs its own script, with its own settings, store, checks
  and run directory. Separate experiments can share one allocation without sharing a run.
- **Less work for one process.** For remote-side agents, a campaign's process runs every
  population's agent host, runners and tool bridges, on one event loop
  ([Remote-side agents](remote-agents.md#scale)). Several campaigns spread that work over several
  processes, on several nodes.

What several runtimes cost:

- Nothing sums the runs: each campaign writes its own `summary.json`, and you add them up yourself.
- Agents of one campaign do not call agents of another.
- Each runtime needs its own pipelines (remote-side), or its own model servers or share of them
  (local-side).

A runtime per group of nodes is the same choice at a coarser grain: each group runs one campaign, in
one runtime across its nodes. For remote-side agents it needs the 0.3.0 work, as one runtime across
nodes does.

| Deployment | Local-side agents | Remote-side agents |
|---|---|---|
| One runtime across the allocation | runs today | AUTONMI 0.3.0 |
| One runtime per node | runs today | runs today |
| One runtime per group of nodes | not tested | AUTONMI 0.3.0 |

## Both engines

Both remote-side engines follow the same deployment, today and in the target:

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

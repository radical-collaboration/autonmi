# Principles

AUTONMI runs populations of agents beside HPC simulations. Four principles shape its design: it is
built from building blocks; it separates what runs an agent's loop from what hosts the agent; it
treats the kinds of agents as points on one continuum; and it sizes each deployment by how tightly
the agents are coupled.

## Building blocks

AUTONMI is assembled from building blocks, each with one capability and one interface:

- AsyncFlow runs graphs of tasks.
- Flowgentic runs agents, with their clients to model servers, tools and stores.
- RHAPSODY runs tasks and agents on execution and agent backends.
- Dragon is the runtime across nodes: processes, queues, placement, a distributed dictionary,
  inference pipelines and agents.
- RaDEX keeps the state that agents and simulations share.
- vLLM serves the models.

AUTONMI composes them into a campaign, and adds what none of them has alone: populations of agents,
their placement on nodes and GPUs, the run's records and its checks. Some blocks are seams: another
tool with the same interface can take their place, today or after some work. [Building blocks](building-blocks.md) describes each one, the interface
AUTONMI uses, and which blocks another tool can replace.

## Control and ownership

Two questions about an agent have different answers:

- **Control:** what runs the agent's loop. When it calls the model, which server, and under what
  limits; which tool it calls and where that runs; when it suspends, resumes or retries; whether its
  output is accepted.
- **Ownership:** which runtime or process hosts the agent, its state, and the resources it calls.

Control needs to know the application: its graph, and how the graph changes at run time. Ownership
needs to know the resources. So the design places control near the application (AUTONMI, Flowgentic,
AsyncFlow) and ownership near the resources (Dragon, RaDEX, the model servers). A layer does
control, ownership, or both, and the layers meet at an interface.

A layer near the application can act on what it knows of the workflow:

- suspend an agent while its simulation runs, and resume it with the result
  ([Agent definitions](../concepts/agents.md));
- admit model calls under each server's limits, keep an agent's calls on one server so that its
  cache is reused, and wait out a server that goes away (Flowgentic's fleet,
  [Services](../concepts/services.md#the-model-fleet));
- run tools as tasks of the population's engine, placed on the population's node and GPUs
  ([Placement](../concepts/placement.md));
- count each agent's model calls and tokens, and trace it ([Telemetry and checks](../concepts/telemetry.md)).

RHAPSODY draws the same line for tasks. Its `DragonExecutionBackend` hands tasks to Dragon's Batch
layer, which decides how they run. Its `DragonNativeExecutionBackend` drives Dragon's processes,
placement policies and queues directly: RHAPSODY decides where each task runs, and Dragon runs it.

## A continuum of agents

Control and ownership can sit in different layers or in the same one. Each kind of agent AUTONMI runs
is a point on that continuum:

![The continuum of agents: for each kind, what runs its loop and what hosts it, with AUTONMI keeping every agent's lifecycle and place in the campaign](../images/continuum.svg)

| Agents | What runs the loop | What hosts the agent | Status |
|---|---|---|---|
| [Local-side](../concepts/populations.md), local runtime | Flowgentic, in the population | AUTONMI's process (threads) | runs today, for development and tests |
| [Local-side](../concepts/populations.md), under Dragon | Flowgentic, in the population | a Dragon process, on the node AUTONMI picks | runs today |
| [Remote-side](../concepts/remote-agents.md) | Dragon's agents (`dragon.ai.agent.batch`) | a Dragon Batch runtime | experimental |

At every point, AUTONMI keeps the agents' lifecycle and their place in the campaign: it starts and
stops them through Flowgentic's agent host, records each one, and checks the run. Each point suits
different work. Local-side agents bring the application's own loop, tools and limits, as above.
Dragon's agents keep their loop beside the resources:

- each agent's options take one inference queue per host (`inference_queues`), so that its model
  calls can stay on its node;
- the agents run in Dragon's Batch runtime, on the same nodes as Dragon's inference pipelines, which
  can suit agents coupled tightly to each other and to data in Dragon's memory.

In the design, one workflow can have agents at several points.
Today a campaign's populations are all of one kind.

## Coupling decides the deployment

Because AUTONMI keeps every agent's lifecycle and place in the campaign, the number of Dragon
runtimes is a choice of the deployment, and coupling makes it. Where agents are tightly coupled
across the allocation, one runtime is the right unit. AUTONMI's design assumes that at scale most workflows are loosely coupled: an agent works with
its own node's model and simulations, and only steering and results cross between nodes. So
partitions, each a runtime of its own, are the default at scale, even within one job.
[Deployment on Dragon](deployment.md) develops this, and [Status and roadmap](status.md) says what
runs today.

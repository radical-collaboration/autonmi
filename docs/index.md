# AUTONMI

AUTONMI runs populations of agents as nodes of an AsyncFlow application's graph, at HPC scale. An
application gives an agent definition: how its agents decide, their tools, their stub model and
their checks. AUTONMI splits the agents into populations. Each population runs its agents on
Flowgentic's agent host, with an AsyncFlow engine of its own for their simulations. The populations
share the model servers and the store that holds the agents' state. Every simulation is an AsyncFlow task. A run in a workflow
mini-app checks itself across Flowgentic's telemetry, the application's records and, when it samples
them, the model servers' counters.

| Layer | What it does for AUTONMI |
|---|---|
| [AsyncFlow](https://github.com/radical-cybertools/radical.asyncflow) | The application's graph: each population is a node; its simulations are tasks of its own engine |
| [Flowgentic](https://github.com/stride-research/flowgentic) | The agent host and loop, task and MCP tools, the fleet client for model servers, the OpenTelemetry records |
| [RHAPSODY](https://github.com/radical-cybertools/rhapsody) | The engines' backends: a thread or process pool locally, a native Dragon backend on HPC |
| RaDEX | The agents' state and the simulations' results, in Dragon's distributed dictionary |
| [Dragon](https://github.com/DragonHPC/dragon) | The runtime on one node or several: processes, queues, placement on nodes and GPUs |
| [Workflow Mini-Apps](https://github.com/radical-cybertools/workflow-mini-apps) | `MiniApp`: assembles and verifies a run of many engines |

## Where AUTONMI sits

![Where AUTONMI sits: the systems it runs on, and the seams where another tool fits](images/stack.svg)

--8<-- "README.md:stack"

## Architecture

![AUTONMI's architecture: its components by module, and the interfaces at its edge](images/architecture.svg)

--8<-- "README.md:architecture"

How a campaign runs, step by step and process by process, is the third diagram, in
[The mini-app](concepts/miniapp.md#how-a-campaign-runs).

## Status

Experimental: the API will change.

- **Tested:** locally on Linux (CI) and macOS; under Dragon 0.15 on one node; across three nodes with
  simulations on CPUs (3,000 agents in 6 populations); with simulations on GPUs on one node, and on two
  nodes with one GPU each. The multi-node and GPU runs date from 24 Nov 2026. Calls between agents:
  under Dragon on one node and across two (8,192 agents in 16 populations, 32,768 calls), on 1 Dec 2026.
  A single-node runtime on each node of a job, with a model server on each GPU: on up to 32 nodes of 8
  GPUs (2,539,520 agents), on 7 Dec 2026 ([One runtime on each node](guides/dragon.md#one-runtime-on-each-node)).
- **Dependencies:** every one is on PyPI: Flowgentic, AsyncFlow, RHAPSODY and Workflow Mini-Apps.
  [Getting started](getting-started.md) lists the versions AUTONMI is tested with. Runs under Dragon
  also need Dragon, from PyPI or your site's build, and RaDEX, from its source. Across nodes,
  populations with CPU workers need RHAPSODY 0.8.0, whose native Dragon backend has `hosts=`.
- **Experimental:** [calls between agents](concepts/calls.md) and
  [remote-side agents](concepts/remote-agents.md), opt-in and outside the stability promise. Both need
  pieces that are not on PyPI and install from git: calls need a2a-hpc, whose repository needs access;
  remote-side agents need commits of RHAPSODY and Flowgentic, and a Dragon build with Dragon's agents,
  and run on one node for now. [Getting started](getting-started.md#experimental-calls-and-remote-side-agents)
  says how to install them.

## What it is not

- Not a model server. The model servers are OpenAI-compatible HTTP servers, such as vLLM, in a job
  of their own.
- Not an agent framework or a workflow system. Agents run on Flowgentic; the graph is AsyncFlow's.
- Not yet for agents that talk at length. A campaign's agents can call each other, for short calls one
  level deep ([Calls between agents](concepts/calls.md)); long calls, and agents at several sites, come
  later.
- Not able to recover a population yet. A population that fails ends the run.

## Where to go next

- [Getting started](getting-started.md): install the two environments and run a campaign on a laptop.
- [The mini-app](concepts/miniapp.md) and [agent definitions](concepts/agents.md): the two things an
  application writes.
- [Write an application](guides/write-an-application.md), checked with the conformance kit.
- [Run under Dragon](guides/dragon.md), on one node and across nodes.

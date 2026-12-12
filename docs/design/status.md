# Status and roadmap

What of the [deployment design](deployment.md) runs today, what AUTONMI 0.3.0 adds, and what remains
to measure.

## What runs today

| Deployment | Local-side agents | Remote-side agents |
|---|---|---|
| One runtime over the allocation (N = 1) | runs today | settings only, with limits; AUTONMI 0.3.0 |
| One runtime per partition of several nodes | not tested | settings only, with limits; AUTONMI 0.3.0 |
| One runtime per node (N = the number of nodes) | runs today | runs today |
| A summary across runtimes | AUTONMI 0.3.0 | AUTONMI 0.3.0 |

Local-side agents run in one runtime across nodes (`runtime="dragon"`), or in a single-node runtime
on each node. The [Dragon guide](../guides/dragon.md) shows both, with measurements.

## Remote-side agents: one runtime per node

![Today: a single-node Dragon runtime on each node, each with its own campaign, pipelines and tool bridges](../images/deployment-today.svg)

The tested way to run remote-side agents at scale is one end of the design: N = the number of
nodes. A campaign of remote-side agents runs under the Dragon launcher on one node (`dragon -s`),
with the runtime `"local"` ([Turn it on](../concepts/remote-agents.md#turn-it-on)). On a job of
several nodes, each node runs its own runtime and its own campaign, with its own Batch runtime,
pipelines, tool bridges and run directory. To scale, add nodes. Nothing sums the runs. The
[Dragon guide](../guides/dragon.md#one-runtime-on-each-node) shows how to start a single-node runtime
on each node of a Slurm job, with the example mini-app, whose agents are local-side. For remote-side
agents, start your own script the same way, once per node.

## Remote-side agents: one runtime over several nodes

A campaign of remote-side agents also runs under the Dragon launcher over several nodes, in one
runtime, with settings only ([Scale](../concepts/remote-agents.md#scale)). It was tested with
`engine="dragon-batch"`. `batch` with `num_nodes` spreads the Batch runtime, and so the agents, over
the nodes. The model calls go either to one pipeline over the nodes (its `hardware` with `num_nodes`)
or to one pipeline per node (each with `num_nodes` 1 and its own `node_offset`, and each population
naming one). With tools, `bridge_host` is the campaign's node's address on a network the other nodes
reach, which the script sets once it runs.

It runs, with limits that keep it from being the way to run at scale yet:

- **One queue for every host.** AUTONMI builds each pipeline's agent options with
  `inference_queues=dict.fromkeys(hosts, queue)`: every host of the Batch runtime gets the pipeline's
  one input queue (`src/autonmi/remote.py`, `AgentService._start_dragon`), made in the campaign's
  process. With one pipeline over the nodes, all the agents share that queue, and the campaign's node
  serves most of the calls, so the rate of model calls per node falls as nodes are added.
- **A pipeline per node, and the campaign's node.** One pipeline per node spreads the calls evenly
  over the nodes on 4 nodes, though an agent's calls still go to its population's pipeline, on
  whatever node it runs, and every queue is still made in the campaign's process. On 8 nodes it
  stalled: Dragon's TCP transport on the campaign's node stopped, and no call was served after that.
  This is under study with the Dragon team.
- **Shutdown.** After runs with one pipeline on several nodes, Dragon's runtime can hang as it shuts
  down, after the campaign has written its results.
- **Tool calls through one process.** Every population's tool bridge runs in the campaign's process,
  so every agent's tool calls, from every node, go through it. Once model calls stay on their node,
  that process becomes a point of contention.
- **Tool bridges on loopback.** `RemoteAgents.bridge_host` defaults to `127.0.0.1`, which only the
  campaign's own node reaches. When the Batch runtime has more than one host and the agents have
  tools, a population refuses a loopback `bridge_host` (`ValueError`). AUTONMI does not pick an
  address the other nodes reach: the script does.

## The roadmap: AUTONMI 0.3.0

Steps 1 to 4 make runtimes over several nodes work at scale for remote-side agents; steps 5 to 7
make the deployment a choice of the run.

1. start one pipeline per host, each with its own input queue (today by settings, with
   `node_offset`), and start the pipelines together, not one after another;
2. map each host to its own pipeline's queue in `inference_queues`, with each queue made on its
   pipeline's node, so that model calls stay on their node;
3. put the tool bridges on an address every node of the runtime reaches, which AUTONMI picks;
4. test on two nodes or more, on both engines, against one runtime per node, past the stall on 8
   nodes;
5. add the partition size as a setting of the run;
6. launch one runtime per partition (today a job script starts one per node); several runtimes over
   several nodes each, in one allocation, have not been tested;
7. add a summary across runtimes.

The measurements that set the default size come after steps 1 to 4, which they need, and 0.3.0 does
not wait for them. Until they set the default size, remote-side agents keep one node per partition
by default, and local-side agents one runtime across the allocation, as today.

## Measurements

To set the default partition size, and to compare the kinds of agents:

- a runtime's start time against its number of nodes;
- the load on a campaign's process, in turns and tool calls per second;
- how often nodes fail, per node-hour, on the machines AUTONMI runs on;
- the same workload with local-side and with remote-side agents, on the same nodes.

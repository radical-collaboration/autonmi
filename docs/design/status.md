# Status and roadmap

What of the [deployment design](deployment.md) runs today, what AUTONMI 0.3.0 adds, and what remains
to measure.

## What runs today

| Deployment | Local-side agents | Remote-side agents |
|---|---|---|
| One runtime over the allocation (N = 1) | runs today | AUTONMI 0.3.0 |
| One runtime per partition of several nodes | not tested | AUTONMI 0.3.0 |
| One runtime per node (N = the number of nodes) | runs today | runs today |
| A summary across runtimes | AUTONMI 0.3.0 | AUTONMI 0.3.0 |

Local-side agents run in one runtime across nodes (`runtime="dragon"`), or in a single-node runtime
on each node. The [Dragon guide](../guides/dragon.md) shows both, with measurements.

## Remote-side agents: one runtime per node

![Today: a single-node Dragon runtime on each node, each with its own campaign, pipelines and tool bridges](../images/deployment-today.svg)

Today remote-side agents run at one end of the design only: N = the number of nodes. A campaign of
remote-side agents runs under the Dragon launcher on one node (`dragon -s`), with the runtime
`"local"` ([Turn it on](../concepts/remote-agents.md#turn-it-on)). On a job of several nodes, each
node runs its own runtime and its own campaign, with its own Batch runtime, pipelines, tool bridges
and run directory. To scale, add nodes. Nothing sums the runs. The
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

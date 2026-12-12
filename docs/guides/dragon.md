# Run under Dragon

Under Dragon each population is a Dragon process of its own, with RHAPSODY's native backend for its
simulations, the store is RaDEX, and the tool services are Dragon processes. The script asks for it
with `CampaignConfig(runtime="dragon")`; the example mini-app with `--runtime dragon`. The mini-app's
own engine must then run on RHAPSODY's native Dragon backend, which starts the populations. Dragon and
RaDEX must be installed where the run starts: see [Getting started](../getting-started.md#install).

!!! note "Not run for this page"
    The commands on this page need Dragon on a cluster's nodes, and were not run for this page. The
    same settings ran under Dragon 0.15 on 24 Nov 2026: on one node, and across two and three nodes.

## One node

Run the mini-app under `dragon -s` (one node, a single-node runtime):

```bash
python -m dragon -s examples/miniapp.py --runtime dragon --populations 2 --workers 52 \
    --model openai --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key
```

- `--workers` is each population's pool workers: give the populations the node's cores between them.
- `--model openai` calls model servers in a job of their own: see [Model servers](model-servers.md).
  Without it the stub model answers.
- The store is `CampaignConfig.store_managers` RaDEX managers (4) of `store_manager_gib` (2 GiB) each,
  with the timeout `store_timeout_s` (10 s): see [The store's timeout](#the-stores-timeout).
- `--kill-grace` is how long a population's process may take to exit after its result before RHAPSODY
  kills it (RHAPSODY's default is 2 s).

## Across nodes

Start one Dragon runtime over the job's nodes, with the cluster's workload manager, the TCP transport,
and the network the nodes reach each other on (`--network-prefix`, a regular expression of interface
names):

```bash
dragon -w slurm -t tcp --network-prefix '^(ib|eth|en|bond)\w*$' examples/miniapp.py \
    --runtime dragon --populations 6 --workers 12 --model openai --endpoints-file FLEET/endpoints ...
```

The campaign places the populations over the nodes: see [Placement](../concepts/placement.md). Before
you start:

- Populations with CPU workers need RHAPSODY's native backend with `hosts=`, from RHAPSODY 0.8.0.
  Without it the campaign refuses several nodes, unless every population is GPU-only (`workers=0`).
- The run directory and the directory you start in must be on a filesystem every node shares.
- Pick `--network-prefix` to match the fast network: a node may have several interfaces, and the
  prefix decides which one Dragon uses.
- Under Dragon, RHAPSODY's telemetry samples every node for each backend. Across nodes the populations
  leave this to the mini-app's engine (`--node-samplers auto`, the default).

## One runtime on each node

A job of many nodes can also run one single-node runtime on each node, each with a campaign of its
own, instead of one runtime across them. Remote-side agents run this way at scale today, from a script
of your own started the same way with the runtime `"local"`; one runtime over several nodes runs them
with settings only, with limits ([Remote-side agents](../concepts/remote-agents.md#scale)). This is
one end of a range, from one runtime over the whole allocation to one per node:
[Deployment on Dragon](../design/deployment.md) says when each fits. Start the mini-app under
`dragon -s` once per node, as a task of one job step, each into its own run directory:

```bash
export DRAGON_DEFAULT_SEG_SZ=8589934592  # 8 GiB, in bytes: Dragon's default memory pool
srun -N "$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" \
    --kill-on-bad-exit=0 --wait=0 bash -c 'python -m dragon -s examples/miniapp.py --runtime dragon \
    --run-dir "RUNS/$(hostname -s)" --populations 64 --agents 79360 --workers 2 \
    --model openai --endpoints-file "FLEET/$(hostname -s)/endpoints" --api-key-file FLEET/api-key'
```

- `--agents` is the application's agents in all, split over the populations: 79,360 in 64 populations
  is the 1,240 per population of the runs measured below. `--workers 2` gives the 64 populations a
  node's 128 cores between them; the default, 8 each, would make 512 workers.
- `DRAGON_DEFAULT_SEG_SZ` is the size of Dragon's default memory pool, where the campaign keeps a
  reply queue for each population. With 64 populations, set it as above: the runs measured below did.
- `--kill-on-bad-exit=0 --wait=0` keep Slurm from ending the other nodes' campaigns when one node's
  campaign ends, well or badly. They also let a runtime that does not exit run on: one that hangs
  after writing its `summary.json` holds the job until its time limit. Give the job a time limit not
  far past the run's length, and end such a runtime yourself: the scripts behind the measurements
  below ended a runtime that had not exited 3 minutes after its `summary.json` was written. See
  [When a run hangs](#when-a-run-hangs) for what holds it.
- Each campaign is a run of its own: its own store, services, checks and run directory. Agents do
  not call agents of another node's campaign, and nothing sums the runs: add up their
  `summary.json` files yourself.
- Give each campaign the model servers of its own node (an endpoints file per node), or a share of a
  fleet: a campaign sends to every server its endpoints file lists.
- Start in a directory, and with run directories, that every node shares, or collect them after.

!!! note "What was measured"
    The command above was written for this page and not run as it stands. The measurements below
    are of the same layout, started by job scripts that are not in this repository, under Dragon
    0.15 on 7 Dec 2026, on nodes of 128 cores and 8 GPUs with a model server on each GPU. The
    application was the tool-calling toy, with 1,240 agents per population.

| Layout | Nodes | Agents | Model calls per second | Per node |
|---|---|---|---|---|
| One single-node runtime (`-s`), 32 populations | 1 | 39,680 | 632 | 632 |
| One runtime across nodes (TCP), 32 populations | 2 | 39,680 | 299 | 150 |
| One runtime across nodes (TCP), 32 populations | 4 | 39,680 | 360 | 90 |
| One runtime across nodes (TCP), 32 populations | 8 | 39,680 | 417 | 52 |
| One single-node runtime, 64 populations | 1 | 79,360 | 603 | 603 |
| A single-node runtime on each node, 8 jobs | 8 | 634,880 | 5,099 | 637 |
| A single-node runtime on each node, one job | 32 | 2,539,520 | 19,804 | 619 |

- With the model servers the limit in these runs, one runtime across 2, 4 and 8 nodes made fewer
  model calls per second than one node alone. A single-node runtime on each node kept a single
  node's rate on 8 and on 32 nodes.
- In the runs of one runtime across nodes, the endpoints file listed the model servers of every node,
  as `FLEET/endpoints` does in [Across nodes](#across-nodes). Each population's fleet has one
  transport per server the file lists, and sends each agent's calls to one of them, picked by a hash
  of the agent's id: most agents called a server on another node. These rows measure that layout,
  not a limit of Dragon across nodes. Within one runtime, Dragon's agent batch API can keep each
  node's agents on that node's inference pipeline, when given a queue per host. These runs used
  local-side agents, which do not use it. Remote-side agents do, but today AUTONMI gives every host
  one queue: see [Status and roadmap](../design/status.md#remote-side-agents-one-runtime-per-node).
- One runtime across 8 nodes with 79,360 agents in 64 populations did not finish: 495 agents did.
- On one node, 64 populations ran. A run with 128 populations failed as the campaign started, with
  an error from Dragon's managed memory.
- The runs with 64 populations set `DRAGON_DEFAULT_SEG_SZ` to 8 GiB: the campaign keeps a reply
  queue for each population in Dragon's default memory pool.
- Their scripts ended a runtime that had not exited 3 minutes after its `summary.json` was written.

## The store's timeout

`CampaignConfig.store_timeout_s` (10 s) is the store's timeout, Dragon's DDict `timeout`. Dragon 0.15
gives it to every manager, and to the client that creates the store, and it bounds two things:

- **Each of a manager's sends and receives.** A manager whose reply waits on a client that stopped
  reading, as on a slow or stuck node, gives up on it after 10 s and answers its other clients. Without
  a timeout (`None`, Dragon's default) it waits forever, and every client of that manager waits with it.
- **The store's start.** Each manager waits that long for the other managers to start, and
  `start_services` that long for all of them; past it, `start_services` raises `TimeoutError`. Dragon
  has no separate bound for the start. Under Dragon 0.15 it took 0.9 to 1.2 s on one node and 1.2 to
  1.9 s on three, with 4 or 8 managers on each. A start that takes more than half of the timeout is
  logged as a warning: on a larger allocation, raise `store_timeout_s` if it does. A start that fails
  leaves the store's orchestrator, and the managers that had started, running until the Dragon runtime
  ends, which then stops them: RHAPSODY keeps no handle to them. A new start in the same runtime works
  beside them.

It does not change the clients' own timeout: Flowgentic's `RadexStore` waits 30 s for each of its
operations. The managers' 10 s are shorter, so that a manager stuck on one client frees itself before
the clients waiting behind it give up. Keep `store_timeout_s` below 30 s when you change it.

An idle store is not affected: a manager waits for its next request without a timeout. With a 2 s
timeout, a store left idle three times for 10 s, on one node and on three, kept every value and
answered at once.

## The tests under Dragon

The framework's Dragon tests start their own runtime, so run them on a node with Dragon, outside
`dragon`:

```bash
AUTONMI_DRAGON_TEST=1 python -m pytest -m dragon tests/test_autonmi.py tests/test_recovery.py tests/test_remote.py
```

| Variable | Adds |
|---|---|
| `AUTONMI_DRAGON_TEST=1` | the Dragon tests, and the conformance kit's `dragon` step |
| `AUTONMI_DRAGON_GPU=<id>` | the GPU test, on a GPU Dragon lists |
| `AUTONMI_DRAGON_GPUS=<id>,<id>` | the test on two GPUs |
| `AUTONMI_DRAGON_LAUNCH` | the `dragon` options for `tests/test_nodes.py`'s run, such as `-w slurm -t tcp --network-prefix RE` in a job of several nodes (default `-s`) |
| `AUTONMI_DRAGON_POPULATIONS` | the populations of that run: 4 on CPUs, 2 on GPUs |
| `AUTONMI_DRAGON_NODE_GPUS=1` | its test on GPU nodes |
| `AUTONMI_DRAGON_AGENTS` | agents in the Dragon run of `tests/test_autonmi.py` (100) |
| `AUTONMI_DRAGON_CUDA` | `1` (the default): the GPU tests' simulations also ask PyTorch what CUDA sees, where PyTorch is installed. `0`: no PyTorch |
| `AUTONMI_KILL_GRACE` | the `kill_grace` of the mini-app's backend in `tests/test_nodes.py`'s runs |
| `AUTONMI_RHAPSODY_FAKES=<dir>` | the Dragon run of remote-side agents (`tests/test_remote.py`): RHAPSODY's `tests/integration`, whose fake inference pipeline stands in for vLLM. It needs RHAPSODY's agent contract and Flowgentic's runner for remote agents (`requirements-remote.txt`) and Dragon's agent package |

### On Slurm

`jobs/` holds job scripts for a Slurm cluster. The cluster's paths and account stay out of the
repository, in `jobs/local.env`, which git ignores. Copy `jobs/local.env.example` to `jobs/local.env`
and fill it in:

<!-- fmt: off -->
```bash
--8<-- "jobs/local.env.example"
```
<!-- fmt: on -->

The job scripts read `jobs/local.env`, but pass on only what is exported. Then:

```bash
jobs/submit framework-dragon --cpus-per-task=32 --mem=64G --time=00:30:00
```

The job runs every test with `AUTONMI_DRAGON_TEST=1`, then the conformance kit's Dragon run on the two
toys, and writes their output into `AUTONMI_RUNS/framework-dragon-<job>/`. Options after `--` go to
pytest. Its exit status is 0 when every step passes.

- One Dragon runtime per node: the job stops at once on a node where another running job of yours
  has "dragon" in its name.
- Each step ends by its own timeout, two minutes before the job's time limit, so that Slurm never
  kills a Dragon runtime; when the job ends, it removes the files it left in `/dev/shm`, when no
  other job of yours runs on the node.
- `jobs/submit model` starts the model servers: see [Model servers](model-servers.md).

## When a run hangs

`AUTONMI_STACKS=<s>` writes every thread's stack every s seconds: in the example mini-app's process, to
`RUN/launcher-stacks.txt`, and in each population's process once the population has returned, to
`RUN/populations/p<index>/stacks.txt`. A population's process should exit right after it returns, so a
stack there shows what holds it. A thread of Python's writes the stacks while it holds the interpreter
lock: a process that never releases the lock writes none.

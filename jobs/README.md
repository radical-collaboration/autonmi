# Scale runs

`jobs/scale` runs the benchmark's campaign at a fixed size, from 1,000 agents on one CPU node to
300,000 on 30, as a chain of Slurm jobs. It uses `jobs/submit`, so any size it doesn't have can be
run with that directly (see the main README, "A campaign across nodes").

## Quick start

```bash
jobs/scale dry-run 300k     # print the jobs, submit nothing
jobs/scale submit  300k     # submit them and return at once: safe to log out
jobs/scale status  300k     # the jobs' states, and the run's checks once it is done
jobs/scale cancel  300k     # cancel them
```

Add `stub` to run a size with the stub model and no GPU job, to check the CPU side first:
`jobs/scale submit 10k stub`. Start small: 10k with the stub, then 10k, 100k and 300k.

## The sizes

| Rung | Agents | CPU nodes | Agent processes × workers | GPUs, one vLLM server each | Requests in flight per server | MCP servers | Campaign's time limit | Simulations' bound |
|---|---|---|---|---|---|---|---|---|
| `1k` | 1,000 | 1 | 2 × 44 | 1 | 96 | 4 | 0:40 | 6 min |
| `10k` | 10,000 | 2 | 4 × 44 | 2 | 96 | 4 | 1:15 | 30 min |
| `100k` | 100,000 | 10 | 20 × 44 | 2 | 320 | 4 | 2:00 | 60 min |
| `300k` | 300,000 | 30 | 60 × 44 | 8 | 960 | 8 | 2:00 | 60 min |

- **CPU nodes** have 2 agent processes each, of up to 5,000 agents and 44 one-core workers: 88 workers,
  for a node of 96 cores. Each node also has 4 of the store's managers. The first node also runs the
  MCP servers and the tool services.
- **GPUs** are all on one node, in their own job. Each agent always uses the same server, chosen by a
  hash of its thread id.
- **The bound** is the simulation work over the workers: agents × 31.45 core-seconds ÷ workers, with the
  benchmark's default settings. No run can finish sooner.
- **Requests in flight** grow with the number of agent processes, because the processes share them:
  16 per process and server at 100k and 300k.

## Set up once

1. **The environment**, as in the main README: Dragon, vLLM and the rest in `AUTONMI_VENV`, with the
   versions in `requirements-ci.txt`. Across nodes, RHAPSODY's native backend needs `hosts=`, which the
   version pinned there has.
2. **The settings.** Copy `jobs/local.env.example` to `jobs/local.env` (git ignores it) and fill it in.
   Besides the paths and Slurm settings every job uses, `jobs/scale` reads:

| Setting | What | Default |
|---|---|---|
| `AUTONMI_DRAGON_ARGS` | Dragon's transport and network, a bash array. Needed from `10k` up | none |
| `AUTONMI_NODE_MEM` | memory to ask for on each CPU node, such as `300G` | required |
| `AUTONMI_NODE_PROCESSES`, `AUTONMI_NODE_WORKERS` | agent processes per CPU node, and workers per process | 2 and 44 |
| `AUTONMI_GPU_CPUS`, `AUTONMI_GPU_MEM_GB` | cores and memory per GPU for the model job | 12 and 110 |
| `AUTONMI_CAP_TOKENS` | tokens of live context in flight per server, set for the GPU's memory | the launcher's |
| `AUTONMI_QOS_TEST`, `AUTONMI_QOS_CAMPAIGN`, `AUTONMI_QOS_MODEL` | Slurm QOS of the small jobs, the campaign and the model job | none |

`SLURM_GPU_GRES` must end in a count (`gpu:1`, `gpu:<type>:1`): the rung's number of GPUs replaces it.

For one run, set `GPUS`, `TIME`, `TIMEOUT` or `MODEL_TIME` in front of the command, for example
`GPUS=4 jobs/scale submit 100k`.

## What it submits

1. **A Dragon test** on one node. If it fails, the rest is cancelled.
2. **The model job** on one GPU node.
3. **The campaign**, which starts once the model job runs, and waits up to 30 minutes for its servers.
4. **A stop job**, after the campaign however it ends, which ends the model job so that it doesn't hold
   its GPUs.

With `stub`, only the test and the campaign. The model job waits with its GPUs while the campaign
waits for CPU nodes, so its time limit covers both. If that wait is longer than the limit, raise
`MODEL_TIME`.

## Results

Everything is under `AUTONMI_RUNS`:

| Path | What |
|---|---|
| `scale-300k/summary.json` | the results and the checks; `ok` is true when every check passes |
| `scale-300k/raw/` | per-agent records, agents in each state, model calls, the servers' counters |
| `scale-300k/campaign-*.out`, and Dragon's logs | the campaign's output |
| `scale-300k-fleet/` | the model job's output and servers' logs |
| `scale-300k.jobs` | the job ids and the commit |

`jobs/scale status` prints the main ones: agents verified, the time against the bound, the checks,
where the reports were read back from, and the nodes' shapes.

To run a size again, move `scale-300k`, `scale-300k-fleet` and `scale-300k.jobs` away first.

## If something goes wrong

- **The campaign wrote no `summary.json`.** Run `jobs/scale recover 300k`. It verifies each agent from
  its own record and writes `summary-offline.json`. Agent processes that wrote no records are named,
  their agents count as failed, and their workers are left out of the bound. It reads every agent's
  record, so run it on a compute node, under `srun`, if your login nodes are not for that.
- **An agent process never reports.** The launcher waits `TIMEOUT` seconds from the start of the agents
  (80 minutes at 100k and 300k), then fails without a summary, and the job ends. Then use `recover`.
- **`AUTONMI_... is not set`.** Add the setting to `jobs/local.env`. The old `RASCAL_*` names still work,
  with a warning.

# Running on Slurm

The demo's job scripts, in `jobs/`, run it on a Slurm cluster: the model servers in a GPU job, each
campaign under one Dragon runtime in a job of its own. They are an example of running AUTONMI on Slurm.
The cluster's names, paths and logs stay out of the repository: they belong in `jobs/local.env`,
which git ignores, and in the run directories.

!!! note "Not run for this page"
    These commands need a Slurm cluster, and were not run for this page.

## Set up

1. Build an environment on the cluster with Python 3.12, Dragon, vLLM, and the demo's requirements
   (`requirements-ci.txt`, `.[demo]`). The demo pins Flowgentic 0.5.1 by its commit. In an existing
   environment, add it alone:

    ```bash
    uv pip install --python "$AUTONMI_VENV/bin/python" --no-deps \
        "flowgentic @ git+https://github.com/stride-research/flowgentic@f9e82b8e52d964a0327875e7e2ff99da45d3efb7"
    ```

    Flowgentic 0.5.1 keys tool calls and names RHAPSODY tasks differently from 0.5.0, so change an
    environment between campaigns, not during one.

2. Copy `jobs/local.env.example` to `jobs/local.env`, and fill in the paths and the Slurm settings:

    ```bash
    --8<-- "jobs/local.env.example"
    ```

    The job scripts read `jobs/local.env`, but pass on only what is exported.

## Submit

```bash
jobs/submit test --cpus-per-task=32 --mem=64G --time=00:30:00          # the end-to-end test under Dragon, stub model
jobs/submit model FLEET --cpus-per-task=8 --mem=64G --time=01:30:00    # vLLM, one server per GPU of --gres
jobs/submit campaign RUN FLEET --cpus-per-task=112 --mem=200G --time=01:00:00 -- \
    --agents 1000 --processes 2 --workers 50 --model openai --stop-file FLEET/stop
```

| Job | What it runs |
|---|---|
| `jobs/submit model FLEET [sbatch options]` | the model servers (`jobs/model.sh`): see [Model servers](../guides/model-servers.md) |
| `jobs/submit campaign RUN FLEET [sbatch options] -- [autonmi-launch options]` | a campaign under one Dragon runtime, on one node or several (`jobs/campaign.sh`) |
| `jobs/submit test [sbatch options]` | the end-to-end test under Dragon, with the stub model (`jobs/test.sh`) |
| `jobs/submit bench RUN [sbatch options] -- [benchmark options]` | the MCP lookup benchmark (`jobs/bench.sh`) |
| `jobs/submit stub-model FLEET [sbatch options] -- [stub_server options]` | stub model servers on CPUs, in place of the model job |

Give each job's size and place as sbatch options (`--cpus-per-task`, `--mem`, `--time`, `-w`, `-J`,
`-d`, and `--reservation` or `--qos` for a reserved node).

- With `--model openai` a campaign waits for the model job's `endpoints`; without it, the campaign runs
  the stub model. With `--stop-file FLEET/stop` it ends the model job when it is done; without, the
  model job serves the next campaign until its time limit.
- One Dragon runtime per node: a campaign job stops at once on a node where another running job of
  yours has "dragon" in its name. `jobs/submit` does not name its jobs, so give each campaign such a
  name (`-J dragon-<name>`) for the guard to see it. After the run the job removes the files the
  runtime left in `/dev/shm`, when no other job of yours runs on the node.
- `dragon` can exit 0 when its head process failed, so the job's exit status comes from the summary's
  `ok`.
- Results go to `RUN/summary.json`; per-agent records, state counts and logs to `RUN/raw/`.

## Across nodes

A campaign across nodes runs under one Dragon runtime that spans the job's nodes. Set
`AUTONMI_DRAGON_ARGS` in `jobs/local.env` to the cluster's Dragon transport and network, and give the
job its nodes:

```bash
jobs/submit campaign RUN FLEET -N 2 --exclusive --ntasks-per-node=1 --mem=<node memory> --time=01:00:00 -- \
    --agents 10000 --processes 4 --workers 44 --model openai --stop-file FLEET/stop
```

- RaDEX's dictionary has `--managers` managers on every node.
- The MCP servers and the tool services stay on the first node.
- The agent processes, `--processes` in all, are spread over the nodes in contiguous blocks. Each runs
  its simulations on `--workers` workers of its own node, so give each process its share of the node's
  cores. This needs RHAPSODY's native backend with `hosts=`, which `requirements-ci.txt` pins.
- The summary records the nodes (`nodes`, and `node` on each of `hosts`).

`jobs/scale` submits such campaigns at fixed sizes, from 1,000 agents on one CPU node to 300,000 on 30:
see `jobs/README.md`.

## Reading the reports back

At the end the launcher reads every agent's report back from the store, first with a fresh client, then
with its own. If both fail, the summary uses the agents' own records: `read_back` says where the reports
came from, and the check `reports_read_back_from_store` fails.

## Outages and time limits

A model server that goes away during a campaign is waited for, up to `--model-outage` seconds (1,800),
and the calls go again once it is back. The model job restarts a server that dies, on its own port; a
model job that is preempted and requeued comes back on new ports, which the campaign reads again from
`FLEET/endpoints`. The summary counts the calls sent again (`results.model_retried_calls`), the time
replicas were down (`results.model_down_s_max`), and the time the calls that met an outage spent
waiting it out (`results.model_recovery_s`). The admission wait (`results.model_admission_wait_s`)
leaves that time out.

Give long campaigns a `--timeout` (7,200 s by default) beyond their expected time: past it the run
fails without a summary.

# rascal

RASCAL runs LangGraph agents at HPC scale on RHAPSODY (task execution), RaDEX (in-memory data on
Dragon's distributed dictionary) and Dragon. This repository holds the demo system: a synthetic,
verifiable materials-screening campaign with one agent per candidate material.

## The workflow

Each agent optimizes one candidate's synthesis conditions (temperature and dopant fraction):

1. it looks the material up on a reference-data server, an MCP tool reached through the tool service;
2. it runs a simulation at the reference's conditions: a RHAPSODY function task that burns a CPU
   for a lognormal duration (median 10 s, σ 0.5) and writes its result tensor to RaDEX. The agent
   suspends before the call (a LangGraph interrupt, its checkpoint in RaDEX) and resumes from
   RaDEX when the task ends;
3. it analyzes the result (reads the tensor from RaDEX, scores it, and gets the next conditions);
4. it simulates again until the analysis says the score has converged, at most 4 times;
5. it reports the best conditions and score to RaDEX.

The physics is a seeded function of the candidate and the parameters, so every candidate's best
score is known in advance and the run verifies itself: every agent finishes, its report lies within
5 % of its candidate's best, and it ran 1 to 4 simulations. A final step ranks the candidates.

The workflow is one setting of a parameterized benchmark (`rascal.config.Benchmark`), and every run
records the parameters it used:

| Parameter | Flag | Default (materials screening) |
|---|---|---|
| Simulations per agent | `--sims-per-agent` | 0: the physics decides, 2 or 3; k gives every agent exactly k (at most `--max-sims`, 4) |
| MCP calls per agent | `--lookup-calls` | 1; 0 puts the starting conditions in the task |
| Model calls per agent | follows from the tool calls | `lookup_calls + 2 × simulations + 2` |
| Simulation durations | `--sim-distribution`, `--sim-median`, `--sim-sigma`, `--sim-range` | lognormal, median 10 s, σ 0.5; or `fixed`, or `uniform` over a range such as `--sim-range 30 300` |
| Simulation output | `--sim-out-elems` | 1,024 float64 values to RaDEX |
| MCP latency | `--mcp-latency-ms` | 5 to 50 ms |
| How often agents suspend | `--suspend-fraction` | 1: before every simulation; a seeded draw per simulation otherwise |
| Agents per process | `--agents-per-process`, `--processes` | at most 5,000 |

## The system

| Package | What |
|---|---|
| `rascal.workflow` | the candidates and their physics, the four tools, the agent graph, the prompt, the stub model |
| `rascal.fleet` | the model fleet's client: a `ChatOpenAI` per vLLM replica, stable routing by thread id, admission per replica in tokens of live context and in requests, shared by the agent processes |
| `rascal.host` | an agent process: its share of agents in batches, the collector defaults, its own RHAPSODY session for simulations, suspend and resume |
| `rascal.store` | RaDEX (or an in-process dictionary), and a LangGraph checkpointer on it |
| `rascal.toolservice` | the tool service (MCP calls through a supervised client pool, fed over queues) and the reference-data MCP server |
| `rascal.telemetry` | agents in each state over time (working, waiting, making a model request), loop lag, collector pauses, CPU and memory; the model servers' own counters |
| `rascal.launch` | `rascal-launch`: starts the store, the MCP server and the tool service, checks the model fleet, starts the agent processes, runs the campaign, verifies, ranks, writes `summary.json`, tears down |

Everything but the model servers runs under one Dragon runtime. The model servers are vLLM's
OpenAI-compatible HTTP servers in a separate GPU job.

## Running it

Locally, with the stub model and no Dragon (the same code paths, with threads and a thread pool):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-ci.txt -e '.[test]'
.venv/bin/pytest -q
.venv/bin/rascal-launch --runtime local --agents 200 --sim-median 0.05 --no-burn
```

On a Slurm cluster, copy `jobs/local.env.example` to `jobs/local.env` (not committed) and fill in
the paths and Slurm settings. Then:

```bash
jobs/submit test --cpus-per-task=32 --mem=64G --time=00:30:00          # the end-to-end test under Dragon, stub model
jobs/submit model FLEET --cpus-per-task=8 --mem=64G --time=01:30:00    # vLLM on one GPU (one server per GPU of --gres)
jobs/submit campaign RUN FLEET --cpus-per-task=112 --mem=200G --time=01:00:00 -- \
    --agents 1000 --processes 2 --workers 50 --model openai --stop-file FLEET/stop
```

A campaign waits for the model job's endpoint. With `--stop-file FLEET/stop` it ends the model job
when it is done; without, the model job serves the next campaign until its time limit. Results go
to `RUN/summary.json`; per-agent records, state counts and logs to `RUN/raw/`.

A model server that goes away during a campaign is waited for, up to `--model-outage` seconds
(default 1,800), and the calls go again once it is back. The model job restarts a server that
dies, on its own port; a model job that is preempted and requeued comes back on new ports, which
the campaign rereads from `FLEET/endpoints`. The summary counts the calls sent again
(`results.model_retried_calls`) and the time replicas were down (`results.model_down_s_max`). Give
long campaigns a `--timeout` (default 7,200 s) beyond their expected time: past it the run fails
without a summary.

Cluster names, paths and logs stay out of this repository: they belong in `jobs/local.env` and in
the run directories.

## Admission and characterization

Each model replica admits requests while the tokens of live context in flight stay under
`--cap-tokens` and the requests in flight under `--cap`, whichever binds first. The defaults are
where one 96 GB GPU's throughput peaks for Qwen3-8B conversations: 235,000 tokens with long contexts
(well before its prefix cache starts evicting contexts about to be reused), and 96 requests with
short ones (past that, decoding slows with the number of sequences). The caps hold per replica
across all agent processes: each process gets an equal share. The model servers run with
`--enable-prompt-tokens-details`, so each call records how much of its prompt was still in the
replica's prefix cache.

Every `summary.json` has a `characterization` section:

- time to solution and its lower bounds: simulation core-seconds over workers, model calls over the
  fleet's rate (give it with `--replica-rate`, calls/s per replica), the longest agent's own
  simulations;
- throughput over time (agents finished, model calls, simulations per second);
- each agent's time split into model queue, model service, tool queue, tool run and host, with the
  detail and the collector's pauses;
- the model servers' counters over time (requests running and waiting, KV cache, prompt, computed and
  generated tokens, prefix hits), sampled from vLLM's `/metrics`;
- the admission gates over time;
- the prefix cache per call: how often an agent's context was still cached after a simulation and
  after a quick tool, what an evicted context cost, and how many agents' contexts a replica holds;
- what ran out first.

## Tests

`pytest` runs the unit tests and a local end-to-end campaign (100 agents, two agent processes). The
same campaign under Dragon, with RaDEX and RHAPSODY's native backend, runs with `jobs/submit test`.
CI runs everything but the Dragon test.

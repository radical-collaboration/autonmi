# rascal

RASCAL runs LangGraph agents at HPC scale on RHAPSODY (task execution), RaDEX (in-memory data on
Dragon's distributed dictionary) and Dragon. This repository holds its benchmark: an
application-independent, parameterized workload of agent workflows, not a mini-app. Each agent has
a local model, tools (simulations and MCP) and memory, and a run reports how many agents are
working, waiting and making model requests over time, with time to solution, throughput and
resource use.

It covers the first step of a progression: independent agent workflows at one site. Agents
communicating within a site, and agents at several sites cooperating toward a shared objective,
come next.

## The workflow

The default setting is a screening campaign: one agent per candidate, where a candidate is
whatever the campaign searches over (a material, a protein, a drug). Each agent tunes two
parameters of its candidate for the highest score:

1. it looks the candidate up on a reference-data server, an MCP tool reached through the tool
   service, and gets starting parameters;
2. it runs a simulation with them: a RHAPSODY function task that burns a CPU for a drawn duration
   and writes its result tensor to RaDEX. The agent suspends before the call (a LangGraph
   interrupt, its checkpoint in RaDEX) and resumes from RaDEX when the task ends;
3. it analyzes the result: reads the tensor from RaDEX, scores it, and gets the next parameters;
4. it simulates again until the analysis says the score has converged, at most 4 times;
5. it reports its best parameters and score to RaDEX.

The model drives every step through tool calls. A final step ranks the candidates.

Results are synthetic but seeded: the score is a seeded function of the candidate and the
parameters, so every candidate's best score is known in advance and the run verifies itself. Every
agent finishes, its report lies within 5 % of its candidate's best, and it ran 1 to 4 simulations.

## The knobs

The workflow above is one setting of the benchmark's parameters (`rascal.config.Benchmark`), and
every run records the parameters it used:

| Parameter | Flag | Default |
|---|---|---|
| Simulations per agent | `--sims-per-agent` | 0: the scoring function decides, 2 or 3; k gives every agent exactly k (at most `--max-sims`, 4) |
| MCP calls per agent | `--lookup-calls` | 1; 0 puts the starting parameters in the task |
| Model calls per agent | follows from the tool calls | `lookup_calls + 2 × simulations + 2`, plus `N × (simulations + 1)` with notes |
| Notes per decision point | `--plan-calls` | 0; N: calls to an in-process `note` tool (a plan or a reflection) before each decision |
| Padding of tool results | `--tool-result-tokens` | 0; K: a reference document of about K tokens in each lookup, the spectrum as about K tokens of numbers in each analysis |
| Simulation durations | `--sim-distribution`, `--sim-median`, `--sim-sigma`, `--sim-range` | lognormal, median 10 s, σ 0.5; or `fixed`, or `uniform` over a range such as `--sim-range 30 300` |
| Simulation output | `--sim-out-elems` | 1,024 float64 values to RaDEX |
| MCP latency | `--mcp-latency-ms` | 5 to 50 ms |
| How often agents suspend | `--suspend-fraction` | 1: before every simulation; a seeded draw per simulation otherwise |
| Agents per process | `--agents-per-process`, `--processes` | at most 5,000 |
| Simulation cost per candidate | `--sim-cost-sigma` | 0: the same for all; σ gives each candidate a seeded lognormal cost scale (median 1) that multiplies its simulations |
| The reasoning knob | `--think-budget`, `--think-policy`, `--think-budget-max`, `--think-gain` | budget 0: thinking off. See below |

The candidates' domain is only vocabulary. The code still uses a materials one: candidates are
named `mat-000123`, the two parameters are a synthesis temperature and a dopant fraction, and the
reference data is a related compound's. Those words appear in the prompt, the tools' arguments and
the scoring function (`rascal.workflow.physics`); the knobs, not the domain, set the workload.

### The reasoning knob

The knob tunes each agent's reasoning to the simulation it uses. Reasoning has a real cost and a
modeled gain:

- **The cost:** thinking tokens on the GPUs. An agent's *decision calls* (the model calls after a
  reference lookup or an analysis, which choose the next simulation or stop) get a thinking budget;
  its other calls keep thinking off. The fleet sends vLLM `thinking_token_budget` with
  `enable_thinking`, and raises `max_tokens` by the budget.
- **The gain:** better proposals, so fewer simulations to converge. The analysis of a simulation
  whose conditions a decision call chose points at next conditions
  `contraction / (1 + gain × log2(1 + b / 256))` times as far from the optimum, where b is
  min(budget, thinking tokens the call used) (`--think-gain-on used`, the default), or the budget
  asked for (`asked`). A model may think less than its budget; then it gains less. With
  `--think-gain 0` the knob shows cost only.
- **Per agent:** `--think-policy fixed` gives every agent the budget B; `proportional` gives agent i
  B × s_i, its candidate's cost scale (`--sim-cost-sigma`), clipped to `--think-budget-max`.

With the gain on the tokens used, each agent's simulations depend on how much the model thought, so
they are not known in advance: the run verifies each agent's report (within tolerance of its
candidate's best, after 1 to `--max-sims` simulations), and the summary says so
(`verification.simulations_known_in_advance`). With the gain on the budget asked for, every agent's
decision calls have the same budget, so the scoring function knows each agent's simulations in
advance. The model servers need a reasoning
parser: set `RASCAL_REASONING=qwen3` when submitting the model job. The knob does not depend on
Qwen3: the model's settings are configuration, Qwen3-8B's by default. The model job takes
`RASCAL_MODEL_NAME`, `RASCAL_TOOL_PARSER`, `RASCAL_REASONING` and the strings that start and end the
thinking (`RASCAL_REASONING_START`, `RASCAL_REASONING_END`; see `jobs/local.env.example`), and
`rascal-launch` takes the thinking switch (`--thinking-off`, `--thinking-on`, as chat-template
arguments in JSON) and `--model-name`. A budget of 0 with thinking on does not stop the thinking in
vLLM 0.19.1, so calls without a budget keep thinking off.

NVIDIA Nemotron 3 Nano 30B-A3B (FP8) runs with `RASCAL_MODEL_NAME=Nemotron-3-Nano
RASCAL_TOOL_PARSER=qwen3_coder RASCAL_REASONING=nemotron_v3` and the same thinking switch, with
vLLM's built-in parsers. Where FlashInfer cannot build its attention kernels for the FP8 KV cache,
add `RASCAL_VLLM_ARGS="--attention-backend TRITON_ATTN"`. With thinking off it runs the workflow
and verifies, but vLLM caches a Mamba hybrid's prefixes only in whole blocks of several thousand
tokens, so the workflow's contexts get no prefix-cache hits. With a budget it does not take vLLM's
forced end of thinking: it keeps reasoning in its answer, and some decision calls lose their tool
call. The knob needs Qwen3 for now.

vLLM 0.19's chat API does not
split thinking tokens out of its usage, so the fleet counts them from the reasoning text, exactly with
`--tokenizer <model directory>` and otherwise by the reasoning's share of the reply's characters.
The text itself is dropped, as `ChatOpenAI` drops it, so it stays out of the conversation. The stub
thinks min(budget, a natural length), a seeded lognormal like Qwen3-8B's on this workflow (median
`--stub-think-median` 320 tokens, `--stub-think-sigma` 0.25; a median of 0 thinks the whole budget),
at `--stub-decode-rate` tokens per second. The summary's
`results.thinking` has the thinking tokens and whether the budget held; `results.decision_calls`
counts the decision calls, with the knob or without, and `results.decision_calls_without_tool_call`
those that answered with no tool call.

### A GPU-heavy setting

The default setting makes about 8.6 short model calls per agent around two or three simulations,
so CPUs set the time. Agents that read documents, plan and reflect, and reason before they act lean
on the models instead. Two knobs, with the reasoning knob and a bigger model, make that setting:

- **`--plan-calls N`: model calls not tied to HPC work.** Each decision point (the choice of each
  simulation, and of the report) starts with N calls to `note(text)`, a cheap in-process tool that
  records the agent's plan before its first simulation and a reflection after each analysis. An
  agent that runs s simulations makes `N × (s + 1)` more model calls. Every call at a decision point
  after N or more notes is a decision call and gets the thinking budget: a model that writes a note
  too many gets the budget again on the call that acts, and the simulation it chooses carries the
  gain. The physics is unchanged, so runs still verify. The summary counts each agent's notes per
  decision point (`results.notes`). Notes beyond N or short of it, and notes away from a decision
  point, are counted, not checked: a real model writes a few in any large run.
- **`--tool-result-tokens K`: longer contexts.** Each reference lookup returns, after its fields, a
  reference document of about K tokens: seeded sentences of words that are one token each with
  Qwen3's tokenizer. Each analysis returns, after its fields, the simulation's spectrum sampled to
  about K tokens of numbers. The fields the agent needs stay as they are, so a correct run does not
  depend on reading the padding. Contexts grow by about K per lookup and per analysis.

With either knob on, the check `decision_calls_give_tool_calls` fails when a decision call answers
without a tool call, or a reply at a decision point before its N-th note does: either way the agent
stops there, before its next simulation or its report. The summary records prompt and completion tokens per call, and the notes per decision point.

A model larger than one GPU runs with tensor parallelism: `RASCAL_TP=k jobs/submit model ...`
starts one vLLM server per k GPUs of the job (`--tensor-parallel-size k`), and the fleet sees one
replica per group, with its admission caps.

On hosts whose GPUs report peer access that their IOMMU then blocks, tensor parallelism hangs twice,
and needs two settings in `jobs/local.env`:

```bash
export NCCL_P2P_DISABLE=1                        # else NCCL hangs at start-up; with it, NCCL goes through host memory
RASCAL_VLLM_ARGS="--disable-custom-all-reduce"   # else vLLM's own all-reduce hangs after a few minutes of serving
```

The first must be exported: the job scripts read `jobs/local.env` but pass on only what is
exported, and NCCL runs inside vLLM. Without the second, the server starts, serves for a few
minutes, then its engine times out waiting for its workers (`shm_broadcast` `TimeoutError`).

## The system

| Package | What |
|---|---|
| `rascal.workflow` | the candidates and their seeded scoring function, the four tools, the agent graph, the prompt, the stub model |
| `rascal.fleet` | the model fleet: a `ChatOpenAI` per vLLM replica behind Flowgentic's fleet client (stable routing by thread id, admission per replica in tokens of live context and in requests, shared by the agent processes), with the characterization's per-call records |
| `rascal.host` | an agent process on Flowgentic's agent host (agents in batches, the collector defaults, suspend and resume), with its own RHAPSODY session for simulations as Flowgentic task tools |
| `rascal.store` | RaDEX (Flowgentic's client, timed) or an in-process dictionary; Flowgentic's LangGraph checkpointer keeps the agents' state in it |
| `rascal.toolservice` | the tool service processes (Flowgentic's tool service and supervised MCP pool, fed over queues), the reference-data MCP servers, and a benchmark of the two |
| `rascal.telemetry` | agents in each state over time (working, waiting, making a model request), loop lag, collector pauses, CPU and memory; the model servers' own counters; the stream to the live dashboard (`live`) |
| `rascal.launch` | `rascal-launch`: starts the store, the MCP servers and the tool services, checks the model fleet, starts the agent processes, runs the campaign, verifies, ranks, writes `summary.json`, tears down |

The agent host, the tools' placement, the checkpointer, the tool service and the fleet's client are
[Flowgentic](https://github.com/stride-research/flowgentic)'s; this repository holds the benchmark,
the launcher and the characterization.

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

Flowgentic is pinned to its 0.5.1 release (the tag's commit), in `requirements-ci.txt`. In a cluster's
environment (`RASCAL_VENV`), add it alone: rascal's own requirements bring what it needs.
0.5.1 keys tool calls and names RHAPSODY tasks differently from 0.5.0, so change a cluster's
environment between campaigns, not during one.

```bash
uv pip install --python "$RASCAL_VENV/bin/python" --no-deps \
    "flowgentic @ git+https://github.com/stride-research/flowgentic@f9e82b8e52d964a0327875e7e2ff99da45d3efb7"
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
(`results.model_retried_calls`), the time replicas were down (`results.model_down_s_max`), and the
time the calls that met an outage spent waiting it out (`results.model_recovery_s`). Since
Flowgentic 0.5.1 the admission wait (`results.model_admission_wait_s`) leaves that time out. Give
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

## Rates and sizing

How many GPUs a setting needs depends on what one GPU sustains for its calls: their context
lengths, reply lengths and thinking. Two tools measure that and size a run from it:

- `rascal-launch --keep-conversations k` writes the conversations of agents 0 to k-1 to the run's
  `raw/` directory.
- `python -m rascal.launch.rate --run RUN --endpoints-file FLEET/endpoints --api-key-file
  FLEET/api-key --ns 64,128 --modes cached,evicted --think-budgets 0,256` replays them against one
  model server at N requests in flight, with the run's tools and a thinking budget on the decision
  calls, and reports calls/s and generated tokens/s over a steady-state window, with tokens per
  call, prefix-cache hits, latencies and the server's counters. `cached` walks each conversation
  call by call, so the N agents' contexts can stay in the prefix cache; `evicted` takes many
  conversations in first-come first-served order, so every call recomputes its context, as in a
  campaign where thousands of agents wait.
- `python -m rascal.launch.size sizing.json` gives, for A agents and target times, the GPUs
  (model calls over T times a replica's rate, times its GPUs) and the cores (simulation
  core-seconds over T), from settings measured by campaigns and rates measured by the probe or by
  campaigns. A new machine's rates drop in as new entries.

## Reference lookups at scale

Every agent's first tool call is a reference lookup, so a campaign's start sends one per agent
within a minute or two: 100,000 for 100K agents. They go from the agent processes to tool-service
processes, and from those, over MCP, to the reference-data server processes:

- `--toolservices S`: agent process `i` sends its lookups to service `i mod S`;
- `--mcp-servers N`: each service's supervised pool has `--mcp-clients` clients (at least one per
  server), which take the servers in turn, `--mcp-per-client` calls in flight on each;
- the summary's `toolservice.lookups` records when the first lookup was asked and the last answered,
  each lookup's time at its service, the peak rate, and lookups asked and answered over time.

What they get through, from `python -m rascal.toolservice.bench` (`jobs/submit bench`), which hands
a burst of lookups to the services at once, on AMD EPYC 9745 (Zen 5c) cores: 20,000 in a 48-CPU job
on an otherwise idle node, and 100,000 in a 104-CPU job beside 80 processes that spin a CPU each, as
a 100K run's simulation workers do:

| MCP servers | Tool services | Idle node: lookups/s | 80 busy processes: lookups/s | 100,000 at once, 80 busy: last answered (s) | Timed out (120 s) |
|---|---|---|---|---|---|
| 1 | 1 | 1,233 | 792 | 123 | 2,821 |
| 1 | 2 | 2,313 | 1,514 | 66 | 0 |
| 1 | 4 | 2,997 | 1,907 | 52 | 0 |
| 1 | 8 | 3,113 | 2,024 | 49 | 0 |
| 2 | 1 | 1,319 | 856 | 117 | 0 |
| 2 | 2 | 2,443 | 1,574 | 64 | 0 |
| 2 | 4 | 4,638 | 2,680 | 37 | 0 |
| 2 | 8 | 4,928 | 2,755 | 36 | 0 |
| 4 | 1 | 1,319 | 863 | 116 | 0 |
| 4 | 2 | 2,546 | 1,657 | 60 | 0 |
| 4 | 4 | 4,434 | 2,592 | 39 | 0 |
| 4 | 8 | 8,092 | 4,790 | 21 | 0 |

- **A tool service is the first limit.** Its MCP clients spend about three times the server's CPU per
  lookup (0.8 ms against 0.25 ms on an idle core), so one service gets through about 1,300 lookups/s
  on an idle node and 600 to 850/s on a busy one, whatever the number of servers. With one service,
  100,000 lookups at once take 116 s or more, at or past the tool service's 120 s timeout.
- **A server saturates at about 3,000 lookups/s idle, and at 1,200 to 2,000/s on a busy node**, so
  more services need more servers: 8 services got 2,000/s from one server, 2,750/s from two and
  4,800/s from four.
- **The defaults are 4 servers and 8 services** (at most one service per agent process): on the busy
  node they answered 100,000 lookups at once in 21 s. The
  extra processes are idle once the start is over: the lookups cost about 1 ms of CPU each in all.
- **A 100K-agent campaign with the defaults** (stub model, 20 agent processes, 80 workers in 104 CPUs)
  verified 100,000 of 100,000 agents: the lookups arrived at up to 1,200/s over the first two
  minutes, and each took at most 1.2 s at its service (0.12 s at the median); all were answered
  149 s after the start. With one server and one service, 12,457 had timed out.

## The live dashboard

A run's summary comes at its end. The live dashboard shows the run while it goes: the agents working,
waiting and making model requests, model calls per second, the simulations in flight, the model
servers' queues, tokens and KV cache, and the tools. It is built on what the components already
record, not on a stream of the demo's own:

- each agent process streams Flowgentic's metrics and RHAPSODY's (the simulations) over OTLP to an
  OpenTelemetry collector (`rascal-launch --otlp`, `rascal.telemetry.live`);
- Prometheus scrapes the vLLM servers' own `/metrics`;
- Grafana shows AUTONMI's dashboard (`live/dashboards/AUTONMI/autonmi.json`), with the run and its
  agent processes chosen at the top.

`live/stack.sh` starts the collector, Prometheus and Grafana for the user who runs it, on ports of
that user's own, with Docker on a laptop or Apptainer on a cluster's node. Streaming needs the
OpenTelemetry SDK and its OTLP/HTTP exporter in the environment (`pip install '.[live]'`, or in a
cluster's environment `opentelemetry-sdk` and `opentelemetry-exporter-otlp-proto-http`). Without
`--otlp` nothing changes.

Locally, with stub model servers that answer as vLLM does:

```bash
live/stack.sh up                                    # prints Grafana's address; log in as admin
python -m rascal.workflow.stub_server --fleet runs/fleet --servers 2 --latency 0.5 &
live/stack.sh scrape runs/fleet                     # Prometheus scrapes the servers' /metrics
source <(live/stack.sh env)                         # the collector's address and token
rascal-launch --runtime local --agents 3000 --workers 150 --sim-median 4 --no-burn \
    --model openai --endpoints-file runs/fleet/endpoints --api-key-file runs/fleet/api-key --otlp
touch runs/fleet/stop                               # stops the stub servers
live/stack.sh down
```

On a Slurm cluster, the dashboard runs as a job of its own, beside the model job, and campaigns
given `RASCAL_LIVE` stream to it and point its Prometheus at their model servers:

```bash
jobs/submit live LIVE --cpus-per-task=4 --mem=8G --time=04:00:00   # until LIVE/stop appears
RASCAL_LIVE=LIVE jobs/submit campaign RUN FLEET --cpus-per-task=112 --mem=200G --time=01:00:00 -- \
    --agents 1000 --processes 2 --workers 50 --model openai
```

The live job's output names its node and Grafana's port; reach Grafana with an SSH tunnel to that
node, as `ssh -L 3000:127.0.0.1:<port> <node>` through the login node. Its first start pulls the three
images into `~/.cache/autonmi-live` (`LIVE_IMAGES`), which takes a few minutes; Prometheus's data stay
in `LIVE` (15 days), so a later live job shows earlier runs too. `jobs/submit stub-model FLEET`
starts stub servers in place of the model job, to try it on CPUs.

**On a shared node.** A port on 127.0.0.1 is open to every user of the node, not only to the one who
started the stack. So Grafana asks for a login (`admin`, with the password `stack.sh` made), the
collector for a token that only the campaigns' environment carries, and Prometheus for a password
that only Grafana and the collector have. `stack.sh` makes the three secrets once and keeps them,
readable by the user only, in its state directory (`~/.local/state/autonmi-live`, or the live job's
`LIVE`). It passes them to the services in their environment, never on a command line, which other
users can read. Under Apptainer the services share the node's network, so the stack has no Jaeger,
whose query port has no login, and the agents send metrics only. Grafana and Prometheus listen on
127.0.0.1 only; the collector listens on the cluster's network in the live job, so that campaigns on
other nodes reach it, and on 127.0.0.1 locally. Nothing uses TLS: keep `GRAFANA_ANONYMOUS` off, and
cross a network through an SSH tunnel.

What the panels read:

| Panel | From |
|---|---|
| Agents working, waiting, making a model request, done | Flowgentic's `flowgentic.agents`, by state: working is `working` and `tool_call`, waiting is `model_queued` and `tool_wait` |
| Model calls per second | Flowgentic's `flowgentic.fleet.request.duration` (its count), and vLLM's finished requests |
| Simulations in flight, and per second | RHAPSODY's `tasks_running` and `tasks_completed`. RHAPSODY counts a task from its start event, which a thread pool sends when the task is handed to it, so locally this includes the simulations queued for a worker |
| Requests running and waiting, tokens, KV cache, prefix-cache hits | vLLM's own metrics |
| Admission wait, time at the server, requests admitted and waiting | Flowgentic's fleet metrics |
| Tool calls and their time, event-loop lag | Flowgentic's tool and host metrics |

The dashboard reads only metrics that both Flowgentic 0.5.1, which the demo pins, and Flowgentic 0.6.0
send, so it also shows the processes of a Flowgentic 0.6.0 application that call
`flowgentic.otlp.configure()` with the same names (`run` the run, `service` `agents`, `instance` the
process): checked against both releases' instruments. Its data source is named as in Flowgentic's
own stack, which takes it as `APP_DASHBOARDS=live/dashboards/AUTONMI`; there the model servers'
panels stay empty, since that stack does not scrape them. A test ties every query
to the instruments' names, and to what a campaign streamed with `--otlp` sends
(`tests/test_live_dashboard.py`).

## Tests

`pytest` runs the unit tests and a local end-to-end campaign (100 agents, two agent processes). The
same campaign under Dragon, with RaDEX and RHAPSODY's native backend, runs with `jobs/submit test`.
CI runs everything but the Dragon test.

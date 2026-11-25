# AUTONMI

AUTONMI runs agents at HPC scale on RHAPSODY (task execution), RaDEX (in-memory data on Dragon's
distributed dictionary) and Dragon. Its first code, the demo (`autonmi.demo`, in `src/autonmi/demo`;
formerly the `rascal` package), runs LangGraph agents; the framework grows beside it
(`src/autonmi`, below). The old names still work for now, with a warning: `import rascal`,
`rascal-launch`, `jobs/rascal_launch.py`, and the `RASCAL_*` variables, read when the `AUTONMI_*` ones
are unset.
This repository holds its benchmark: an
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

The workflow above is one setting of the benchmark's parameters (`autonmi.demo.config.Benchmark`), and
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
the scoring function (`autonmi.demo.workflow.physics`); the knobs, not the domain, set the workload.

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
parser: set `AUTONMI_REASONING=qwen3` when submitting the model job. The knob does not depend on
Qwen3: the model's settings are configuration, Qwen3-8B's by default. The model job takes
`AUTONMI_MODEL_NAME`, `AUTONMI_TOOL_PARSER`, `AUTONMI_REASONING` and the strings that start and end the
thinking (`AUTONMI_REASONING_START`, `AUTONMI_REASONING_END`; see `jobs/local.env.example`), and
`autonmi-launch` takes the thinking switch (`--thinking-off`, `--thinking-on`, as chat-template
arguments in JSON) and `--model-name`. A budget of 0 with thinking on does not stop the thinking in
vLLM 0.19.1, so calls without a budget keep thinking off.

NVIDIA Nemotron 3 Nano 30B-A3B (FP8) runs with `AUTONMI_MODEL_NAME=Nemotron-3-Nano
AUTONMI_TOOL_PARSER=qwen3_coder AUTONMI_REASONING=nemotron_v3` and the same thinking switch, with
vLLM's built-in parsers. Where FlashInfer cannot build its attention kernels for the FP8 KV cache,
add `AUTONMI_VLLM_ARGS="--attention-backend TRITON_ATTN"`. With thinking off it runs the workflow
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

A model larger than one GPU runs with tensor parallelism: `AUTONMI_TP=k jobs/submit model ...`
starts one vLLM server per k GPUs of the job (`--tensor-parallel-size k`), and the fleet sees one
replica per group, with its admission caps.

On hosts whose GPUs report peer access that their IOMMU then blocks, tensor parallelism hangs twice,
and needs two settings in `jobs/local.env`:

```bash
export NCCL_P2P_DISABLE=1                        # else NCCL hangs at start-up; with it, NCCL goes through host memory
AUTONMI_VLLM_ARGS="--disable-custom-all-reduce"   # else vLLM's own all-reduce hangs after a few minutes of serving
```

The first must be exported: the job scripts read `jobs/local.env` but pass on only what is
exported, and NCCL runs inside vLLM. Without the second, the server starts, serves for a few
minutes, then its engine times out waiting for its workers (`shm_broadcast` `TimeoutError`).

## The system

| Package | What |
|---|---|
| `autonmi.demo.workflow` | the candidates and their seeded scoring function, the four tools, the agent graph, the prompt, the stub model |
| `autonmi.demo.fleet` | the model fleet: a `ChatOpenAI` per vLLM replica behind Flowgentic's fleet client (stable routing by thread id, admission per replica in tokens of live context and in requests, shared by the agent processes), with the characterization's per-call records |
| `autonmi.demo.host` | an agent process on Flowgentic's agent host (agents in batches, the collector defaults, suspend and resume), with its own RHAPSODY session for simulations as Flowgentic task tools |
| `autonmi.demo.store` | RaDEX (Flowgentic's client, timed) or an in-process dictionary; Flowgentic's LangGraph checkpointer keeps the agents' state in it |
| `autonmi.demo.toolservice` | the tool service processes (Flowgentic's tool service and supervised MCP pool, fed over queues), the reference-data MCP servers, and a benchmark of the two |
| `autonmi.demo.telemetry` | agents in each state over time (working, waiting, making a model request), loop lag, collector pauses, CPU and memory; the model servers' own counters; the optional stream to the live dashboard (`live`) |
| `autonmi.demo.launch` | `autonmi-launch`: starts the store, the MCP servers and the tool services, checks the model fleet, starts the agent processes, runs the campaign, verifies, ranks, writes `summary.json`, tears down |

The agent host, the tools' placement, the checkpointer, the tool service and the fleet's client are
[Flowgentic](https://github.com/stride-research/flowgentic)'s; this repository holds the benchmark,
the launcher and the characterization.

Everything but the model servers runs under one Dragon runtime. The model servers are vLLM's
OpenAI-compatible HTTP servers in a separate GPU job.

## Running it

Locally, with the stub model and no Dragon (the same code paths, with threads and a thread pool):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-ci.txt -e '.[test,demo]'
.venv/bin/pytest -q
.venv/bin/autonmi-launch --runtime local --agents 200 --sim-median 0.05 --no-burn
```

Flowgentic is pinned to its 0.5.1 release (the tag's commit), in `requirements-ci.txt`. In a cluster's
environment (`AUTONMI_VENV`), add it alone: the demo's own requirements (`.[demo]`) bring what it needs.
0.5.1 keys tool calls and names RHAPSODY tasks differently from 0.5.0, so change a cluster's
environment between campaigns, not during one.

```bash
uv pip install --python "$AUTONMI_VENV/bin/python" --no-deps \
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

**A campaign across nodes** runs under one Dragon runtime that spans the job's nodes. Give the job
`-N` nodes with `--exclusive --ntasks-per-node=1`, and set `AUTONMI_DRAGON_ARGS` in `jobs/local.env`
to the cluster's Dragon transport and network (see `jobs/local.env.example`). Then:

- RaDEX's dictionary has `--managers` managers on every node;
- the MCP servers and the tool services stay on the first node;
- the agent processes are spread over the nodes in contiguous blocks, `--processes` in all, and each
  runs its simulations on `--workers` workers of its own node. RHAPSODY's native backend keeps each
  pool on its node (its `hosts` argument), so give each agent process its node's share of cores.

```bash
jobs/submit campaign RUN FLEET -N 2 --exclusive --ntasks-per-node=1 --mem=<node memory> --time=01:00:00 -- \
    --agents 10000 --processes 4 --workers 44 --model openai --stop-file FLEET/stop
```

The summary records the nodes (`nodes`, and `node` on each of `hosts`).

`jobs/scale` submits such campaigns at fixed sizes, from 1,000 agents on one CPU node to 300,000 on 30
([jobs/README.md](jobs/README.md)).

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

- `autonmi-launch --keep-conversations k` writes the conversations of agents 0 to k-1 to the run's
  `raw/` directory.
- `python -m autonmi.demo.launch.rate --run RUN --endpoints-file FLEET/endpoints --api-key-file
  FLEET/api-key --ns 64,128 --modes cached,evicted --think-budgets 0,256` replays them against one
  model server at N requests in flight, with the run's tools and a thinking budget on the decision
  calls, and reports calls/s and generated tokens/s over a steady-state window, with tokens per
  call, prefix-cache hits, latencies and the server's counters. `cached` walks each conversation
  call by call, so the N agents' contexts can stay in the prefix cache; `evicted` takes many
  conversations in first-come first-served order, so every call recomputes its context, as in a
  campaign where thousands of agents wait.
- `python -m autonmi.demo.launch.size sizing.json` gives, for A agents and target times, the GPUs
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

What they get through, from `python -m autonmi.demo.toolservice.bench` (`jobs/submit bench`), which hands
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

## The live dashboard (optional)

The demo runs without it, and without anything it needs. Asked for with `autonmi-launch --otlp`, each
agent process also streams what Flowgentic and RHAPSODY already record (agents by state, model
requests, simulations) over OTLP to an OpenTelemetry collector, and a dashboard shows the run while
it goes, with the model servers' own metrics. Streaming needs the OpenTelemetry SDK and its exporter,
which the demo does not install (`requirements-live.txt`); without them, `--otlp` stops at once and
says what to install. `live/` has a convenience stack (a collector, Prometheus and Grafana, with Docker
on a laptop or Apptainer on a cluster's node) and AUTONMI's dashboard; `live/README.md` says how to use
them and how they stay private on a shared node. Nothing in the demo, its launcher or its job scripts
needs a container runtime.

## Tests

`pytest` runs the unit tests and a local end-to-end campaign (100 agents, two agent processes). The
same campaign under Dragon, with RaDEX and RHAPSODY's native backend, runs with `jobs/submit test`.
CI runs everything but the Dragon test.

## The framework (experimental)

`src/autonmi/` grows the framework beside the demo (`autonmi.demo`). A mini-app is an AsyncFlow
application: its script owns the engine, its telemetry and workflow-mini-apps' `MiniApp`. AUTONMI adds
populations of agents to its graph, each population with an AsyncFlow engine of its own, so every
simulation is an AsyncFlow task. An application gives an agent definition: a tool-calling agent run by
Flowgentic's loop, or a scripted agent whose code chooses each step.

- `autonmi.apps.screening`: this benchmark's workload, imported from the demo, on Flowgentic's loop.
  With the stub model its per-agent results equal `autonmi-launch`'s (`scripts/parity_screening.py`).
- Scripted agents (`autonmi.scripted`): the application's code chooses each step, and the model is one
  of its services. A step may be a coroutine that calls the model through the fleet (`ask`), and a
  `SimulateAll` submits several simulations at once and waits for all of them: a fan-out with a
  barrier, suspended until the last one ends. A simulation that fails fails its agent, unless the
  agent asks to read failures as values (`ScriptedAgent(task_errors="value")`: a `TaskFailed` in the
  task's place).
- The fusion mini-app's layer for AUTONMI belongs in fusion's own repository (mattebaughman/fusion_miniapp,
  proposed as `fusion_miniapp/layer_autonmi.py`, beside its LangGraph and Academy layers): its campaigns
  are scripted agents, and their results equal the other two layers'.
- The run's telemetry: the run's `MiniApp` assembles and verifies it. Each population's engine is a
  part of the run, with a `MiniApp` of its own; Flowgentic's OpenTelemetry export and the
  application's rows are components with verifiers (`autonmi.telemetry.verify_export`, on Flowgentic's
  own reader `flowgentic.telemetry.read_export`, and `autonmi.assemble.verify_rows`); the checks across
  them are in `autonmi.assemble`. The report is `RUN/launcher/*.wfminiapi.report.json`;
  `python -m wfMiniAPI.verify RUN/launcher` verifies the run again from its files. `autonmi.assemble`
  then writes the summary, `summary.json`.
- The export (`CampaignConfig.telemetry`, `autonmi.telemetry.Telemetry`) is Flowgentic's setup for
  scale by default: a tenth of the agents' spans, no exemplars, metrics every 10 s. A parity run keeps
  every span (`Telemetry.every_span()`, or the example's `--span-ratio 1`), and the export's check then
  compares each fleet's `chat` spans with its calls.
- `PopulationConfig.rhapsody_telemetry=False` (the example's `--no-rhapsody-telemetry`) runs the
  populations without RHAPSODY's telemetry: no checkpoint and no part of the run's `MiniApp`, and the
  run's checks leave their checkpoints out (`simulation_tasks_match_the_application` says which), to
  measure what the telemetry costs. Every other check runs as before.
- An application's rows carry `agent_id` and `finished`, and may carry `simulations`, its own count of
  its agent's completed tasks. AUTONMI adds the agent's end, its model calls, and its tasks by how they
  ended (`tasks_ok`, `tasks_failed`, `tasks_cancelled`, `tasks_refused`). The contract between an
  application and AUTONMI is in `autonmi.agent`'s docstring.
- The populations run as one. When one fails, or the run outlasts `CampaignConfig.timeout_s`, the
  campaign cancels the others, waits for them, records why (`RUN/app/failure.json`, and the check
  `every_population_ran` in the run's report) and raises; the services stop only after.

```bash
.venv/bin/python examples/screening/miniapp.py --agents 200 --populations 2 --sim-median 0.05 --no-burn
```

### Where it runs

| | `--runtime local` (default) | `--runtime dragon` |
|---|---|---|
| The mini-app's engine | RHAPSODY's Concurrent backend | RHAPSODY's native Dragon backend |
| A population | an AsyncFlow block, in the mini-app's process | an AsyncFlow function task with `process_template={}`: a Dragon process of its own |
| Its engine, for the simulations | a Concurrent backend (`--reuse-event-loop`: one event loop per worker thread, rhapsody#163) | a native backend of its own (`--workers` pool workers) |
| The store | in memory | RaDEX, through RHAPSODY's `DragonDataBackend` |
| Tool services | threads, one per population (at most `--toolservices`) | Dragon processes on Dragon queues, one per population |
| MCP servers | `--mcp-servers` processes on 127.0.0.1 (4, as the demo) | the same |
| Flowgentic's OpenTelemetry export | `RUN/otel/` | one per population process, `RUN/otel/p<index>/`, merged by the assembly |

The services and the store are the framework's, and the demo uses them too: the runtimes
(`autonmi.runtime`), the store (`autonmi.store`), the tool service and the MCP server processes'
helpers (`autonmi.toolservice`), and the model servers' sampler (`autonmi.vllm`); the demo's own
modules re-export them. Under Dragon the store is
`CampaignConfig.store_managers` RaDEX managers of `store_manager_gib` each (4 of 2 GiB by default).
On one node, run the mini-app with `dragon -s`:

```bash
python -m dragon -s examples/screening/miniapp.py --runtime dragon --populations 2 --workers 52 \
    --model openai --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key
```

**Across nodes,** under one Dragon runtime that spans the job's nodes (`dragon` with the cluster's
workload manager, transport and network, as below), the campaign uses every node:

- the populations go to the nodes in contiguous blocks (`autonmi.runtime.assign_hosts`): with 6 on 3
  nodes, 2 per node. An uneven split gives the first nodes one more, the mini-app's node first; with
  fewer populations than nodes, some nodes get none. Each one's process runs on its node, and its
  engine's native backend keeps its `--workers` workers there (RHAPSODY's `hosts=`), so give each
  population its node's share of cores;
- RaDEX's dictionary has `store_managers` managers on every node;
- the MCP servers and the tool services run on the mini-app's node, with all their queues: each
  population puts its requests and gets its replies across the nodes. With the replies on the
  populations' own nodes, Dragon 0.15's TCP transport on those nodes stopped as their populations
  ended, and the run with it;
- `simulation_gpus` names each node's GPUs (below).

A population's task names its node in its `process_template` (a host policy, and `cwd`, so that
RHAPSODY starts it as a process of its own rather than in the mini-app's pool), until AsyncFlow's
placement keys can carry it. Several nodes need RHAPSODY's native backend with `hosts=` (rhapsody#169),
unless every population is GPU-only (`workers=0`): without it each population's backend would start its
CPU workers on every node, and the campaign refuses. On one node nothing is placed.

The run directory and the directory the mini-app starts in must be on a filesystem every node
shares: each population writes its records into the run directory from its own node, and starts in
the mini-app's directory (the `cwd` of its `process_template`). `--network-prefix` is a regular
expression of the network interfaces the nodes reach each other on:

```bash
dragon -w slurm -t tcp --network-prefix '^(ib|eth|en|bond)\w*$' examples/screening/miniapp.py \
    --runtime dragon --populations 6 --workers 12 --model openai --endpoints-file FLEET/endpoints ...
```

Every population still sends to every model server, with `1/populations` of each server's caps
(Flowgentic's `share`): see "Model servers across nodes" below.

`--model openai` calls the demo's model job (`jobs/model.sh`), once every server in its `endpoints`
answers: one Flowgentic `HTTPTransport` per server, with the demo's settings (temperature 0, 512 tokens,
thinking off), the demo's admission caps (`--cap-tokens`, `--cap-requests`), and the demo's recovery
(a server that goes away is waited for up to 30 minutes, its files read again after a requeue;
`autonmi.models`). The mini-app samples the servers' counters over the campaign (the demo's
`VllmSampler`) into `RUN/vllm/vllm.json`, and the run's checks compare them with Flowgentic's records.

### GPUs, and workers that die

- **Simulations on GPUs.** `CampaignConfig.simulation_gpus` names the simulations' GPUs on each node:
  None for CPUs; `"all"`, every GPU the job has on each node, when the model servers run in a job of
  their own; a list, the same GPUs on every node, those the model servers leave when they share the job;
  or a dict, `{node: "all" or a list}`, naming every node that runs populations. Ids are the job's on
  that node: positions in its `CUDA_VISIBLE_DEVICES` (or `ROCR_VISIBLE_DEVICES`), from 0, as Dragon
  lists them; those variables are per node, so GPU 0 of one node is not GPU 0 of another. The campaign
  shares each node's GPUs among the populations on that node (`autonmi.pools.split_gpus`): each gets
  every P-th GPU, or, with more populations than GPUs, one GPU that others share.
  `PopulationConfig.gpu_slots` is how many simulations run at once on each GPU.
  - Locally they run on `autonmi.pools.GpuPools`: a pool of spawned processes per GPU, whose workers see
    only their GPU, and each simulation goes to the GPU with the fewest in flight.
  - Under Dragon each population's task tools are pinned to its GPU on its node (`autonmi.pools.pinned`:
    a Dragon `Policy` naming the host, with `gpu_affinity`), so RHAPSODY's native backend runs them on pool workers it
    starts for that GPU, which see only it. A population of scripted agents may have several: its
    runner gives each new run to the GPU with the fewest of its runs in flight. A population of
    tool-calling agents takes one, until Flowgentic can place each call. Set `workers=0` when
    every simulation is on a GPU, so that no CPU workers start. Dragon must list the GPU (`Node.gpus`);
    where it finds none, it needs the CUDA runtime's unversioned `libcudart.so` on `LD_LIBRARY_PATH`.
  - Simulations on CPUs see no GPU when they run in processes of their own (under Dragon, and on a
    process pool): each task empties the GPU variables in its worker first (`autonmi.pools.without_gpus`),
    as Dragon gives its CPU workers every GPU of the job. On a thread pool they run in the agents'
    process, which the framework leaves as it is. An application's own process pool
    (`PopulationConfig.executor`) is treated the same, with a warning, since its simulations saw the
    job's GPUs before: give the population `gpus` to run them on GPUs.
- **A worker that dies** (killed for memory, a crash in native code) fails the simulations it was
  running, and the population counts them (`lost_tasks` in `population.json`; `autonmi.pools.lost`
  tells such a failure from a simulation's own).
  - Under Dragon, RHAPSODY's native backend fails only the dead worker's task, and replaces the worker.
  - Locally, a process pool breaks as a whole: every task in it then, running or queued, fails, so one
    death can lose many agents' tasks. A plain `ProcessPoolExecutor` then fails every later task too. The
    framework's pools replace themselves at the next task: `autonmi.pools.GpuPools` (one pool per GPU,
    so a death costs only its GPU's tasks), and `PopulationConfig.executor="autonmi.pools:spawn_pool"`
    for simulations on CPUs (`pool_replaced` counts the replacements).
  - A scripted agent's simulation whose worker died runs again, with the same call and arguments, up to
    `PopulationConfig.retries` times (2 by default), and the agent waits for that run; after the last, it
    fails with "its worker died in each of its runs". `PopulationConfig.max_retries` caps the runs again
    of the whole population (none by default). Its own errors are not run again. Every simulation
    must be safe to run again for the same call. Locally one death fails every task in its pool, so
    the other agents' tasks lost with it run again too, and count toward their calls' `retries` and the
    population's `max_retries`. The runner's stats count the lost tasks (`lost`, each once), the runs
    again (`rerun`), those out of runs (`lost_for_good`), and whether `max_retries` left one to fail
    (`max_retries_spent`); the rows' `tasks_failed` counts the lost runs. A tool-calling agent's model
    reads the failure instead, and may call again: `retries` and `max_retries` are for scripted agents.

### GPUs on one node and across nodes

`CUDA_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` describe the GPUs of one node, so a GPU id means
nothing on another node. So:

- `simulation_gpus` names each node's GPUs, as each node's job numbers them: a list is the same ids on
  every node, `"all"` every GPU Dragon lists on each node, and a dict names each node's. On one node
  (and locally) it is that node's.
- A node's GPUs are shared by the populations placed on that node, as `split_gpus` shares them.
- The pin names the node as well as the GPU (`Policy(placement=HOST_NAME, host_name=<node>,
  gpu_affinity=[i])`), so a simulation cannot run on another node under that id; the id is checked
  against what Dragon lists on that node.
- Locally, `GpuPools` uses the GPUs of the machine the mini-app runs on.

Across nodes this is tested on CPUs (see "Across nodes" above). GPUs on two nodes are not tested yet.

### The run's checks

| Check | What it compares |
|---|---|
| `telemetry_complete` | every part (the mini-app's engine, each population's) and component (Flowgentic's export, the rows, the servers' counters) complete |
| `telemetry_complete`, for Flowgentic's export | also Flowgentic's own check (`Export.check`): every process's metrics, no file cut short, and each fleet's `chat` spans against its calls (with sampled spans, never more spans than calls) |
| `simulation_tasks_match_the_application` | per population, the tasks its engine completed and failed (it runs only its agents' task tools) against those recorded for its agents; and the application's own `simulations`, where it gives them, agent by agent |
| `fleet_calls_match_the_rows` | the fleets' successful calls in Flowgentic's metrics and the model calls in the agents' rows: a call sent again after an outage counts once |
| `tokens_match_the_servers` | with `--model openai`: the prompt and generated tokens and the successful calls the fleets counted, against the servers' own counters (`Export.check_servers`); not compared when a server restarted or the model job moved in the run, whose counters then miss part of it |
| `every_agent_has_a_row`, `every_done_agent_has_its_result` | every agent has a row; no agent ended `done` without its result (`finished`), the failed, cancelled and interrupted ones named in the detail |
| the application's | for the screening benchmark: every agent verifies, the model calls are as scripted, the tensors go to the store and back |

The rows' verifier also counts the agents by how they ended (finished, done without a result, failed,
cancelled) into the run's report and `summary.json`. Of these, only an agent done without its result
fails the run (`every_done_agent_has_its_result`); whether failed or cancelled agents do is the
application's checks' call.

### Checking an application: the conformance kit

`autonmi.conformance` checks an application's agent definition against what AUTONMI expects of it, so a
new application can check itself before its first real run. The application gives a factory, a
top-level function of a number of agents and a run directory that returns its definition, set up for
its stub model, and the kit takes its name:

```python
from autonmi.conformance import conform

report = conform("my_app.autonmi:conformance_definition", run_dir=tmp_path, stable=("result",))
assert report.ok, report.text()
```

```bash
python -m autonmi.conformance autonmi.conformance.toy:definition --stable result
```

Each step runs in a process of its own that imports the factory by its name, as Dragon's processes do:

| Step | What it does |
|---|---|
| static | The definition's members; `agents()` gives the same unique ids on every call; the definition pickles and unpickles in a spawned process; `build` returns a `ToolAgent` or a `ScriptedAgent`; task functions live at a module's top level; the stub is a transport |
| one | The application as a workflow mini-app, one population, with its stub |
| two | The same in two populations |
| suspended | One population; every task tool made to suspend its agent; at most a quarter of the agents live at once |
| dragon | Two populations under Dragon, where Dragon is (`AUTONMI_DRAGON_TEST=1` on a node) |

Each run's directory is then checked: one row per agent with `agent_id` and `finished`, and no field
AUTONMI adds set by the application; under the stub, every agent ends `done` and `finished`;
`simulations` equal to the agent's completed tasks; each population's engine ran exactly its agents'
tasks, and the rows' task counts equal the kit's own records; two completed tasks run again with the
same arguments (a task must be safe to run again; skipped when no task completed); Flowgentic's
export complete (`flowgentic.telemetry`), its successful calls equal to the rows';
no agent in flight at the end; the run's `MiniApp` report complete, with a part per population, and
workflow-mini-apps' offline verifier agreeing; the report counting the agents by how they ended; the
application's checks and AUTONMI's; after
suspensions, nothing left in the store; and each agent's end and result (with the `stable` fields) the
same in every run. A failure says what was found, which clause of the contract it checks, and who
fixes it: the application, the framework, or either (a missing row or an unfinished agent is
"either" when the run itself failed). A step that outlasts its time is stopped with every process it
started, and its output is kept in the run's `kit-output.txt`.

It does not check real models, scale, resuming in another process, a worker that dies, or many nodes;
nor the rows of agents that fail or are cancelled (one row each, `simulations` counting the tasks
that completed), since under the stub every agent ends done.
`autonmi.conformance.toy` is a scripted application that conforms; `autonmi.apps.screening.conformance`
is screening's factory.

### What it needs

Flowgentic 0.6.0 (its loop, task tools on AsyncFlow, the public runner API and the telemetry reader;
tagged `v0.6.0`, not on PyPI), AsyncFlow with its joinable shutdown (radical.asyncflow#139, merged on
`main`), workflow-mini-apps' `MiniApp` for runs of many engines (radical-cybertools/workflow-mini-apps#49,
not merged yet), RHAPSODY's native Dragon backend (rhapsody#121, merged on `main`) and its telemetry, `opentelemetry-sdk`, and
`cloudpickle` for simulations on spawned processes (`PopulationConfig.executor`).
`requirements-framework.txt` pins the commits; the `framework` extra names the packages. The framework
needs neither LangGraph nor the demo's code: the demo's LangGraph agents are the `demo` extra, and
CI's `framework` job installs without it. The demo stays on `requirements-ci.txt` (`.[test,demo]`):
Flowgentic 0.6.0 changes the fleet API the demo uses, so the two need separate environments.

### Tests

`tests/test_autonmi.py`, `tests/test_autonmi_units.py`, `tests/test_scripted.py`,
`tests/test_conformance.py` and `tests/test_recovery.py`, in CI's `framework` job; they skip without the
framework's dependencies, as in the `unit` job. `tests/test_conformance.py` runs the kit on the toy and on
screening, which conform, and on definitions that each break one clause (`tests/broken_toys.py`), which it
must catch. `tests/test_scripted.py` runs a
toy scripted application through a population: the fan-out, steps that call the model, suspension, the
cap on live agents, simulations on spawned processes, the runner's refusals, and a campaign whose
populations fail or run out of time. The others run the example, the demo's tool path (4 MCP servers, a
tool service per population), the vLLM path against two fake servers (`tests/fake_vllm.py`: the
screening stub behind OpenAI's chat API, with vLLM's `/health` and counters), a model outage the fleet
waits out, and workflow-mini-apps' contract check on the example. `tests/test_recovery.py` kills a
simulation's worker, and runs simulations on GPUs (this machine's, or made-up ids when CUDA sees none),
with a toy application (`tests/recovery_toy.py`). The Dragon tests start their own runtime, so run them
on a node with Dragon, outside `dragon`; `AUTONMI_DRAGON_GPU=<id>` adds the GPU test, on a GPU Dragon
lists:

```bash
AUTONMI_DRAGON_TEST=1 python -m pytest -m dragon tests/test_autonmi.py tests/test_recovery.py
```

`AUTONMI_STACKS=<s>` writes every thread's stack every s seconds: in the mini-app's process
(`RUN/launcher-stacks.txt`), and under Dragon in a population's process once it has returned
(`RUN/populations/p<index>/stacks.txt`), where it should exit at once. It found a population's process
stuck at exit releasing a Dragon queue; populations now close their queues before they return,
whatever fails before, and RHAPSODY's native backend reports a function task on its result
(rhapsody#121).

### Runs

The first runs: one process with the stub at 1K and 10K agents, and end to end under Dragon with vLLM
at the demo's 1K setting, 1,000 of 1,000 agents identical to the demo's. Their records, with their job
scripts, are kept with the project's experiment records. `scripts/parity_screening.py` compares a run's
agents with the demo's, and `scripts/compare_e2e.py` puts the demo's and the framework's runs side by
side.

Not yet ported to the screening application: notes, the reasoning knob, the nudge, long tool results.
Not yet built: the services as AsyncFlow services, and on every node; population failures.

### Model servers across nodes

Each population is one process with one Flowgentic fleet over every model server, holding
`share = 1/populations` of each server's caps. Flowgentic gives a process `max(1, int(cap × share))`,
so across many processes the caps stop adding up:

| Populations | Cap per server | Each process gets | All processes, per server |
|---|---|---|---|
| 8 | 96 requests | 12 | 96, the cap |
| 100 | 256 | 2 | 200: the servers run at 78 % of their caps |
| 300 | 256 | 1 | 300: past the cap |

Flowgentic 0.7 is to fix both: exact shares, whose integer caps add up to the server's cap, and each
process routing to a subset of the servers, so that each server is shared by fewer processes, with
larger shares, and a population can prefer the servers on its own node. Until then the framework could
do part of it with today's API: give each population its own endpoints (`model.endpoints`), a subset of
the servers dealt out so that each server has the same number of populations, and its own exact caps
(`cap_requests`, `cap_tokens`) with `share=1.0`. That holds only when the servers split evenly among
the populations (Flowgentic's caps are one per fleet, the same for each of its servers), and a
population whose servers all go away cannot fall back on others. Not built.

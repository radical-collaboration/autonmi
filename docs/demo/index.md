# The screening benchmark

The demo (`autonmi.demo`, the `demo` extra) is AUTONMI's first code: a benchmark of agent workflows,
run with LangGraph agents on Flowgentic 0.5.1, RHAPSODY, RaDEX and Dragon. It is a parameterized
workload, not a mini-app: each agent has a model, tools (simulations and MCP) and memory, and a run
reports how many agents are working, waiting and making model requests over time, with time to
solution, throughput and resource use. The framework's screening application
(`autonmi.apps.screening`) runs the same workload on Flowgentic's loop, and is checked against it.

## The workflow

The default setting is a screening campaign: one agent per candidate, where a candidate is whatever
the campaign searches over (a material, a protein, a drug). Each agent tunes two parameters of its
candidate for the highest score:

1. it looks the candidate up on a reference-data server, an MCP tool reached through the tool service,
   and gets starting parameters;
2. it runs a simulation with them: a RHAPSODY task that runs for a drawn duration and writes its result
   tensor to the store. The agent suspends while it runs, its state in the store, and resumes when the
   task ends;
3. it analyzes the result: reads the tensor from the store, scores it, and gets the next parameters;
4. it simulates again until the analysis says the score has converged, at most 4 times;
5. it reports its best parameters and score to the store.

The model drives every step through tool calls. A final step ranks the candidates.

Results are synthetic but seeded: the score is a seeded function of the candidate and the parameters,
so every candidate's best score is known in advance and the run verifies itself. Every agent finishes,
its report lies within 5 % of its candidate's best, and it ran 1 to 4 simulations.

The candidates' domain is only vocabulary. The code uses a materials one: candidates are named
`mat-000123`, the two parameters are a synthesis temperature and a dopant fraction, and the reference
data is a related compound's. Those words appear in the prompt, the tools' arguments and the scoring
function (`autonmi.demo.workflow.physics`); the [knobs](knobs.md), not the domain, set the workload.

## Run it

In the demo's environment ([Getting started](../getting-started.md)), with the stub model and no
Dragon (the same code paths, with threads and a thread pool):

```bash
.venv/demo/bin/autonmi-launch --runtime local --agents 200 --sim-median 0.05 --no-burn
```

It ends with the run's checks and its summary, `runs/<run id>/summary.json`. Under Dragon and with
model servers, it runs as Slurm jobs: see [Running on Slurm](slurm.md).

## The system

| Package | What |
|---|---|
| `autonmi.demo.workflow` | the candidates and their seeded scoring function, the four tools (five with `--plan-calls`), the agent graph, the prompt, the stub model |
| `autonmi.demo.fleet` | the model fleet: a `ChatOpenAI` per vLLM replica behind Flowgentic's fleet client, with stable routing by thread id and admission per replica |
| `autonmi.demo.host` | an agent process on Flowgentic's agent host, with its own RHAPSODY session for simulations as Flowgentic task tools |
| `autonmi.demo.store` | the store, with Flowgentic's LangGraph checkpointer keeping the agents' state in it |
| `autonmi.demo.toolservice` | the tool service processes, the reference-data MCP servers, and a benchmark of the two |
| `autonmi.demo.telemetry` | agents in each state over time, loop lag, collector pauses, CPU and memory; the model servers' counters; the optional stream to the [live dashboard](../guides/live-dashboard.md) |
| `autonmi.demo.launch` | `autonmi-launch`: starts the store, the MCP servers and the tool services, checks the model fleet, starts the agent processes, runs the campaign, verifies, ranks, writes `summary.json`, tears down |

Everything but the model servers runs under one Dragon runtime. The demo shares the framework's store,
runtimes, tool service and model-server sampler (`autonmi.store`, `autonmi.runtime`,
`autonmi.toolservice`, `autonmi.vllm`).

## The framework's screening application

`autonmi.apps.screening` imports the demo's workload (its knobs, physics, prompt, simulation and
verification) and runs it as tool-calling agents on Flowgentic's loop, without LangGraph, as the
screening mini-app, `examples/screening/miniapp.py`. With the stub model its agents equal the demo's,
agent by agent:

```bash
python scripts/parity_screening.py DEMO_RUN_DIR FRAMEWORK_RUN_DIR
```

It compares each agent's simulations, model calls, report and end, and exits 0 when all match. The
runs on [Getting started](../getting-started.md)'s page match: 200 of 200 agents, 554 simulations and
1,708 model calls each. Under Dragon with vLLM, at the demo's 1,000-agent setting, 1,000 of 1,000
agents matched. `scripts/compare_e2e.py` puts a demo run and a framework run side by side, from their
files.

Not ported yet: notes, the reasoning knob, the nudge to an agent that ends without a report, and long
tool results.

## The old names

The demo was the `rascal` package. The old names still work, with a warning: `import rascal`,
`rascal-launch`, `jobs/rascal_launch.py`, and the `RASCAL_*` variables, read when the `AUTONMI_*` ones
are unset. They go away in a later release.

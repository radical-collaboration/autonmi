# Command line

The Python modules and the mini-app print their options with `--help`; `autonmi.assemble`, the
scripts and `jobs/submit` take the arguments shown.

## The screening mini-app

```bash
python examples/screening/miniapp.py [options]
```

Exit status 0 when every check passes and the telemetry is complete.

| Option | Default | What it sets |
|---|---|---|
| `--agents` | 100 | agents, one per candidate |
| `--seed` | 0 | the workload's seed |
| `--populations` | 1 | `CampaignConfig.populations` |
| `--workers` | 8 | simulation workers per population |
| `--runtime` | `local` | `local` or `dragon` |
| `--kill-grace` | RHAPSODY's, 2 s | under Dragon, how long a population's process may take to exit after its result |
| `--mcp-servers` | 4 | the application's MCP servers |
| `--toolservices` | 8 | tool services, at most one per population |
| `--lookup-calls`, `--sims-per-agent`, `--sim-median`, `--suspend-fraction`, `--no-burn` | the demo's | the workload: see [Knobs](../demo/knobs.md) |
| `--stub-latency` | 0 | seconds per stub model call |
| `--stagger-batch`, `--stagger-interval` | 100, 0.5 s | agents started per batch, and between batches |
| `--model` | `stub` | `stub`, or `openai` for model servers |
| `--endpoints-file`, `--api-key-file` | | the model servers' files; `--endpoints-file` is required with `--model openai` |
| `--model-name`, `--max-tokens` | `Qwen3-8B`, 512 | the served model, and tokens per reply |
| `--cap-tokens`, `--cap-requests` | 235,000, 96 | admission caps per replica |
| `--model-wait` | 1,800 s | how long to wait for the model servers to answer |
| `--vllm-interval` | 2 s | between samples of the servers' counters |
| `--span-ratio` | 0.1 | share of the agents whose spans are exported; 1: every span |
| `--metrics-interval` | 10 s | between metric exports |
| `--timeout` | none | seconds the populations may run, all together |
| `--no-rhapsody-telemetry` | | populations without RHAPSODY's telemetry |
| `--node-samplers` | `auto` | under Dragon, whether the populations' telemetry samples the nodes: `on`, `off`, or `auto`: on one node yes, across nodes no |
| `--reuse-event-loop` | | one event loop per worker thread (needs an unmerged RHAPSODY change) |
| `--run-dir` | `runs/screening-<agents>-<time>` | the run directory; it must be new or empty |

## The conformance kit

```bash
python -m autonmi.conformance MODULE:FACTORY [options]
```

Exit status 0 when every check holds. See [Write an application](../guides/write-an-application.md).

| Option | Default | What it sets |
|---|---|---|
| `--agents` | 24 | agents per run |
| `--runs` | `one,two,suspended,dragon` | which runs; the static checks always run |
| `--dragon` | `auto` | `auto`: the Dragon run where Dragon is; `on`: required; `off` |
| `--stable FIELD` | | a row field that must be the same in every run; repeat for more |
| `--workers` | 4 | simulation workers per population |
| `--timeout` | 600 s | per run |
| `--population` | `{}` | more `PopulationConfig` fields, as JSON |
| `--script` | | the application's mini-app script, for workflow-mini-apps' shape check |
| `--run-dir` | a new temporary directory | where the runs and `conformance.json` go |

## A run's report and summary

```bash
python -m autonmi.assemble RUN_DIR
python -m wfMiniAPI.verify RUN_DIR/launcher
```

`autonmi.assemble` writes `summary.json`, prints its headline and each check, and exits 0 when every
check passes. `wfMiniAPI.verify` is workflow-mini-apps' own verifier of the run's report. See
[Telemetry and checks](../concepts/telemetry.md).

## Scripts

| Command | What it does |
|---|---|
| `python scripts/parity_screening.py RUN_A RUN_B` | compares two screening runs, the demo's or the mini-app's, agent by agent; exit 0 when every agent matches |
| `python scripts/compare_e2e.py DEMO_RUN FRAMEWORK_RUN [DEMO_FLEET FRAMEWORK_FLEET]` | puts a demo run and a framework run side by side, in Markdown and JSON |

## The demo

| Command | What it does |
|---|---|
| `autonmi-launch [options]` | a campaign of the demo: see [The screening benchmark](../demo/index.md) and [Knobs](../demo/knobs.md) |
| `jobs/submit JOB ...` | the demo's Slurm jobs (`model`, `campaign`, `test`, `bench`, `stub-model`): see [Running on Slurm](../demo/slurm.md) |
| `python -m autonmi.demo.workflow.stub_server --fleet DIR` | stub model servers that answer as vLLM does: see [Model servers](../guides/model-servers.md) |
| `python -m autonmi.demo.launch.rate`, `python -m autonmi.demo.launch.size` | the rate probe and the sizing: see [Measuring a run](../demo/measuring.md) |
| `python -m autonmi.demo.toolservice.bench` | the MCP lookup benchmark |
| `live/stack.sh COMMAND` | the live dashboard's stack: see [Live dashboard](../guides/live-dashboard.md) |

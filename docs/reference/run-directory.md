# The run directory

Each run writes everything into its run directory, `CampaignConfig.run_dir`. A campaign refuses a
directory that already holds a run. Under Dragon across nodes it must be on a filesystem every node
shares.

The screening mini-app's run with model servers, locally, with one population (`p000`) shown:

```text
RUN/
├── campaign.json                 the application, its knobs, the campaign's configuration
├── summary.json                  the run's summary (autonmi.assemble)
├── launcher/                     the mini-app engine's RHAPSODY checkpoint, and the run's MiniApp
│   ├── <session>.telemetry.jsonl
│   ├── <session>.parts/          each population's part, as it reported
│   ├── <session>.wfminiapi.manifest.json
│   └── <session>.wfminiapi.report.json   the run's report: parts, components, checks
├── populations/
│   └── p000/
│       ├── population.json       the population's stats
│       ├── rhapsody/             its engine's RHAPSODY checkpoint, and its MiniApp report
│       └── <session>/            AsyncFlow's working files
├── app/
│   ├── agents-p000.jsonl         one row per agent of population p000
│   ├── checks.json               the application's checks and the campaign's
│   └── ranking.json              the screening mini-app's ranking
├── otel/                         Flowgentic's export: metrics.jsonl, spans.jsonl
├── services/                     the MCP servers' logs; each tool service's stats and call times
└── vllm/vllm.json                the model servers' counters over the run, with model servers only
```

Under Dragon, Flowgentic's export is one directory per population, `otel/p000/`, and the assembly
merges them.

## Files written only when something goes wrong

| File | When |
|---|---|
| `app/failure.json` | a population failed, or the run outlasted `timeout_s`: which failed, which were cancelled, timed out, or still running after the grace |
| `campaign-stacks.txt` | the run outlasted `timeout_s`: every thread's stack in the mini-app's process |
| `app/workflow-error.txt` | the screening mini-app's workflow raised: the traceback, written before the teardown |
| `launcher-stacks.txt` | the screening mini-app, with `AUTONMI_STACKS` set |
| `populations/p000/stacks.txt` | a population under Dragon, with `AUTONMI_STACKS` set |

## `summary.json`

| Key | What it holds |
|---|---|
| `application`, `populations`, `nodes` | what ran, and where |
| `agents`, `agents_by_end` | the agents, and how they ended: finished, done without a result, failed, cancelled, interrupted |
| `simulations`, `model_calls` | totals |
| `simulations_span_s`, `simulations_per_s`, `model_calls_per_s` | over the span from the first event in the populations' RHAPSODY checkpoints to the last completed task |
| `agent_seconds_by_state`, `agent_states_over_time` | from Flowgentic's export: agents working, waiting and making model requests |
| `flowgentic_export`, `model_servers` | the counts the export's and the servers' verifiers found |
| `per_population` | each population's node, the nodes its workers could use, its tasks, and its simulations as the engine and the application counted them |
| `checks` | every check, with `ok` and its detail |
| `exit_hint`, `ok` | 0 and true when the telemetry is complete and every check passes |

## A row

Each line of `app/agents-p<index>.jsonl` is one agent: the application's fields (`agent_id`,
`finished`, optionally `simulations`, and its own), then AUTONMI's: `status`, `error`, `t_start`,
`t_end`, `suspensions`, `model_calls`, `model_wait_s`, `model_service_s`, `tasks_ok`,
`tasks_failed`, `tasks_cancelled`, `tasks_refused`. See [Agent definitions](../concepts/agents.md).

## The demo's run directory

`autonmi-launch` writes `RUN/summary.json`, and its per-agent records, state counts and logs to
`RUN/raw/`. Its summary has the [characterization](../demo/measuring.md).

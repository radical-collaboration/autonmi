# The mini-app

A mini-app is an AsyncFlow application in the shape workflow-mini-apps defines: its script builds the
engine and its telemetry, attaches a `MiniApp` to them, runs its workflow inside the `MiniApp`, and
owns the shutdown. AUTONMI does not take over the script. A `Campaign` adds the application's
populations of agents to the engine's graph, one node each, and registers what the run must check
with the `MiniApp`.

## How a campaign runs

![How a campaign runs under Dragon: populations as Dragon processes across nodes, and their calls to the store, the model servers and the tool services](../images/execution.svg)

--8<-- "README.md:execution"

## A campaign's life

```python
campaign = Campaign(flow, definition, CampaignConfig(run_dir=...), app=app)
await campaign.start_services()  # the store, the application's MCP servers, the tool services
results = await campaign.run()  # one AsyncFlow node per population; every agent to its end
await campaign.stop_services()
ok = campaign.check()  # the application's checks and the campaign's, into the run's report
await campaign.close()  # the store, the runtime's processes, the OpenTelemetry export
```

- `Campaign(...)` refuses a run directory that already holds a run, and an unknown runtime, with
  `ValueError`. It writes `campaign.json` (the application, its knobs, the configuration), and gives
  the `MiniApp` the run's parameters. Locally, unless `telemetry=None`, it configures Flowgentic's
  OpenTelemetry export in this process, into `otel/`. A process is configured once: when the script
  or an earlier campaign configured it, the campaign warns and leaves it, and the run checks an
  export only if the script wrote one into `otel/`. Under Dragon each population configures its own,
  in its own process.
- `start_services()` first refuses most settings that cannot run (nodes and GPUs, see
  [Placement](placement.md)), so nothing has started when it raises. Then it starts the
  [services](services.md), and raises `TimeoutError` if the tool services are not ready within
  `service_timeout_s`. A few settings are refused later, in a population's process, once the
  services and the other populations have started: see [Placement](placement.md).
- `run()` splits `definition.agents()` in order into `CampaignConfig.populations` contiguous parts; the
  first parts get one agent more when the split is uneven. Each part runs as one population: an
  AsyncFlow block in this process locally, an AsyncFlow function task in a Dragon process of its own
  under Dragon. It returns the populations' results, in order. The populations run as one: when one
  fails, `run()` raises `RuntimeError`, and past `timeout_s` `TimeoutError` (see
  [Failures](failures.md)).
- `stop_services()` stops the tool services, writes their stats into the run's `services/`, then
  stops the application's MCP servers.
- `check()` runs the application's `verify` and the campaign's own checks, writes `app/checks.json`,
  registers the run's components and checks with the `MiniApp`, and returns whether every check
  passed.
- `close()` stops what is still running, whatever failed before, and shuts down the OpenTelemetry
  export the campaign configured. Call it in a `finally`.

Each call's contract, what it raises and what it writes, is in the
[API reference](../api/autonmi/campaign.md).

After `run()` the workflow goes on as any AsyncFlow application: the script below counts the agents
in an ordinary function task of the mini-app's engine.

## The script

A complete mini-app, with the conformance kit's toy application. It runs on a laptop:

<!-- fmt: off -->
```python
--8<-- "docs/examples/toy_miniapp.py"
```
<!-- fmt: on -->

```bash
python docs/examples/toy_miniapp.py runs/toy-miniapp
```

`app.verify()` checks every part, component and check of the run, and `assemble` writes the
run's summary from the verified report. See [Telemetry and checks](telemetry.md).

The example mini-app, `examples/miniapp.py`, has the same shape. It runs any application by its
factory, with options for the runtime, the model servers and the telemetry: see
[the command line](../reference/cli.md).

## Rules

- The script owns the engine. Under Dragon the mini-app's engine runs on RHAPSODY's native Dragon
  backend, which starts each population as a process of its own.
- A run directory holds one run. Give each run a new one.
- `app` may be None: the populations then verify their own telemetry, and the campaign adds the check
  `population_telemetry_complete`. Nothing assembles the run.
- The tool services and MCP servers are not AsyncFlow services yet: they become services of the
  graph once a backend implements service readiness.

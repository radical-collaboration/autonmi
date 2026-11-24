# Getting started

This page installs AUTONMI's two Python environments and runs a campaign on a laptop, with a stub
model and no Dragon. You need Python 3.12, [uv](https://docs.astral.sh/uv/) and git.

## Two environments

The framework and the demo pin different Flowgentic releases, whose fleet APIs differ, so they
install into separate environments:

| Environment | Requirements | Extra | Flowgentic | Runs |
|---|---|---|---|---|
| Framework | `requirements-framework.txt` | `framework` | 0.6.0 | `autonmi`, the mini-app in `examples/` |
| Demo | `requirements-ci.txt` | `demo` | 0.5.1 | `autonmi.demo`, `autonmi-launch` |

The framework's environment has no LangGraph, and the framework does not import the demo. The demo
uses the framework's store, runtimes, tool service and model-server sampler (`autonmi.store`,
`autonmi.runtime`, `autonmi.toolservice`, `autonmi.vllm`), which load in both environments.

## Install the framework

From the repository's root. workflow-mini-apps installs from a clone, as in CI, whose tests also
check the examples' shape:

```bash
git clone https://github.com/radical-cybertools/workflow-mini-apps ../workflow-mini-apps
git -C ../workflow-mini-apps checkout 57a886ac81ccc3c805ea9f0b64b1da262e02ceb3
uv venv --python 3.12 .venv/framework
uv pip install --python .venv/framework/bin/python \
    -r requirements-framework.txt -e ../workflow-mini-apps -e '.[test,framework]'
```

`requirements-framework.txt` pins what is not released yet, and the `git checkout` above pins
workflow-mini-apps:

| Package | Pinned at | Why |
|---|---|---|
| Flowgentic | tag `v0.6.0` (not on PyPI) | the agent loop, task tools on AsyncFlow, the runner API, the telemetry reader |
| AsyncFlow | a commit of `main` | the joinable shutdown |
| RHAPSODY | a commit of `main` | the native Dragon backend, and the telemetry of each engine |
| workflow-mini-apps | a commit of `main` | `MiniApp` for runs of many engines |
| `opentelemetry-sdk`, `cloudpickle` | released | the OpenTelemetry export; simulations on spawned processes |

Dragon is not in the requirements: install it where you run under Dragon. The framework was tested
with Dragon 0.15.

## A first run

A campaign of the conformance kit's toy application, 100 agents in two populations, with its stub
model (`docs/examples/toy_campaign.py`). Each agent asks the model how many numbers to double, doubles
them as tasks on its population's AsyncFlow engine, and reports their sum:

<!-- fmt: off -->
```python
--8<-- "docs/examples/toy_campaign.py"
```
<!-- fmt: on -->

```bash
.venv/framework/bin/python docs/examples/toy_campaign.py
```

It takes a second or two and ends with `checks pass: True`. On a machine without NVIDIA's management
library, RHAPSODY first warns that its GPU metrics are disabled; the run is not affected. The run
directory, `runs/toy`, holds one run: remove it before you run the script again.

## A mini-app

The example mini-app runs an application as a workflow mini-app, with the run's report
(workflow-mini-apps' `MiniApp`). Its default application is the kit's tool-calling toy, whose agents
look a number up on an MCP server, double it and the next ones as tasks, and report their sum:

```bash
.venv/framework/bin/python examples/miniapp.py --agents 200 --populations 2
```

It takes a few seconds and ends with:

```text
[miniapp] checks pass; telemetry complete; runs/miniapp-200-20261125T004240
[miniapp] assembled: 200 agents, 700 simulations, 1300 model calls; checks pass
```

The exit status is 0 when every check passes and the telemetry is complete.
[The run directory](reference/run-directory.md) describes what the run wrote, and
[the command line](reference/cli.md) the mini-app's options.

Read the run's summary again from its report, and verify the report with workflow-mini-apps'
verifier:

```bash
.venv/framework/bin/python -m autonmi.assemble runs/miniapp-200-20261125T004240
.venv/framework/bin/python -m wfMiniAPI.verify runs/miniapp-200-20261125T004240/launcher
```

## Run the tests

The framework's tests, as CI's `framework` job runs them. The Dragon tests skip without Dragon:

```bash
.venv/framework/bin/python -m pytest -q -rs tests/test_autonmi.py tests/test_autonmi_units.py \
    tests/test_scripted.py tests/test_contract.py tests/test_conformance.py tests/test_recovery.py \
    tests/test_nodes.py tests/test_shared.py
```

## Install the demo

```bash
uv venv --python 3.12 .venv/demo
uv pip install --python .venv/demo/bin/python -r requirements-ci.txt -e '.[test,demo]'
.venv/demo/bin/python -m pytest -q
.venv/demo/bin/autonmi-launch --runtime local --agents 200 --sim-median 0.05 --no-burn
```

`pytest -q` runs the demo's tests and a local campaign; most of the framework's tests skip in this
environment.
`autonmi-launch` writes its run under `runs/` (or `--runs-dir`, or `$AUTONMI_RUNS`). See
[The demo](demo/index.md).

## Next

- [The mini-app](concepts/miniapp.md): what a mini-app's script does.
- [Write an application](guides/write-an-application.md): your own agents, checked with the
  conformance kit.

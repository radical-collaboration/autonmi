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

The framework's environment has no LangGraph. Its core modules do not import the demo; the screening
application (`autonmi.apps.screening`) imports the demo's workload, which loads without LangGraph. The
demo uses the framework's store, runtimes, tool service and model-server sampler (`autonmi.store`,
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

The screening mini-app runs 200 agents in two populations. Each agent looks up its candidate on an
MCP server, simulates two or three times, and reports. The stub model answers as a model following
the workflow would. `--no-burn` makes each simulation sleep instead of spinning a CPU, for a median
of 0.05 s:

```bash
.venv/framework/bin/python examples/screening/miniapp.py --agents 200 --populations 2 --sim-median 0.05 --no-burn
```

It takes a few seconds and ends with:

```text
[screening] checks pass; telemetry complete; runs/screening-200-20261124T212141
[screening] assembled: 200 agents, 554 simulations, 1708 model calls; checks pass
```

On a machine without NVIDIA's management library, RHAPSODY first warns that its GPU metrics are
disabled; the run is not affected. The exit status is 0 when every check passes and the telemetry is
complete. [The run directory](reference/run-directory.md) describes what the run wrote.

Read the run's summary again from its report, and verify the report with workflow-mini-apps'
verifier:

```bash
.venv/framework/bin/python -m autonmi.assemble runs/screening-200-20261124T212141
.venv/framework/bin/python -m wfMiniAPI.verify runs/screening-200-20261124T212141/launcher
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

- [The mini-app](concepts/miniapp.md): what the example's script does.
- [Write an application](guides/write-an-application.md): your own agents, checked with the
  conformance kit.

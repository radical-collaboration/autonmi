# Getting started

This page installs AUTONMI and runs a campaign on a laptop, with a stub model and no Dragon. You need
Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and git.

## Install

AUTONMI is on PyPI:

```bash
pip install autonmi-py
```

To run the examples and the tests on this page, install from a clone of the repository instead. From
its root:

```bash
uv venv --python 3.12
uv pip install -r requirements.txt -e '.[test]'
```

`requirements.txt` pins these versions, all from PyPI:

| Package | Pinned at | Why |
|---|---|---|
| Flowgentic | 0.7.2 | the agent loop, task tools on AsyncFlow, the runner API, the telemetry reader, the loop's store calls off the event loop, and its import with `opentelemetry-api` 1.46 |
| AsyncFlow | 0.8.0 | the joinable shutdown |
| RHAPSODY | 0.8.0 | the native Dragon backend with `hosts=`, and the telemetry of each engine |
| Workflow Mini-Apps | 0.3.0 | `MiniApp` for runs of many engines |
| `opentelemetry-sdk`, `cloudpickle` | released | the OpenTelemetry export; simulations on spawned processes |

The conformance kit's check of a mini-app script's shape needs Workflow Mini-Apps from a clone, as CI
installs it. Without one, that check is skipped:

```bash
git clone https://github.com/radical-cybertools/workflow-mini-apps ../workflow-mini-apps
git -C ../workflow-mini-apps checkout v0.3.0
uv pip install --no-deps -e ../workflow-mini-apps
```

Runs under Dragon need Dragon and RaDEX, which are in neither AUTONMI's dependencies nor the
requirements: install them where you run under Dragon. Dragon is on PyPI (`pip install dragonhpc`);
AUTONMI was tested with Dragon 0.15. RaDEX is not on PyPI: install it from its source, as
[its README](https://github.com/radical-cybertools/radex#installation) says.

For [calls between agents](concepts/calls.md), install a2a-hpc, which is not on PyPI either; it needs
access to its repository:

```bash
uv pip install -r requirements-calls.txt
```

For [remote-side agents](concepts/remote-agents.md), experimental, install RHAPSODY's agent contract
and Flowgentic's runner for remote agents, without their dependencies. They are commits, not releases,
that replace the releases' code, so give them an environment of their own. RHAPSODY's commit reports
the release's version, so force the reinstall:

```bash
uv pip install --no-deps --reinstall -r requirements-remote.txt
```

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
.venv/bin/python docs/examples/toy_campaign.py
```

It takes a second or two and ends with `checks pass: True`. On a machine without NVIDIA's management
library, RHAPSODY first warns that its GPU metrics are disabled; the run is not affected. The run
directory, `runs/toy`, holds one run: remove it before you run the script again.

## A mini-app

The example mini-app runs an application, with the run's report (Workflow Mini-Apps'
`MiniApp`). Its default application is the kit's tool-calling toy, whose agents
look a number up on an MCP server, double it and the next ones as tasks, and report their sum:

```bash
.venv/bin/python examples/miniapp.py --agents 200 --populations 2
```

It takes a few seconds and ends with:

```text
[miniapp] checks pass; telemetry complete; runs/miniapp-200-20261125T004240
[miniapp] assembled: 200 agents, 700 simulations, 1300 model calls; checks pass
```

The exit status is 0 when every check passes and the telemetry is complete.
[The run directory](reference/run-directory.md) describes what the run wrote, and
[the command line](reference/cli.md) the mini-app's options.

Read the run's summary again from its report, and verify the report with Workflow Mini-Apps'
verifier:

```bash
.venv/bin/python -m autonmi.assemble runs/miniapp-200-20261125T004240
.venv/bin/python -m wfMiniAPI.verify runs/miniapp-200-20261125T004240/launcher
```

## Run the tests

As CI runs them. The Dragon tests skip without Dragon:

```bash
.venv/bin/python -m pytest -q -rs
```

## Next

- [The mini-app](concepts/miniapp.md): what a mini-app's script does.
- [Write an application](guides/write-an-application.md): your own agents, checked with the
  conformance kit.

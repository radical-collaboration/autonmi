# AUTONMI

AUTONMI (AUtonomous Task OrchestratioN MIddleware) is layered middleware for running very large numbers of AI agents alongside HPC simulations. At the top (L3), agents written in frameworks such as LangGraph or OpenClaw drive a workflow and communicate with each other via distributed A2A. FlowGentic (L2) connects those agents to the execution layer: it translates their requests and handles proxying, load balancing, and batching. RHAPSODY (L1) runs the work at scale. It handles both conventional execution (processes and MPI) and distributed model serving. Dragon-HPC is the runtime underneath for distributed execution and communication. RaDEX spans all three layers and provides in-memory distributed data exchange among agents, workflows, and the runtime. 


AUTONMI runs populations of agents as nodes of an AsyncFlow application's graph, at HPC scale. An
application gives an agent definition. AUTONMI runs its agents in populations on Flowgentic's agent
host, on RHAPSODY, RaDEX and Dragon. Each population has an AsyncFlow engine of its own for its
agents' simulations. A run in a workflow mini-app checks itself across Flowgentic's telemetry, the
application's records and, when it samples them, the model servers' counters.

## Status

Experimental, version 0.1.0; the API will change. Tested locally, and under Dragon on one node and
across nodes, on CPUs and GPUs. It needs unreleased commits of Flowgentic, AsyncFlow, RHAPSODY and
workflow-mini-apps, pinned below and in `requirements-framework.txt`. The repository also holds the demo
(`autonmi.demo`), the screening benchmark with LangGraph agents.

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository's root:

```bash
git clone https://github.com/radical-cybertools/workflow-mini-apps ../workflow-mini-apps
git -C ../workflow-mini-apps checkout 57a886ac81ccc3c805ea9f0b64b1da262e02ceb3
uv venv --python 3.12 .venv/framework
uv pip install --python .venv/framework/bin/python \
    -r requirements-framework.txt -e ../workflow-mini-apps -e '.[test,framework]'
```

The demo needs an environment of its own: see [Getting started](docs/getting-started.md).

## Example

A campaign of the conformance kit's toy application, 100 agents in two populations, on a laptop
(`docs/examples/toy_campaign.py`):

```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

from radical.asyncflow import WorkflowEngine
from rhapsody.backends import ConcurrentExecutionBackend

from autonmi import Campaign, CampaignConfig
from autonmi.conformance.toy import Toy


async def main() -> bool:
    """Run the campaign, and return whether every check passes."""
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(4))
    flow = await WorkflowEngine.create(backend=backend, work_dir="runs/toy")  # AsyncFlow's files, in the run
    campaign = Campaign(flow, Toy(agents=100), CampaignConfig(run_dir="runs/toy", populations=2))
    try:
        await campaign.start_services()
        await campaign.run()
        await campaign.stop_services()
        return campaign.check()
    finally:
        await campaign.close()
        await flow.shutdown()


if __name__ == "__main__":
    print("checks pass:", asyncio.run(main()))
```

```bash
.venv/framework/bin/python docs/examples/toy_campaign.py
```

A run directory holds one run: remove `runs/toy` before you run it again.

## Documentation

The documentation is in `docs/`, built with MkDocs:

```bash
uv venv --python 3.12 .venv/docs
uv pip install --python .venv/docs/bin/python -r docs/requirements.txt
.venv/docs/bin/mkdocs serve
```

- [Getting started](docs/getting-started.md): the two environments and a first run.
- [Concepts](docs/concepts/miniapp.md): the mini-app, populations, agent definitions, services,
  placement, failures, telemetry and checks.
- [Guides](docs/guides/write-an-application.md): writing an application, Dragon, model servers, GPUs.
- [The demo](docs/demo/index.md): the screening benchmark and its job scripts.
- [Reference](docs/reference/cli.md): the command line, settings, the run directory, the API.

## License

MIT: see [LICENSE](LICENSE).

"""The toy application as a workflow mini-app: the script owns the engine, its telemetry and MiniApp.

Run it with a new run directory: `python docs/examples/toy_miniapp.py runs/toy-miniapp`.
"""

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor

from radical.asyncflow import WorkflowEngine
from rhapsody.backends import ConcurrentExecutionBackend
from wfMiniAPI.api import MiniApp

from autonmi import Campaign, CampaignConfig
from autonmi.assemble import assemble
from autonmi.conformance.toy import Toy


async def workflow(flow, app, run_dir: str) -> bool:
    """Add the populations to the graph, one node each, then an ordinary AsyncFlow task after them."""
    campaign = Campaign(flow, Toy(agents=100), CampaignConfig(run_dir=run_dir, populations=2), app=app)
    try:
        await campaign.start_services()  # the store, the application's MCP servers, the tool services
        results = await campaign.run()  # one AsyncFlow node per population; every agent to its end
        await campaign.stop_services()

        @flow.function_task
        async def count(agents: list[int]) -> int:  # an ordinary task of the mini-app's engine
            return sum(agents)

        print("agents:", await count([r.agents for r in results]))
        return campaign.check()  # the application's checks and the campaign's, into the run's report
    finally:
        await campaign.close()  # the store, the runtime's processes, the OpenTelemetry export


async def main(run_dir: str) -> int:
    """Run the mini-app into `run_dir`, and return its exit status."""
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(4))
    flow = await WorkflowEngine.create(backend=backend, work_dir=run_dir)
    telemetry = await flow.start_telemetry(checkpoint_path=f"{run_dir}/launcher")
    app = MiniApp(flow, telemetry)
    ok = False
    try:
        async with app, flow.workflow_scope("toy"):
            ok = await workflow(flow, app, run_dir)
    finally:
        try:
            await flow.shutdown()
        finally:
            await telemetry.stop()
            app.verify()  # every part, component and check of the run
    return 0 if ok and app.report.exit_hint == 0 else 1


if __name__ == "__main__":
    run_dir = sys.argv[1]
    rc = asyncio.run(main(run_dir))
    summary = assemble(run_dir)  # writes summary.json
    print("checks pass:", summary["ok"])
    sys.exit(rc or (0 if summary["ok"] else 1))

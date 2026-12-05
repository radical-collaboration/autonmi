"""A mini-app whose populations are remote-side, on RHAPSODY's echo engine: `python remote_miniapp.py RUN_DIR`.

As `docs/examples/toy_miniapp.py`, with the campaign's OpenTelemetry export and the run's `MiniApp`,
so that the run's own checks and its summary (`autonmi.assemble`) see remote-side rows. Flowgentic's
owner of remote agents is Flowgentic's own runner where it is installed, else the stand-in in
`remote_owner.py`. It prints the run's summary as JSON, and exits 0 when the run's checks pass.
"""

import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor

try:
    import flowgentic.remote  # noqa: F401
except ImportError:
    import remote_owner

    sys.modules["flowgentic.remote"] = remote_owner

from radical.asyncflow import WorkflowEngine
from remote_toys import Echoes
from rhapsody.backends import ConcurrentExecutionBackend
from wfMiniAPI.api import MiniApp

from autonmi import Campaign, CampaignConfig, PopulationConfig
from autonmi.assemble import assemble
from autonmi.remote import RemoteAgents

ECHO = "rhapsody.testing.echo_agent:EchoAgentBackend"


async def main(run_dir: str) -> bool:
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(4))
    flow = await WorkflowEngine.create(backend=backend, work_dir=run_dir)
    telemetry = await flow.start_telemetry(checkpoint_path=f"{run_dir}/launcher")
    app = MiniApp(flow, telemetry)
    ok = False
    try:
        async with app, flow.workflow_scope("remote"):
            population = PopulationConfig(workers=2, stagger_interval_s=0.0, remote=RemoteAgents(engine=ECHO))
            config = CampaignConfig(run_dir=run_dir, populations=2, population=population)
            campaign = Campaign(flow, Echoes(6, nudge=("a2",)), config, app=app)
            try:
                await campaign.start_services()
                await campaign.run()
                await campaign.stop_services()
                ok = campaign.check()
            finally:
                await campaign.close()
    finally:
        try:
            await flow.shutdown()
        finally:
            await telemetry.stop()
            app.verify()
    return ok and app.report.exit_hint == 0


if __name__ == "__main__":
    run_dir = sys.argv[1]
    ok = asyncio.run(main(run_dir))
    summary = assemble(run_dir)
    print(json.dumps(summary, default=str))
    sys.exit(0 if ok and summary["ok"] else 1)

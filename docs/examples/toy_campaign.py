"""The smallest campaign: the conformance kit's toy application, 100 agents in 2 populations."""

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

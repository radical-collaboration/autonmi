"""The toy on two GPUs: one pool of spawned workers per GPU, each worker seeing only its GPU."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

from radical.asyncflow import WorkflowEngine
from rhapsody.backends import ConcurrentExecutionBackend

from autonmi import Campaign, CampaignConfig
from autonmi.conformance.toy import Toy
from autonmi.population import PopulationConfig


async def main() -> bool:
    """Run the campaign on GPUs 0 and 1, and return whether every check passes."""
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(4))
    flow = await WorkflowEngine.create(backend=backend, work_dir="runs/toy-gpus")
    config = CampaignConfig(
        run_dir="runs/toy-gpus",
        populations=2,
        simulation_gpus=[0, 1],  # population 0 gets GPU 0, population 1 GPU 1
        population=PopulationConfig(gpu_slots=2),  # two simulations at once on each GPU
    )
    campaign = Campaign(flow, Toy(agents=20), config)
    try:
        await campaign.start_services()
        await campaign.run()
        await campaign.stop_services()
        return campaign.check()
    finally:
        await campaign.close()
        await flow.shutdown()


if __name__ == "__main__":  # the GPU pools spawn processes, which import this module
    print("checks pass:", asyncio.run(main()))

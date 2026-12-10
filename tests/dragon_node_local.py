"""Check real Dragon host routing and queue placement without GPUs or model weights.

Run over an allocation: python -m dragon python dragon_node_local.py REPORT ENGINE.
Needs RHAPSODY's fake_agent_pipeline module on PYTHONPATH. Every model request
asserts that its chosen queue belongs to the requesting agent's execution host.
"""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import traceback
from pathlib import Path
from typing import ClassVar


class HostCheckedQueue:
    """Reject model requests routed to a different host before forwarding them."""

    def __init__(self, wrapped, host):
        self.wrapped, self.host = wrapped, host

    def put(self, request, block=True, timeout=None):
        from dragon.native.machine import current

        actual = current().hostname
        if actual != self.host:
            raise RuntimeError(f"agent on {actual} called inference queue on {self.host}")
        return self.wrapped.put(request, block, timeout)


def check_queue_host(wrapped, report):
    """Inspect channel memory from a process explicitly placed on the target host."""
    from dragon.native.machine import current

    report.put({"host": current().hostname, "queue_local_on_host": wrapped._main_channel.get_pool().is_local})


class LocalFakeInference:
    """Run a fake model on its configured host and verify the actual queue channel's node."""

    placements: ClassVar[list[dict]] = []

    def __init__(self, config, input_queue):
        self.config, self.input_queue = config, input_queue

    def initialize(self):
        import fake_agent_pipeline as fake
        from dragon.globalservices.channel import query
        from dragon.infrastructure.policy import Policy
        from dragon.native.machine import Node, System
        from dragon.native.process import Process
        from dragon.native.queue import Queue

        node = Node(System().nodes[self.config.hardware.node_offset])
        channel = query(self.input_queue._main_channel.cuid)
        policy = Policy(placement=Policy.Placement.HOST_NAME, host_name=node.hostname)
        self.done = Queue()
        from dragon_node_local import check_queue_host as inspect_host

        probe = Process(target=inspect_host, args=(self.input_queue, self.done), policy=policy)
        probe.start()
        placement = self.done.get(timeout=30)
        probe.join(timeout=30)
        if placement["host"] != node.hostname or not placement["queue_local_on_host"]:
            raise RuntimeError(f"Input queue is not local to its inference host: {placement}")
        self.placements.append({**placement, "channel_node_index": channel.node})
        self.process = Process(target=fake.serve, args=(self.input_queue, self.done, fake.STREAMING), policy=policy)
        self.process.start()

    def destroy(self):
        import fake_agent_pipeline as fake

        self.input_queue.put(fake.STOP)
        try:
            self.report = self.done.get(timeout=30)
        except queue.Empty:
            self.report = None
        self.process.join(timeout=30)
        if self.process.is_alive:
            self.process.kill()
        self.done.destroy()
        self.input_queue.destroy()


async def run(engine, output):
    from concurrent.futures import ThreadPoolExecutor

    from dragon.native.machine import Node, System
    from radical.asyncflow import WorkflowEngine
    from remote_toys import Echoes
    from rhapsody.backends import ConcurrentExecutionBackend
    from rhapsody.backends.ai import vllm

    from autonmi import Campaign, CampaignConfig
    from autonmi.population import PopulationConfig
    from autonmi.remote import Pipeline, RemoteAgents

    hosts = [Node(node).hostname for node in System().nodes]
    original = vllm.DragonVllmInferenceBackend

    class CheckedBackend(original):
        def input_queue(self):
            # Batch workers must import the queue wrapper by a stable module name.
            from dragon_node_local import HostCheckedQueue as QueueForHost

            return QueueForHost(super().input_queue(), self.input_queue_policy.host_name)

    # AUTONMI imports this symbol on demand, after the replacement.
    vllm.DragonVllmInferenceBackend = CheckedBackend
    vllm.Inference = LocalFakeInference
    remote = RemoteAgents(
        engine=engine,
        node_local_inference=True,
        pipelines=tuple(
            Pipeline(f"node-{i}", {"model_name": "same-fake-model"}, {"num_nodes": 1, "num_gpus": 1, "node_offset": i})
            for i in range(len(hosts))
        ),
        pipeline=tuple(f"node-{i}" for i in range(len(hosts))),
        batch={"num_nodes": len(hosts), "workers_per_node": 2},
        start_timeout_s=120,
        turn_timeout_s=60,
    )
    config = CampaignConfig(
        run_dir=str(output.parent / "campaign"),
        telemetry=None,
        populations=len(hosts),
        population=PopulationConfig(workers=2, stagger_interval_s=0, remote=remote),
    )
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(2))
    flow = await WorkflowEngine.create(backend=backend, work_dir=str(output.parent / "flow"))
    campaign = Campaign(flow, Echoes(8), config)
    try:
        await campaign.start_services()
        try:
            await campaign.run()
            campaign.check()
        finally:
            await campaign.stop_services()
    finally:
        await campaign.close()
        await flow.shutdown()
    rows = campaign.rows()
    checks = [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in campaign.checks]
    if len(rows) != 8 or not all(c["ok"] for c in checks):
        raise RuntimeError(f"host-local routing campaign failed: {checks}")
    if len(LocalFakeInference.placements) != len(hosts):
        raise RuntimeError("Not every node has a placed inference queue")
    return {
        "engine": engine,
        "hosts": hosts,
        "agents": len(rows),
        "checks": checks,
        "placements": LocalFakeInference.placements,
        "service": json.loads((output.parent / "campaign/remote/service.json").read_text()),
    }


if __name__ == "__main__":
    output, engine = Path(sys.argv[1]), sys.argv[2]
    try:
        result = asyncio.run(run(engine, output))
        code = 0
    except BaseException:  # noqa: BLE001 - preserve the native-runtime failure in the test report
        result, code = {"error": traceback.format_exc()}, 1
    output.write_text(json.dumps(result, indent=2) + "\n")
    sys.stdout.flush()
    sys.stderr.flush()
    # Match the existing Dragon test helpers: the launcher owns runtime shutdown.
    import os

    os._exit(code)

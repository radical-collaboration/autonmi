"""Exercise native registry tools through a real Dragon runtime with fake inference.

Run: dragon python dragon_native_tools.py REPORT ENGINE. Needs fake_agent_pipeline
from RHAPSODY's integration tests on PYTHONPATH. No MCP bridge or GPU is used.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import traceback
from pathlib import Path

from dragon.ai.agent.batch import current_agent
from dragon.ai.agent.tools import ToolRegistry

registry = ToolRegistry()


@registry.tool
async def native_echo(text: str) -> dict:
    """Record this agent's tool execution and echo text."""
    from dragon.data.ddict import DDict
    from dragon.native.machine import current

    agent = current_agent.get()
    record = {"agent": agent.agent_id, "host": current().hostname, "pid": os.getpid(), "text": text}

    def write_record():
        records = DDict.attach(agent.tool_context["records"])
        try:
            records[agent.agent_id] = record
        finally:
            records.detach()

    await asyncio.to_thread(write_record)
    return {"echo": text, "agent": agent.agent_id}


def serve_native(input_queue, done):
    """Model requests one local tool, then returns its result as the final answer."""
    import fake_agent_pipeline as fake

    def reply(messages):
        tool = next((m for m in reversed(messages) if m["role"] == "tool"), None)
        content = (
            {"type": "final_answer", "content": "native tool completed"}
            if tool
            else {"type": "tool_request", "tool_calls": [{"name": "native_echo", "args": {"text": "ok"}}]}
        )
        return {
            "user": "",
            "assistant": json.dumps({"response": content}),
            "total_prompt_tokens": 10,
            "total_output_tokens": 10,
            "total_tokens": 20,
            "cached_prompt_tokens": 0,
            "finish_reason": "stop",
        }

    fake.check_request = lambda request: None
    fake.reply_for = reply
    fake.serve(input_queue, done, fake.STREAMING)


class NativeFakeInference:
    """Place fake model workers on their pipeline's configured node."""

    def __init__(self, config, input_queue):
        self.config, self.input_queue = config, input_queue

    def initialize(self):
        from dragon.infrastructure.policy import Policy
        from dragon.native.machine import Node, System
        from dragon.native.process import Process
        from dragon.native.queue import Queue
        from dragon_native_tools import serve_native as target

        host = Node(System().nodes[self.config.hardware.node_offset]).hostname
        self.done = Queue()
        self.process = Process(
            target=target,
            args=(self.input_queue, self.done),
            policy=Policy(placement=Policy.Placement.HOST_NAME, host_name=host),
        )
        self.process.start()

    def destroy(self):
        import fake_agent_pipeline as fake

        self.input_queue.put(fake.STOP)
        self.done.get(timeout=30)
        self.process.join(timeout=30)
        if self.process.is_alive:
            self.process.kill()
        self.done.destroy()
        self.input_queue.destroy()


async def run(engine, output):
    from concurrent.futures import ThreadPoolExecutor

    from dragon.data.ddict import DDict
    from dragon.native.machine import System
    from radical.asyncflow import WorkflowEngine
    from remote_toys import Echoes
    from rhapsody.backends import ConcurrentExecutionBackend
    from rhapsody.backends.ai import vllm

    from autonmi import Campaign, CampaignConfig
    from autonmi.population import PopulationConfig
    from autonmi.remote import Pipeline, RemoteAgents

    nodes = len(System().nodes)
    records = DDict(1, nodes, 64 * 1024 * 1024)
    vllm.Inference = NativeFakeInference
    remote = RemoteAgents(
        engine=engine,
        native_tools="dragon_native_tools:registry",
        native_tool_context={"records": records.serialize()},
        node_local_inference=True,
        pipelines=tuple(
            Pipeline(f"node-{i}", {"model_name": "fake"}, {"num_nodes": 1, "num_gpus": 1, "node_offset": i})
            for i in range(nodes)
        ),
        pipeline=tuple(f"node-{i}" for i in range(nodes)),
        batch={"num_nodes": nodes, "workers_per_node": 2},
        turn_timeout_s=60,
    )
    config = CampaignConfig(
        run_dir=str(output.parent / "campaign"),
        telemetry=None,
        populations=nodes,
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
        rows = campaign.rows()
        tools = [records[f"a{i}"] for i in range(8)]
        assert len(rows) == 8 and all(c.ok for c in campaign.checks)
        assert all(r["text"] == "ok" for r in tools)
        assert all(r["answer"] == "native tool completed" for r in rows)
        return {
            "engine": engine,
            "agents": len(rows),
            "native_executions": tools,
            "checks": [{"name": c.name, "ok": c.ok} for c in campaign.checks],
        }
    finally:
        await campaign.close()
        await flow.shutdown()
        records.destroy()


if __name__ == "__main__":
    output, engine = Path(sys.argv[1]), sys.argv[2]
    try:
        report, code = asyncio.run(run(engine, output)), 0
    except BaseException:  # noqa: BLE001 - record failures before the Dragon launcher exits
        report, code = {"error": traceback.format_exc()}, 1
    output.write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)

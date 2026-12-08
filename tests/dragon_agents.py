"""The Dragon run of remote-side agents' test (`test_remote.py`), under `dragon -s`:

    python -m dragon -s dragon_agents.py echoes REPORT [ENGINE]

A campaign of eight echo agents (`remote_toys.Echoes`, two of them nudged) in two remote-side
populations, on Dragon's engine ENGINE (`"dragon"` by default, or `"dragon-batch"`): a Batch
runtime on this node, two inference pipelines, `a` for the first population and `b` for the
second, and Dragon's agents. RHAPSODY's fake inference
pipeline (`fake_agent_pipeline`, from RHAPSODY's `tests/integration`, which must be on
`PYTHONPATH`, as Dragon's processes import it by name) stands in for vLLM: `FakeInference`
replaces Dragon's `Inference` in RHAPSODY's `DragonVllmInferenceBackend`, in async streaming, so
the agents' model calls go through RHAPSODY's and Dragon's real code to pipelines that answer
`answer:<last user message>|users=<user messages>` and count what they answered. With two
pipelines, an agent whose calls went to the other population's pipeline shows in the counts. No
GPU and no model are needed.

The report holds the rows, the run's checks, each population's stats, the engine's
`service.json`, each pipeline's own report, by name, the token counts of one model call, and what
the run left on this node: Dragon processes and `/dev/shm` entries made since it started.

The process ends with `os._exit` once the report is written, as `dragon_recovery.py` does.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import sys
import time
import traceback
from pathlib import Path
from typing import ClassVar

NUDGED = ("a1", "a5")
PIPELINES = ("a", "b")  # one per population, started in this order
LEFTOVER_TIMEOUT_S = 30.0  # how long the processes and /dev/shm entries of a closed run may take to go
PIPELINE_STOP_TIMEOUT_S = 30.0


class FakeInference:
    """Stands in for Dragon's `Inference` in `rhapsody.backends.ai.vllm`: RHAPSODY's fake pipeline as a
    Dragon process on the backend's input queue, in async streaming. Every one made is in `made`, and
    keeps the pipeline's report once destroyed."""

    made: ClassVar[list[FakeInference]] = []

    def __init__(self, config, input_queue) -> None:
        if not config.model.use_async_streaming or config.batching.enabled:
            raise ValueError("FakeInference answers in async streaming only")
        self.input_queue = input_queue
        self.report: dict | None = None
        self._process = None
        self._done = None
        FakeInference.made.append(self)

    def initialize(self) -> None:
        import fake_agent_pipeline as fake
        from dragon.native.process import Process
        from dragon.native.queue import Queue

        self._done = Queue()
        self._process = Process(target=fake.serve, args=(self.input_queue, self._done, fake.STREAMING))
        self._process.start()

    def destroy(self) -> None:
        """Stop the pipeline, keep its report, and destroy the input queue, as `Inference.destroy` does."""
        import fake_agent_pipeline as fake

        self.input_queue.put(fake.STOP)
        try:
            self.report = self._done.get(timeout=PIPELINE_STOP_TIMEOUT_S)
        except queue.Empty:
            self.report = None
        self._process.join(timeout=PIPELINE_STOP_TIMEOUT_S)
        if self._process.is_alive:  # a property of dragon.native.process.Process
            self._process.kill()
        self._done.destroy()
        self.input_queue.destroy()


async def _left(procs_before: dict, shm_before: set) -> dict:
    """The processes and /dev/shm entries made since the snapshot that are still there after
    `LEFTOVER_TIMEOUT_S`; empty when everything went."""
    import fake_agent_pipeline as fake

    deadline = time.monotonic() + LEFTOVER_TIMEOUT_S
    while True:
        procs = {p: c for p, c in fake.our_processes().items() if p not in procs_before}
        shm = fake.our_shm() - shm_before
        if (not procs and not shm) or time.monotonic() > deadline:
            return {"processes": procs, "shm": sorted(shm)}
        await asyncio.sleep(0.5)


async def main(mode: str, report: Path, engine: str = "dragon") -> dict:
    if mode != "echoes":
        raise ValueError(f"unknown mode {mode!r}")
    from concurrent.futures import ThreadPoolExecutor

    import fake_agent_pipeline as fake
    from radical.asyncflow import WorkflowEngine
    from remote_toys import Echoes
    from rhapsody.backends import ConcurrentExecutionBackend
    from rhapsody.backends.ai import vllm

    from autonmi import Campaign, CampaignConfig
    from autonmi.population import PopulationConfig
    from autonmi.remote import Pipeline, RemoteAgents

    vllm.Inference = FakeInference
    procs_before, shm_before = fake.our_processes(), fake.our_shm()
    remote = RemoteAgents(
        engine=engine,
        pipelines=tuple(Pipeline(name, {"model_name": f"fake-model-{name}"}) for name in PIPELINES),
        pipeline=PIPELINES,
        batch={"num_nodes": 1, "workers_per_node": 4},
        turn_timeout_s=60.0,
        start_timeout_s=120.0,
    )
    run_dir = report.parent / f"run-{mode}"
    config = CampaignConfig(
        run_dir=str(run_dir),
        telemetry=None,
        populations=2,
        cancel_grace_s=10,
        population=PopulationConfig(workers=2, stagger_interval_s=0.0, remote=remote),
    )
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(2))
    flow = await WorkflowEngine.create(backend=backend, work_dir=str(report.parent / f"flow-{mode}"))
    try:
        campaign = Campaign(flow, Echoes(8, nudge=NUDGED), config)
        try:
            await campaign.start_services()
            try:
                await campaign.run()
                campaign.check()
            finally:
                await campaign.stop_services()
        finally:
            await campaign.close()
    finally:
        await flow.shutdown()
    left = await _left(procs_before, shm_before)
    populations = sorted((run_dir / "populations").glob("p*/population.json"))
    return {
        "rows": campaign.rows(),
        "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in campaign.checks],
        "nudged": list(NUDGED),
        "populations": [json.loads(p.read_text()) for p in populations],
        "service": json.loads((run_dir / "remote" / "service.json").read_text()),
        "pipelines": dict(zip(PIPELINES, [f.report for f in FakeInference.made], strict=True)),
        "per_call": {"output": fake.OUTPUT_TOKENS, "cached": fake.CACHED_PROMPT_TOKENS},
        "left": left,
    }


if __name__ == "__main__":
    mode, report = sys.argv[1], Path(sys.argv[2])
    engine = sys.argv[3] if len(sys.argv) > 3 else "dragon"
    try:
        out = asyncio.run(main(mode, report, engine))
    except BaseException as exc:  # noqa: BLE001 - the test reads the error from the report
        out = {"error": "".join(traceback.format_exception(exc))[-4000:]}
    report.write_text(json.dumps(out, indent=1, default=str) + "\n")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

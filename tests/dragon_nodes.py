"""A campaign across the nodes of one Dragon runtime, by hand on a cluster (`test_nodes.py`):

    python -m dragon -s dragon_nodes.py cpu REPORT [POPULATIONS]
    dragon -w slurm -t tcp --network-prefix RE dragon_nodes.py cpu REPORT [POPULATIONS]
    dragon -w slurm -t tcp --network-prefix RE dragon_nodes.py gpu REPORT [POPULATIONS [GPUS]]

The recovery toy's agents, 4 per population, on populations that the campaign places over the
runtime's nodes, each a Dragon process started by the mini-app's engine on RHAPSODY's native
backend. `cpu`: each population has 2 CPU workers. `gpu`: GPU-only populations (`workers=0`) on
`simulation_gpus` (GPUS as JSON, default "all"), one simulation at a time per GPU, each through
PyTorch when it sees a GPU. Every simulation reports the node it ran on and the GPU it saw. The report
holds the runtime's nodes and each population's node, GPUs and simulations.

`AUTONMI_KILL_GRACE` sets the mini-app's backend's `kill_grace`: how long a population's process may
take to exit after its result before RHAPSODY kills it. The process ends with `os._exit` once the
report is written, as `dragon_recovery.py` does.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import traceback
from pathlib import Path


async def main(mode: str, report: Path, args: list[str]) -> dict:
    import cloudpickle
    import recovery_toy
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import DragonNativeExecutionBackend

    from autonmi import Campaign, CampaignConfig
    from autonmi.population import PopulationConfig

    os.environ["DRAGON_PATCH_MP"] = "True"  # importing RHAPSODY clears it
    cloudpickle.register_pickle_by_value(recovery_toy)  # the workers need not find the module
    populations = int(args[0]) if args else 2
    if mode == "cpu":
        toy = recovery_toy.Toy(4 * populations)
        pcfg, gpus = PopulationConfig(workers=2, stagger_interval_s=0.0), None
    elif mode == "gpu":
        cuda = os.environ.get("AUTONMI_DRAGON_CUDA", "1") == "1" and _torch_sees_a_gpu()
        toy = recovery_toy.Toy(4 * populations, cuda=cuda)
        pcfg = PopulationConfig(workers=0, gpu_slots=1, stagger_interval_s=0.0)
        gpus = json.loads(args[1]) if len(args) > 1 else "all"
    else:
        raise ValueError(f"unknown mode {mode!r}")
    # population tasks are processes; AUTONMI_KILL_GRACE: how long one may take to exit after its result
    grace = os.environ.get("AUTONMI_KILL_GRACE")
    options = {"kill_grace": float(grace)} if grace else {}
    run_dir = report.with_suffix(".run")  # a run directory of its own, beside the report
    backend = await DragonNativeExecutionBackend(workers_per_node=0, **options)
    flow = await WorkflowEngine.create(backend=backend, work_dir=str(run_dir))  # not the working directory: tests/
    config = CampaignConfig(
        run_dir=str(run_dir),
        runtime="dragon",
        populations=populations,
        telemetry=None,
        simulation_gpus=gpus,
        population=pcfg,
        timeout_s=900,
    )
    campaign = Campaign(flow, toy, config)
    try:
        await campaign.start_services()
        hosts = campaign._population_hosts()
        placed_gpus = campaign._population_gpus(hosts)  # asked of Dragon now, not after its teardown
        results = await campaign.run()
        await campaign.stop_services()
        ok = campaign.check()
    finally:
        await campaign.close()
        await flow.shutdown()
    return {
        "nodes": campaign.runtime.nodes,
        "ok": ok,
        "checks": [{"name": c.name, "ok": c.ok} for c in campaign.checks],
        "populations": [
            {
                "index": r.index,
                "host": hosts[r.index],
                "gpus": None if placed_gpus is None else placed_gpus[r.index],
                "agents": r.agents,
                "lost_tasks": r.stats.get("lost_tasks"),
                "telemetry_complete": r.telemetry.get("telemetry_complete"),
                "totals": {row["agent_id"]: (row["result"] or {}).get("total") for row in r.rows},
                "sims": [
                    {k: s.get(k) for k in ("host", "gpu", "devices", "uuid")}
                    for row in r.rows
                    for s in (row["result"] or {}).get("sims", [])
                ],
            }
            for r in results
        ],
    }


def _torch_sees_a_gpu() -> bool:
    """Whether PyTorch is here and sees a GPU on this node: a CPU-only build sees none, in the workers too."""
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


if __name__ == "__main__":
    mode, report = sys.argv[1], Path(sys.argv[2])
    try:
        out = asyncio.run(main(mode, report, sys.argv[3:]))
    except BaseException as exc:  # noqa: BLE001 - the test reads the error from the report
        out = {"error": "".join(traceback.format_exception(exc))[-4000:]}
    report.write_text(json.dumps(out, indent=1, default=str) + "\n")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

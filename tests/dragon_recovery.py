"""The recovery and placement tests' Dragon runs (`test_recovery.py`), under `dragon -s`:

    python -m dragon -s dragon_recovery.py death REPORT
    python -m dragon -s dragon_recovery.py retry REPORT
    python -m dragon -s dragon_recovery.py quiet REPORT
    python -m dragon -s dragon_recovery.py gpu REPORT GPU
    python -m dragon -s dragon_recovery.py gpu REPORT GPU,GPU

`death`: six toy agents on a population with RHAPSODY's native backend, two pool workers, no retries;
agent a2's second simulation kills its worker. `retry`: the same, but only its first run dies, and the
population runs it again (`PopulationConfig.retries`, by default). `gpu`: eight agents whose simulations run on GPU `GPU` of this
node, with no CPU workers. The population runs in this process. The report holds its rows and stats.

The process ends with `os._exit` once the report is written: at interpreter exit a Dragon queue left
open can wait for good in its release. RHAPSODY's Dragon telemetry adapter left its own open before
rhapsody#121's `857e093`; the early exit keeps the tests clear of any other.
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

    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import open_store

    os.environ["DRAGON_PATCH_MP"] = "True"  # importing RHAPSODY clears it
    cloudpickle.register_pickle_by_value(recovery_toy)  # the workers need not find the module
    run_dir = report.parent / f"run-{mode}"
    if mode == "death":
        toy = recovery_toy.Toy(6, killer=2)
        cfg = PopulationConfig(backend="dragon", workers=2, stagger_interval_s=0.0, retries=0)
        cuda = False
    elif mode == "quiet":  # no RHAPSODY telemetry
        toy = recovery_toy.Toy(6)
        cfg = PopulationConfig(backend="dragon", workers=2, stagger_interval_s=0.0, rhapsody_telemetry=False)
        cuda = False
    elif mode == "retry":
        toy = recovery_toy.Toy(6, killer=2, marker=str(report.parent / "died-once"))
        cfg = PopulationConfig(backend="dragon", workers=2, stagger_interval_s=0.0)
        cuda = False
    elif mode == "gpu":
        cuda = os.environ.get("AUTONMI_DRAGON_CUDA", "1") == "1" and _torch_sees_a_gpu()
        toy = recovery_toy.Toy(8, cuda=cuda)
        gpus = [int(g) for g in args[0].split(",")]
        cfg = PopulationConfig(backend="dragon", workers=0, gpus=gpus, gpu_slots=2, stagger_interval_s=0.0)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    result = await run_population(
        toy, 0, list(toy.agents()), run_dir, cfg, open_store(f"memory:{mode}"), f"memory:{mode}"
    )
    return {"rows": result.rows, "stats": result.stats, "cuda": cuda}


def _torch_sees_a_gpu() -> bool:
    """Whether PyTorch is here and sees a GPU: a CPU-only build sees none, in the workers too."""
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

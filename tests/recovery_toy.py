"""A toy scripted application for the recovery and placement tests (`test_recovery.py`, and
`dragon_recovery.py` under Dragon).

Each agent fans out two simulations and reports their sum. The simulation reports the process and
the node it ran in, and the GPUs it saw. Agent `killer`'s second simulation kills its own worker with SIGKILL, as the
kernel's out-of-memory killer would: every time, or only the first time when `marker` names a file
to create. Agent `failer`'s second simulation raises an error of its own.
"""

from __future__ import annotations

import os
import signal
import socket
import time


def visible_gpus() -> str | None:
    """Return the GPUs this process is pinned to: `CUDA_VISIBLE_DEVICES` when it is set and not
    empty, else `ROCR_VISIBLE_DEVICES`, which Dragon sets on AMD GPUs; `""` when the pools hide the
    GPUs, None when neither is set.

    CUDA's comes first because Slurm can export both variables on NVIDIA nodes, where Dragon pins
    only CUDA's."""
    return os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("ROCR_VISIBLE_DEVICES")


def simulate(x: float, die: bool = False, marker: str = "", cuda: bool = False, fail: bool = False) -> dict:
    time.sleep(0.05)
    if fail:
        raise ValueError(f"the simulation of {x} diverged")
    if die and not (marker and os.path.exists(marker)):
        if marker:
            open(marker, "w").close()
        os.kill(os.getpid(), signal.SIGKILL)
    out = {
        "x": x,
        "y": 2 * x,
        "pid": os.getpid(),
        "gpu": visible_gpus(),
        "host": socket.gethostname(),
    }
    if cuda:  # what CUDA itself sees: one device, the one the variable names
        import torch

        out["devices"] = torch.cuda.device_count()
        out["uuid"] = str(torch.cuda.get_device_properties(0).uuid) if out["devices"] else None
    return out


class NoModel:
    """The toy makes no model calls."""

    model = "none"

    async def complete(self, messages, tools=None, **kwargs):
        raise RuntimeError("the recovery toy makes no model calls")


class Toy:
    name = "recovery-toy"

    def __init__(
        self,
        n: int,
        killer: int | None = None,
        marker: str = "",
        cuda: bool = False,
        failer: int | None = None,
        suspend: bool = True,
    ) -> None:
        self.n, self.killer, self.marker, self.cuda = n, killer, marker, cuda
        self.failer, self.suspend = failer, suspend
        self.knobs: dict = {}

    def agents(self):
        from autonmi.agent import AgentSpec

        for i in range(self.n):
            yield AgentSpec(f"a{i}", {"i": i})

    def services(self, run_dir, servers=1):
        return [], []

    def stub(self, replica):
        return NoModel()

    def build(self, pop):
        from flowgentic.tools import task_tool

        from autonmi.scripted import Done, Report, ScriptedAgent, Simulate, SimulateAll

        results = pop.state.setdefault("results", {})
        tool = task_tool(simulate, name="simulate", suspend=self.suspend)

        def step(s: dict, event):
            if s["phase"] == "start":
                i = s["i"]
                calls = tuple(
                    Simulate(
                        {
                            "x": 10 * i + j,
                            "die": i == self.killer and j == 1,
                            "marker": self.marker,
                            "cuda": self.cuda,
                            "fail": i == self.failer and j == 1,
                        },
                        call_id=f"c{j}",
                    )
                    for j in range(2)
                )
                return {**s, "phase": "sum"}, SimulateAll(calls)
            if s["phase"] == "sum":
                result = {"total": sum(v["y"] for v in event), "sims": event}
                return {**s, "phase": "done", "result": result}, Report(result)
            return s, Done(s["result"]["total"])

        return ScriptedAgent(
            start=lambda agent_id, spec_input: {"phase": "start", "i": spec_input["i"]},
            step=step,
            simulate=tool,
            report=lambda agent_id, result: results.__setitem__(agent_id, result),
        )

    def rows(self, pop):
        results = pop.state.get("results", {})
        return [
            {
                "agent_id": a,
                "finished": a in results,
                "simulations": len((results.get(a) or {}).get("sims", [])),
                "result": results.get(a),
            }
            for a in pop.agent_ids
        ]

    def verify(self, rows, store):
        return []


def total(i: int) -> int:
    """Agent i's sum in a run where its simulations ran."""
    return sum(2 * (10 * i + j) for j in range(2))

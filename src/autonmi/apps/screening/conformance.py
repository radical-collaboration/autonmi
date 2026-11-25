"""The screening benchmark for the conformance kit (`autonmi.conformance`):

    python -m autonmi.conformance autonmi.apps.screening.conformance:definition --stable sims --stable analyses

Short simulations that only sleep, and no lookups (`definition_with_lookups` adds them, through the
MCP servers and the tool services, as the demo has them).
"""

from __future__ import annotations

from pathlib import Path

from autonmi.apps.screening import Screening
from autonmi.demo.config import Benchmark


def definition(agents: int, run_dir: Path, lookup_calls: int = 0) -> Screening:
    """The kit's factory: screening for `agents` agents, with its stub."""
    return Screening(Benchmark(agents=agents, lookup_calls=lookup_calls, sim_median_s=0.01, sim_burn=False))


def definition_with_lookups(agents: int, run_dir: Path) -> Screening:
    """The same, with one lookup per agent: the tool path."""
    return definition(agents, run_dir, lookup_calls=1)

"""The candidate set and its seeded synthetic physics.

Each candidate material has a hidden optimum: synthesis temperature `t_opt` (K) and dopant
fraction `d_opt`, where its figure of merit reaches `best`. The score falls off as a Gaussian in
both parameters:

    score(T, d) = best * exp(-((T - t_opt) / T_WIDTH)**2 - ((d - d_opt) / D_WIDTH)**2)

so the best reachable score of every candidate is known in advance, and a run can be verified.

The reference-data server tells an agent its candidate's reference conditions: the optimum moved by
a seeded offset of `start_offset` widths in each parameter. Each analysis of a simulation points at
the next conditions, `contraction` times as far from the optimum as the ones simulated, and says
whether the score has converged. Everything is a function of the run's seed and the candidate, so
every process computes the same values.

Standard library only: the simulation function imports this module in RHAPSODY's workers.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from rascal.config import Benchmark

T_RANGE = (300.0, 1500.0)  # K
D_RANGE = (0.0, 0.25)  # dopant fraction
T_WIDTH = 250.0
D_WIDTH = 0.05
TARGETS = ("thermoelectric figure of merit", "ionic conductivity", "photocatalytic yield", "band-gap match")
SPECTRUM_POINTS = 64


@dataclass(frozen=True)
class Candidate:
    index: int
    cid: str
    target: str
    t_opt: float
    d_opt: float
    best: float
    t_ref: float
    d_ref: float


def cid_of(index: int) -> str:
    return f"mat-{index:06d}"


def index_of(cid: str) -> int:
    return int(cid.split("-", 1)[1])


def _clip(x: float, lo_hi: tuple[float, float]) -> float:
    return min(max(x, lo_hi[0]), lo_hi[1])


def candidate(index: int, bench: Benchmark) -> Candidate:
    """Candidate `index` of the run with `bench`'s seed. `random.Random(str)` is stable across processes."""
    r = random.Random(f"rascal/{bench.seed}/{index}")
    t_opt = r.uniform(600.0, 1200.0)
    d_opt = r.uniform(0.05, 0.20)
    best = r.uniform(0.60, 0.98)
    lo, hi = bench.start_offset
    t_ref = _clip(t_opt + r.choice((-1, 1)) * r.uniform(lo, hi) * T_WIDTH, T_RANGE)
    d_ref = _clip(d_opt + r.choice((-1, 1)) * r.uniform(lo, hi) * D_WIDTH, D_RANGE)
    return Candidate(index, cid_of(index), r.choice(TARGETS), t_opt, d_opt, best, t_ref, d_ref)


def score(c: Candidate, temperature: float, doping: float) -> float:
    return c.best * math.exp(-(((temperature - c.t_opt) / T_WIDTH) ** 2) - ((doping - c.d_opt) / D_WIDTH) ** 2)


def converged(c: Candidate, s: float, bench: Benchmark) -> bool:
    return s >= (1.0 - bench.converge_tol) * c.best


def next_point(c: Candidate, temperature: float, doping: float, bench: Benchmark) -> tuple[float, float]:
    """Where the analysis points after a simulation at (temperature, doping), rounded as it reports it."""
    k = bench.contraction
    t = _clip(c.t_opt + k * (temperature - c.t_opt), T_RANGE)
    d = _clip(c.d_opt + k * (doping - c.d_opt), D_RANGE)
    return round(t, 1), round(d, 4)


def expected_sims(c: Candidate, bench: Benchmark) -> int:
    """Simulations an agent that follows every analysis runs: from the reference until it converges."""
    t, d = round(c.t_ref, 1), round(c.d_ref, 4)
    for n in range(1, bench.max_sims + 1):
        if converged(c, score(c, t, d), bench):
            return n
        t, d = next_point(c, t, d, bench)
    return bench.max_sims


def verifies(c: Candidate, temperature: float, doping: float, bench: Benchmark) -> bool:
    return score(c, temperature, doping) >= (1.0 - bench.verify_tol) * c.best


def sim_seconds(c: Candidate, temperature: float, doping: float, bench: Benchmark) -> float:
    """The simulation's duration, drawn from a seed of the candidate and the parameters."""
    if bench.sim_distribution == "fixed":
        return bench.sim_median_s
    r = random.Random(f"rascal-sim/{bench.seed}/{c.cid}/{temperature:.3f}/{doping:.5f}")
    return r.lognormvariate(math.log(bench.sim_median_s), bench.sim_sigma) if bench.sim_median_s > 0 else 0.0


def spectrum(c: Candidate, temperature: float, doping: float, n: int) -> list[float]:
    """The simulated property curve: `n` values whose peak is the score.

    Layout of the result tensor: `[temperature, doping, y_0, ..., y_{n-1}]`.
    """
    s = score(c, temperature, doping)
    centre = (n - 1) * (temperature - T_RANGE[0]) / (T_RANGE[1] - T_RANGE[0])
    width = max(n / 16, 1.0)
    ys = [s * math.exp(-(((i - centre) / width) ** 2)) for i in range(n)]
    ys[min(max(round(centre), 0), n - 1)] = s  # the peak is exactly the score
    return [temperature, doping, *ys]


def lookup(c: Candidate) -> dict:
    """What the reference-data server knows about a candidate: a related compound's conditions."""
    return {
        "material": c.cid,
        "reference_compound": f"{c.cid}-ref",
        "target_property": c.target,
        "synthesis_temperature_k": round(c.t_ref, 1),
        "dopant_fraction": round(c.d_ref, 4),
        "figure_of_merit": round(score(c, round(c.t_ref, 1), round(c.d_ref, 4)), 4),
    }


def mcp_latency_ms(cid: str, call: int, bench: Benchmark) -> float:
    lo, hi = bench.mcp_latency_ms
    return random.Random(f"rascal-mcp/{bench.seed}/{cid}/{call}").uniform(lo, hi)

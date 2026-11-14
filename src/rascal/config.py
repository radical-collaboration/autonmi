"""The benchmark's parameters.

The workflow is one setting of an application-independent benchmark: the generator takes these
parameters, and materials screening is the default. Every run records the parameters it used.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Benchmark:
    """What each agent does, and how much work that is.

    Simulations: `sim_median_s` and `sim_sigma` set a lognormal duration, drawn per simulation from
    a seed of the candidate and the parameters, so a repeat asks for the same work.
    `sim_out_elems` float64 values go to the store per simulation.

    Convergence: an agent starts from its reference conditions, at a seeded distance of
    `start_offset` widths from its candidate's optimum in each parameter. Each analysis points at
    a next point `contraction` times as far from the optimum. An agent has converged when its score
    is within `converge_tol` of its candidate's best. With the defaults, agents converge after 2 or
    3 simulations. `verify_tol` is how close a report must come to the best to verify.
    """

    agents: int = 100
    seed: int = 0
    # tools and their calls
    max_sims: int = 4
    lookup_calls: int = 1  # MCP reference look-ups per agent
    # simulations
    sim_distribution: str = "lognormal"
    sim_median_s: float = 10.0
    sim_sigma: float = 0.5
    sim_out_elems: int = 1024
    sim_burn: bool = True  # spin a CPU for the duration; False sleeps (local runs, tests)
    # the MCP tool
    mcp_latency_ms: tuple[float, float] = (5.0, 50.0)
    # suspension
    suspend: bool = True  # suspend before every simulation, checkpoint, resume when it ends
    # convergence of the synthetic physics
    start_offset: tuple[float, float] = (0.3, 1.2)
    contraction: float = 0.2
    converge_tol: float = 0.03
    verify_tol: float = 0.05
    # agents per process (the cap decided after MTU-87)
    agents_per_process: int = 5000

    def __post_init__(self) -> None:
        if self.max_sims < 1:
            raise ValueError("max_sims must be at least 1")
        if self.sim_distribution not in ("lognormal", "fixed"):
            raise ValueError(f"unknown sim_distribution {self.sim_distribution!r}")
        if not 0 < self.contraction < 1:
            raise ValueError("contraction must be in (0, 1)")

    @property
    def sim_mean_s(self) -> float:
        if self.sim_distribution == "fixed":
            return self.sim_median_s
        return self.sim_median_s * math.exp(self.sim_sigma**2 / 2)

    def asdict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Benchmark:
        names = {f.name for f in dataclasses.fields(cls)}
        clean = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        return cls(**clean)


@dataclass
class ModelConfig:
    """The model fleet: `endpoints` are vLLM servers (base URLs without `/v1`), or `stub`."""

    kind: str = "stub"  # stub or openai
    endpoints: list[str] = field(default_factory=list)
    name: str = "Qwen3-8B"
    api_key: str = "EMPTY"
    cap_per_replica: int = 256
    max_tokens: int = 512
    timeout_s: float = 600.0
    stub_replicas: int = 1
    stub_latency_s: float = 0.0

    def asdict(self) -> dict:
        d = dataclasses.asdict(self)
        d["api_key"] = "<set>" if self.api_key not in ("", "EMPTY") else self.api_key
        return d


@dataclass
class HostConfig:
    """One agent process: which agents, and the knobs of the process itself."""

    index: int
    first: int  # its candidates are [first, first + count)
    count: int
    bench: Benchmark
    model: ModelConfig
    store_spec: str
    compute: str = "native"  # native (RHAPSODY's Dragon native backend) or local (threads)
    workers: int | None = None  # RHAPSODY pool workers; None: the backend's default
    start_batch: int = 100
    start_interval_s: float = 0.5
    gc_threshold: int = 100_000
    raw_dir: str | None = None

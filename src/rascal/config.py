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
    """What each agent does, and how much work that is: the benchmark's parameters.

    Materials screening is the default setting. Every run records these in its summary.

    Tool mix and calls. An agent following the workflow calls `lookup_reference` (MCP)
    `lookup_calls` times, then `simulate` and `analyze` once per simulation, then `report`; each
    tool call is one model call, plus the final answer. So model calls per agent are
    `lookup_calls + 2 * simulations + 2` (`model_calls_per_agent`).

    Simulations per agent. With `sims_per_agent` 0 the physics decides: an agent starts from its
    reference conditions, at a seeded distance of `start_offset` widths from its candidate's
    optimum in each parameter; each analysis points at a next point `contraction` times as far from
    the optimum; the agent has converged when its score is within `converge_tol` of its
    candidate's best. With the defaults that is 2 or 3 simulations. With `sims_per_agent` k (1 to
    `max_sims`), every agent needs exactly k: the analyses say converged only at the k-th, and the
    one before it points at the optimum. `verify_tol` is how close a report must come to the best.

    Simulation durations, drawn per simulation from a seed of the candidate and the parameters,
    so a repeat asks for the same work: `lognormal` (median `sim_median_s`, shape `sim_sigma`),
    `fixed` (`sim_median_s`) or `uniform` (between the two values of `sim_range_s`).
    `sim_out_elems` float64 values go to the store per simulation.

    Suspension. Before each simulation an agent suspends (checkpoint to the store, state dropped,
    resumed from the store when the simulation ends) with probability `suspend_fraction`, drawn per
    simulation from a seed; otherwise it waits for the simulation in memory.

    Simulation cost per candidate. Each candidate gets a seeded cost scale s (lognormal, median 1,
    shape `sim_cost_sigma`) that multiplies its simulations' durations. With 0, s is 1 for all.

    The reasoning knob. A decision call is a model call that follows a reference lookup or an
    analysis (or, without lookups, the first call): it chooses the next simulation or stops. Each
    agent's decision calls get a thinking budget in tokens: `think_budget` B for every agent
    (`think_policy` "fixed"), or B times its candidate's cost scale s, clipped to
    `think_budget_max` ("proportional"). The other calls keep thinking off. Reasoning costs the
    thinking tokens, and buys a modeled gain: the analysis of a simulation whose conditions a call
    with budget b chose points at next conditions `contraction / (1 + think_gain * log2(1 + b /
    256))` times as far from the optimum. b is min(budget, thinking tokens the call used) with
    `think_gain_on` "used" (the default), or the budget asked for with "asked". With "used" the
    simulations an agent needs depend on the model's thinking, so they are not known in advance:
    the run verifies each agent's report, not its count of simulations. With `think_budget` 0 the
    workflow is the one without the knob; with `think_gain` 0, reasoning costs tokens and changes
    nothing else.

    Model calls not tied to HPC work. With `plan_calls` N, each decision point (the choice of each
    simulation, and the choice to report) starts with N calls to a cheap in-process tool, `note`:
    the agent records its plan before its first simulation, and a reflection after each analysis.
    An agent that runs s simulations has s + 1 decision points, so model calls per agent are
    `lookup_calls + 2 * s + 2 + N * (s + 1)`. The physics is unchanged.

    Longer contexts. With `tool_result_tokens` K, each reference lookup returns, beside its fields,
    a reference document of about K tokens (seeded text), and each analysis its spectrum, sampled to
    about K tokens of numbers. The fields an agent needs stay as they are, so a correct run does not
    depend on reading the padding. With 0 the results are the ones before this knob.
    """

    agents: int = 100
    seed: int = 0
    # tools and their calls
    max_sims: int = 4
    sims_per_agent: int = 0  # 0: the physics decides (2-3); k: exactly k per agent
    lookup_calls: int = 1  # MCP reference look-ups per agent
    # simulations
    sim_distribution: str = "lognormal"
    sim_median_s: float = 10.0
    sim_sigma: float = 0.5
    sim_range_s: tuple[float, float] = (30.0, 300.0)  # the uniform distribution's bounds
    sim_out_elems: int = 1024
    sim_burn: bool = True  # spin a CPU for the duration; False sleeps (local runs, tests)
    # the MCP tool
    mcp_latency_ms: tuple[float, float] = (5.0, 50.0)
    # suspension: the share of simulations an agent suspends before
    suspend_fraction: float = 1.0
    # convergence of the synthetic physics
    start_offset: tuple[float, float] = (0.3, 1.2)
    contraction: float = 0.2
    converge_tol: float = 0.03
    verify_tol: float = 0.05
    # agents per process (the cap decided after MTU-87)
    agents_per_process: int = 5000
    # simulation cost per candidate: the shape of its lognormal cost scale (median 1)
    sim_cost_sigma: float = 0.0
    # the reasoning knob: thinking budget per decision call (tokens), how it is set per agent, its gain
    think_budget: int = 0
    think_policy: str = "fixed"  # fixed: B for every agent; proportional: B times the cost scale
    think_budget_max: int = 8192  # the clip of a proportional budget
    think_gain: float = 0.0
    think_gain_on: str = "used"  # used: min(budget, thinking tokens used); asked: the budget
    # model calls not tied to HPC work: calls to the `note` tool per decision point
    plan_calls: int = 0
    # longer contexts: tokens of padding in each reference lookup's and analysis's result (0: none)
    tool_result_tokens: int = 0

    def __post_init__(self) -> None:
        if self.max_sims < 1:
            raise ValueError("max_sims must be at least 1")
        if not 0 <= self.sims_per_agent <= self.max_sims:
            raise ValueError("sims_per_agent must be 0 (the physics decides) or 1 to max_sims")
        if self.lookup_calls < 0:
            raise ValueError("lookup_calls must be 0 or more")
        if self.sim_distribution not in ("lognormal", "fixed", "uniform"):
            raise ValueError(f"unknown sim_distribution {self.sim_distribution!r}")
        if self.sim_range_s[0] > self.sim_range_s[1] or self.sim_range_s[0] < 0:
            raise ValueError("sim_range_s must be (low, high) with 0 <= low <= high")
        if not 0.0 <= self.suspend_fraction <= 1.0:
            raise ValueError("suspend_fraction must be in [0, 1]")
        if not 0 < self.contraction < 1:
            raise ValueError("contraction must be in (0, 1)")
        if self.sim_cost_sigma < 0:
            raise ValueError("sim_cost_sigma must be 0 or more")
        if self.think_budget < 0 or self.think_budget_max < 0:
            raise ValueError("think_budget and think_budget_max must be 0 or more")
        if self.think_policy not in ("fixed", "proportional"):
            raise ValueError(f"unknown think_policy {self.think_policy!r}")
        if self.think_gain < 0:
            raise ValueError("think_gain must be 0 or more")
        if self.think_gain_on not in ("used", "asked"):
            raise ValueError(f"unknown think_gain_on {self.think_gain_on!r}")
        if self.plan_calls < 0:
            raise ValueError("plan_calls must be 0 or more")
        if self.tool_result_tokens < 0:
            raise ValueError("tool_result_tokens must be 0 or more")

    @property
    def sim_mean_s(self) -> float:
        cost = math.exp(self.sim_cost_sigma**2 / 2)  # the mean of the candidates' cost scales
        if self.sim_distribution == "fixed":
            return self.sim_median_s * cost
        if self.sim_distribution == "uniform":
            return sum(self.sim_range_s) / 2 * cost
        return self.sim_median_s * math.exp(self.sim_sigma**2 / 2) * cost

    def model_calls_per_agent(self, sims: int) -> int:
        """Model calls of an agent that follows the workflow and runs `sims` simulations."""
        return self.lookup_calls + 2 * sims + 2 + self.plan_calls * self.decisions(sims)

    @staticmethod
    def decisions(sims: int) -> int:
        """Decision points of an agent that runs `sims` simulations: one before each simulation, and
        the choice to report."""
        return sims + 1

    def asdict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Benchmark:
        names = {f.name for f in dataclasses.fields(cls)}
        clean = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        return cls(**clean)


# Named settings of the benchmark: values for some of its parameters, which a run's own flags override
# (`rascal-launch --setting NAME`). A run records the setting's name beside the parameters it used.
SETTINGS: dict[str, dict] = {
    # A placeholder for a fusion workflow, until its codes, durations and decisions are known (README,
    # "A fusion-shaped setting"): fewer agents, simulations of 30 s to 5 min, the reasoning knob on.
    # The budget: for 30-second simulations the knob's sweep found the best budget at 256 to 512
    # tokens, and Qwen3-8B thinks about 320 tokens per decision call, so with the gain on the tokens
    # used a larger budget neither costs nor buys more. Gain 1 is the sweep's modeled gain.
    "fusion": {
        "agents": 1000,
        "sim_distribution": "uniform",
        "sim_range_s": (30.0, 300.0),
        "think_budget": 512,
        "think_policy": "fixed",
        "think_gain": 1.0,
    },
}


@dataclass
class ModelConfig:
    """The model fleet: `endpoints` are vLLM servers (base URLs without `/v1`), or `stub`."""

    kind: str = "stub"  # stub or openai
    endpoints: list[str] = field(default_factory=list)
    name: str = "Qwen3-8B"
    api_key: str = "EMPTY"
    # Admission per replica, across all agent processes (each process gets an equal share), by
    # whichever binds first (G2, Qwen3-8B on a 96 GB GPU):
    # - tokens of live context in flight: throughput peaks near 235K with long contexts (7.4K tokens
    #   per call), and the prefix cache keeps a 90 % hit rate to about 350K; 0 turns this cap off;
    # - requests in flight: with short contexts (1.5K tokens per call) throughput peaks at about 96,
    #   since decoding slows with the number of sequences (35 ms per token at 64, 191 ms at 250).
    cap_tokens_per_replica: int = 235_000
    cap_per_replica: int = 96
    reply_reserve_tokens: int = 64  # counted with each request's context, for its reply
    max_tokens: int = 512
    timeout_s: float = 600.0
    # A replica whose server goes away (it crashed and is restarting, or its job was preempted and
    # requeued) is waited for this long before its calls fail; 0 fails them at once. While it is
    # down the fleet polls the server's `/health` and rereads the model job's files, since a
    # requeued job comes back on new ports with a new key.
    outage_s: float = 1800.0
    endpoints_file: str | None = None  # the model job's base URLs, one per line
    api_key_file: str | None = None
    stub_replicas: int = 1
    stub_latency_s: float = 0.0
    stub_kv_tokens: int = 0  # the stub's prefix cache per replica, in tokens (0: it reports none)
    stub_tool_retries: int = 3  # times the stub asks again for a lookup that failed, as a model would
    stub_decode_tps: float = 30.0  # the stub's thinking, in tokens/s per call: its latency grows with the budget
    # The stub's natural length of thinking per decision call, a seeded lognormal: it thinks
    # min(budget, this). Qwen3-8B's on the workflow: about 320 tokens at the median, p90/p50 about
    # 1.37 (sigma 0.25). 0: it thinks for the whole budget.
    stub_think_median: float = 320.0
    stub_think_sigma: float = 0.25
    # Thinking tokens per call: vLLM 0.19's chat API does not split them out of its usage, so they are
    # counted from the reasoning text, with this tokenizer (a model directory or its tokenizer.json)
    # when given, otherwise as the reasoning's share of the reply's characters.
    tokenizer: str | None = None
    # The model's thinking switch, as chat-template arguments: off for every call without a thinking
    # budget, on for a call with one. Qwen3's by default; NVIDIA Nemotron 3 takes the same.
    thinking_off: dict = field(default_factory=lambda: {"enable_thinking": False})
    thinking_on: dict = field(default_factory=lambda: {"enable_thinking": True})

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
    cap_share: float = 1.0  # this process's share of each replica's admission caps
    keep_conversations: int = 0  # agents with an index below this write their conversation to raw_dir

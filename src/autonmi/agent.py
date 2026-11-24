"""What an application gives AUTONMI: an agent definition.

The application says how its agents decide (`build`, which returns a `ToolAgent` for a population),
which agents there are (`agents`), its knobs (recorded with the run), its stub model (for runs
without GPUs), the per-agent rows it keeps, and its own checks. AUTONMI gives each population an
engine, a store, a tool runtime and a fleet, runs the agents, and assembles the telemetry.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class AgentSpec:
    """One agent: its id and its first input (a string, or OpenAI-format messages)."""

    id: str
    input: Any


@dataclass(frozen=True)
class Check:
    """One of the application's checks on the run's result."""

    name: str
    ok: bool
    detail: Any = None


@dataclass
class ToolAgent:
    """A tool-calling agent, run by Flowgentic's `LoopRunner`: the model chooses each step.

    `tools` are Flowgentic `task_tool` and `mcp_tool` declarations and inline functions. Each tool
    runs where it declares: a task tool as a task on the population's engine, an MCP tool through
    the tool service, an inline function in the agent's process. `order` is the tool runtime's
    order policy (admission of tasks), `on_task` a listener on every task's record, `on_done` the
    host's callback for every agent that ends, `on_call` the fleet's listener on every model call.
    `nudge` is called with an agent's id when the agent ends (its model answered without a tool
    call): a message to send it, as the user, to go on with its conversation, or None. An agent is
    nudged at most once, as when a model ends without delivering its result.
    """

    system_prompt: str
    tools: list
    max_model_calls: int = 25
    model_kwargs: dict = field(default_factory=dict)
    order: Any = None
    on_task: Callable | None = None
    on_done: Callable | None = None
    on_call: Callable | None = None
    nudge: Callable[[str], str | None] | None = None


@dataclass
class PopulationContext:
    """What AUTONMI gives an application when it builds a population's agents."""

    index: int
    agent_ids: list[str]
    store: Any  # the population's store (memory, or RaDEX on Dragon)
    store_spec: str  # how a task's process opens the same store
    run_dir: Path
    knobs: Any
    state: dict = field(default_factory=dict)  # the application's own per-population state


class AgentDefinition(Protocol):
    """An application, as AUTONMI runs it."""

    name: str
    knobs: Any

    def agents(self) -> Iterable[AgentSpec]:
        """Every agent of the campaign, in order."""

    def build(self, pop: PopulationContext) -> Any:
        """The agent of one population: a `ToolAgent`, or an `autonmi.scripted.ScriptedAgent`."""

    def stub(self, replica: int) -> Any:
        """A stub model, as a Flowgentic transport, for runs without model servers."""

    def rows(self, pop: PopulationContext) -> list[dict]:
        """One row per agent of the population, for the results and the checks.

        Each row carries `agent_id`, `finished` (it reported its result) and `simulations` (the
        tasks its agent's task tools completed, an agent that failed included: the run checks them,
        per population, against the tasks its engine completed), and anything else the application
        keeps. AUTONMI adds `status`, `error`, `t_start`, `t_end`,
        `suspensions`, `model_calls`, `model_wait_s` and `model_service_s`; rows are written to
        `<run>/app/agents-p<index>.jsonl`."""

    def verify(self, rows: list[dict], store: Any) -> list[Check]:
        """The application's checks on the whole campaign's rows."""

    def services(self, run_dir: Path, servers: int = 1) -> tuple[list, list[str]]:
        """The application's MCP servers (`servers` of them), started: their processes and URLs
        (none: `([], [])`)."""

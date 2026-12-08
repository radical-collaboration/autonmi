"""What an application gives AUTONMI, an agent definition, and the contract between the two.

An application gives an object with `name`, `knobs`, `agents()`, `build(pop)`, `rows(pop)`,
`verify(rows, store)`, `stub(replica)` and, if it has MCP servers, `services(run_dir, servers)`
(`AgentDefinition`). For a campaign whose agents call each other (`CampaignConfig.calls`), it also
gives `can_be_called(agent_id)`, and may give `called_input(agent_id, message)`
(`autonmi.calls`). `autonmi.conformance` checks a definition against this contract.

Its agents are of one of two kinds, by who picks each step: a `ToolAgent`, whose model picks
(Flowgentic's loop runs it), or an `autonmi.scripted.ScriptedAgent`, whose application code picks
and calls the model as a service. Roles (a screener, a planner) are the application's: prompts,
tools and a place in its workflow, any number of them on either kind.

When AUTONMI calls what:
- In the mini-app's process: `name` and `knobs` when the campaign is made; `services` at
  `start_services()`; `agents()` at `run()`, split in order into populations, and again at `check()`;
  `verify` at `check()`.
- In each population's process (the mini-app's locally; under Dragon a process of its own, which
  receives the definition pickled): `build(pop)` once, before any agent starts; `stub(r)` for each
  stub replica; the agents' steps, tools and callbacks, on the population's event loop; `rows(pop)`
  once every agent has ended.
- For a task tool: `suspend` and `prepare` when the task is submitted, on the population's event
  loop; the function in a worker (a thread, a spawned process, a Dragon pool worker); `output` when
  the task ends.

What AUTONMI guarantees:
- Each agent runs once, to an end: done, failed, cancelled or interrupted. One agent's failure
  never stops another.
- Agents start in `agents()` order, at most `max_live` live at once, suspended ones included.
- An agent that suspends has its state saved to the store. The host waits for every task it named
  and resumes it in the same process, with its state as the store gives it back and each task's
  value. No task is submitted again: tasks are keyed by agent, step and call.
- Every task is a task of the population's engine, and every model call goes through the
  population's fleet, which waits out a model server that goes away.
- Rows are written to `<run>/app/agents-p<index>.jsonl`, with AUTONMI's fields added.

What the application guarantees:
- The definition, its factory, its task functions and what it hands to a task live at a module's
  top level and pickle.
- `agents()` gives the same agents, with unique string ids, in the same order, every time.
- `build` only sets up; per-population state goes in `pop.state`.
- A task's function is safe to run again for the same call, with the same value and no harm:
  AUTONMI may run it again, as after a worker dies.
- The stub answers from the agent and its messages only, never from timing or from the population.
- `rows(pop)` gives one row per id in `pop.agent_ids`, whatever each agent's end; rows serialise to
  JSON and set none of AUTONMI's fields.
- `verify` returns checks and does not raise.
- Callbacks (`on_call`, `on_task`, `on_done`, a scripted agent's `lookup`, `remember`, `report`) are
  quick and never block the event loop. No code catches `asyncio.CancelledError`.
- It should keep everything an agent needs to go on in the agent's saved state and the store, not
  only in the population's memory. Not required yet: it will be, once a population's agents can
  resume in another process.

Errors: a tool-calling agent's model reads a failed task's error; a scripted agent fails, unless it
reads failures as values (`autonmi.scripted`). A model call that the fleet cannot complete fails its
agent. The run's report counts the agents by how they ended; an agent that ends without its result
(done, not finished) fails the run (the campaign's check `every_done_agent_has_its_result`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

__all__ = [
    "CALL_COUNTS",
    "REMOTE_ROW_FIELDS",
    "ROW_FIELDS",
    "TASK_COUNTS",
    "AgentDefinition",
    "AgentSpec",
    "Check",
    "PopulationContext",
    "ToolAgent",
]

TASK_COUNTS: dict[str, str] = {
    "tasks_ok": "ok",
    "tasks_failed": "error",
    "tasks_cancelled": "cancelled",
    "tasks_refused": "refused",
}
"""The task counts AUTONMI adds to every row: each field, and the outcome it counts in the tool
runtime's task records."""

CALL_COUNTS: dict[str, str] = {
    "calls_answered": "reply",
    "calls_failed": "failed",
    "calls_refused": "refused",
}
"""The call counts AUTONMI adds to every row when the agents call each other: each field, and the
outcome it counts among the calls the row's agent made (`autonmi.calls.CALL_OUTCOMES`)."""

REMOTE_ROW_FIELDS: tuple[str, ...] = (
    "turns",
    "turns_failed",
    "prompt_tokens",
    "output_tokens",
    "cached_prompt_tokens",
    "usage_partial",
    "session_ended",
    "pipeline",
)
"""The fields AUTONMI adds to every row of a remote-side agent (`autonmi.remote`): its turns that ended
and that failed, the engine's token counts summed over its turns, its turns whose usage the engine
reported as partial or, on an engine other than `"dragon-batch"`, did not report, whether its session
ended, and its inference pipeline. Not in `ROW_FIELDS`: a local-side application may name a field of its
own `turns` or `pipeline`."""

ROW_FIELDS: tuple[str, ...] = (
    "status",
    "error",
    "t_start",
    "t_end",
    "suspensions",
    "model_calls",
    "model_wait_s",
    "model_service_s",
    *TASK_COUNTS,
    *CALL_COUNTS,
)
"""The fields AUTONMI adds to every row, `CALL_COUNTS` when the agents call each other; an application's
rows set none of them. Remote-side agents' rows also get `REMOTE_ROW_FIELDS`."""


@dataclass(frozen=True)
class AgentSpec:
    """One agent: its id and its first input (a string, or OpenAI-format messages)."""

    id: str
    input: Any


@dataclass(frozen=True)
class Check:
    """One of the application's checks on the run's result.

    `missed` is for a check of the agents one by one: how many agents it found at fault. A campaign
    passes such a check when it found at least one and `CampaignConfig.agents_may_miss` allows that
    many. None, or 0 on a failed check: the check passes or fails as `ok` says.
    """

    name: str
    ok: bool
    detail: Any = None
    missed: int | None = None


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
    caller: Any = field(default=None, repr=False)  # the population's calls (autonmi.calls), when calls are on

    def call_tool(
        self, name: str = "call_agent", description: str | None = None, deadline_s: float | None = None
    ) -> Callable:
        """Return an inline tool for a `ToolAgent`'s tools, with which its model calls another agent.

        The tool is `name(agent_id, message)`. The agent waits in place for the reply, and the tool
        returns the reply's text, or a sentence that says why there is none: the call failed or was
        refused (`autonmi.calls.CALL_OUTCOMES`). The call is recorded; its message id is the caller's
        id and the model's tool call id.

        Args:
            name: The tool's name, as the model sees it.
            description: The tool's description, as the model sees it. None: AUTONMI's own.
            deadline_s: The call's deadline in seconds. None: `Calls.deadline_s`.

        Raises:
            RuntimeError: The campaign's agents do not call each other (`CampaignConfig.calls` is None).
        """
        if self.caller is None:
            raise RuntimeError("calls are off: set CampaignConfig.calls for the agents to call each other")
        return self.caller.tool(name, description, deadline_s)


class AgentDefinition(Protocol):
    """An application, as AUTONMI runs it.

    When its agents call each other (`CampaignConfig.calls`), it also has:

    - `can_be_called(agent_id) -> bool`: whether other agents may call the id. It gives the same
      answer for an id every time, in every process: a caller checks it before it sends, and the
      endpoint that serves the id checks it again. An id it accepts can be called whether or not it
      is one of `agents()`.
    - optionally, `called_input(agent_id, message)`: the first input of a run that answers a call
      to `agent_id`, as an `AgentSpec`'s input. Without it, the message itself.
    """

    name: str
    knobs: Any

    def agents(self) -> Iterable[AgentSpec]:
        """Return every agent of the campaign, in order: the same agents, with unique ids, on every call.

        Called in the mini-app's process at `Campaign.run()`, which splits them in order into
        populations, and again at `Campaign.check()`.
        """

    def build(self, pop: PopulationContext) -> Any:
        """Build the agent of one population.

        Called once in the population's process, before any of its agents starts.

        Returns:
            A `ToolAgent`, or an `autonmi.scripted.ScriptedAgent`.
        """

    def stub(self, replica: int) -> Any:
        """Return a stub model, as a Flowgentic transport, for runs without model servers.

        Called in the population's process after `build`, once per replica, when the population has
        no `model`. Its replies depend only on the agent (`flowgentic.host.current_agent()`) and the
        messages.

        Args:
            replica: Which of the population's stub replicas this is, from 0 to
                `PopulationConfig.stub_replicas` - 1.
        """

    def rows(self, pop: PopulationContext) -> list[dict]:
        """Return one row per agent of the population, whatever its end, for the results and the checks.

        Called once in the population's process, once every agent has ended. Each row carries
        `agent_id` and `finished` (the agent delivered its result: true only when its status is
        done), and anything else the application keeps. It may carry `simulations`, the
        application's own count of its agent's tasks that completed: the run checks it against
        AUTONMI's, agent by agent. AUTONMI adds the fields in `ROW_FIELDS`, which the application sets
        none of. Rows are written to `<run>/app/agents-p<index>.jsonl`.
        """

    def verify(self, rows: list[dict], store: Any) -> list[Check]:
        """Check the whole campaign's rows, in the mini-app's process at `Campaign.check()`.

        Args:
            rows: Every agent's row, population by population, with AUTONMI's fields.
            store: The campaign's store, which the populations wrote to.

        Returns:
            The application's checks. It does not raise: a failure is a `Check` that did not pass.
        """

    def services(self, run_dir: Path, servers: int = 1) -> tuple[list, list[str]]:
        """Start the application's MCP servers, and return once each listens.

        Called at `Campaign.start_services()`, in a thread of the mini-app's process, so it may block.
        The campaign stops the processes at `stop_services()`, with `autonmi.mcp.stop_servers`.

        Args:
            run_dir: The directory for the servers' files, `<run>/services`, which may not exist yet.
            servers: How many servers to start.

        Returns:
            The servers' processes (`subprocess.Popen`) and their URLs; `([], [])` for an application
            without MCP servers.
        """

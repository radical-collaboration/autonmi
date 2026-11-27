"""Remote-side agents, each a session of an agent-sessions service. Experimental.

Experimental and opt-in: outside AUTONMI's stability promise, it may change in any release. Local-side
agents, the default, run in their population's process on Flowgentic's agent host and loop. With
`PopulationConfig.remote`, each agent is a session of an `AgentSessions` service instead: a turn
takes one message and makes the agent's model calls and tool calls where the session runs, and a
`SessionRunner` takes the loop's place in the agent host. The design is
`docs/concepts/remote-agents.md`.

RHAPSODY's agent sessions on Dragon's Agent Batch Generator (`dragon.ai.agent.batch`) are not wired
yet: `start_service` raises `NotImplementedError`. Any other `AgentSessions` runs today.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from flowgentic.host import Agent, Finished

from autonmi.agent import ToolAgent

__all__ = ["AgentSessions", "RemoteAgents", "SessionRunner", "Turn", "runner", "start_service"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Turn:
    """One turn's result, as an `AgentSessions` service returns it.

    A turn has an answer or an error. A turn with an error failed, whatever its answer.

    Attributes:
        answer: The model's last reply, or None when the turn failed.
        error: Why the turn failed, or None when it has an answer.
        messages: The messages the turn added after the user's, in OpenAI Chat Completions JSON:
            the model's replies, their tool calls, and the tools' results.
        number: The turn's number in its session, from 0.
        elapsed_s: Seconds the turn took, as the service measured them.
    """

    answer: str | None
    error: str | None = None
    messages: list[dict] = field(default_factory=list)
    number: int = 0
    elapsed_s: float = 0.0

    def __post_init__(self) -> None:
        """Check that the turn has an answer or an error.

        Raises:
            ValueError: When it has neither.
        """
        if self.answer is None and self.error is None:
            raise ValueError("a turn has an answer or an error")

    @property
    def model_calls(self) -> int:
        """The model calls the turn made: one per model reply in `messages`."""
        return sum(1 for m in self.messages if m.get("role") == "assistant")

    @property
    def tool_calls(self) -> int:
        """The tool calls the model asked for in `messages`."""
        return sum(len(m.get("tool_calls") or ()) for m in self.messages if m.get("role") == "assistant")


class AgentSessions(Protocol):
    """A service of agent sessions, at RHAPSODY's boundary. Experimental.

    A session is one agent's conversation, which the service keeps from `open` to `close`. Its turns
    run one at a time, in the order they are sent. A turn takes one message, and makes the agent's
    model calls and tool calls until the model answers or the turn's rounds run out. A turn that
    fails adds nothing to the conversation, and the session goes on.

    The service must pickle: under Dragon each population's process gets a copy, and a campaign
    copies its settings, the service with them, to record them (`campaign.json` holds its `str`).
    An `open` that is cancelled or that times out may leave a session the runner never learns of,
    for the service to free.
    """

    async def open(
        self,
        agent_id: str,
        *,
        pipeline: str,
        system_prompt: str,
        mcp_servers: list[str],
        max_rounds: int,
        timeout_s: float,
    ) -> str:
        """Open a session for an agent.

        Args:
            agent_id: The agent's id, unique in the campaign.
            pipeline: The inference pipelines its model calls go to, by name.
            system_prompt: The agent's system prompt.
            mcp_servers: The URLs of the MCP servers whose tools the agent may call. They must be
                reachable from where the session runs.
            max_rounds: Model calls per turn, at most, each with the tool calls of its reply.
            timeout_s: Seconds per turn, at most.

        Returns:
            The session's id.
        """
        ...

    async def send(self, session: str, message: str) -> Turn:
        """Run one turn of a session, with `message` as the user's.

        Returns:
            The turn's result. A turn that fails returns its error rather than raising it.
        """
        ...

    async def close(self, session: str) -> None:
        """End a session and free what it holds."""
        ...


@dataclass(frozen=True)
class RemoteAgents:
    """How a population's agents run on the remote side. Experimental.

    Attributes:
        sessions: The service whose sessions run the agents.
        pipeline: The inference pipelines the sessions' model calls go to, by name.
        mcp_servers: The URLs of the MCP servers whose tools every session may call. They must be
            reachable from where the sessions run, so not on 127.0.0.1 unless the sessions run there.
        timeout_s: Seconds per turn: the service is asked to keep to it, and the runner fails an
            agent whose session has not opened, or whose turn has not returned, by then.
    """

    sessions: AgentSessions
    pipeline: str = "default"
    mcp_servers: tuple[str, ...] = ()
    timeout_s: float = 600.0

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            TypeError: When `mcp_servers` is one string, not a sequence of URLs.
            ValueError: When `timeout_s` is not positive.
        """
        if isinstance(self.mcp_servers, str):
            raise TypeError(f"mcp_servers is a sequence of URLs, not one string: ({self.mcp_servers!r},)")
        if not self.timeout_s > 0:
            raise ValueError(f"timeout_s is {self.timeout_s}: a turn needs a positive time")
        object.__setattr__(self, "mcp_servers", tuple(self.mcp_servers))


class SessionRunner:
    """Flowgentic's runner for remote-side agents: one session and one turn per agent. Experimental.

    The agent host drives it as it drives the loop, so the host still starts the agents, caps the
    live ones (and so the open sessions), and reports each one's end. `start` opens the agent's
    session, sends the agent's input as one turn, and closes the session however the turn ends,
    cancellation included. A turn with an answer finishes the agent, with the `Turn` as its output.
    A turn with an error, an error from the service, or a session or turn that outlasts `timeout_s`
    fails the agent.

    The agent's own tools are not given to the sessions: they call the settings' `mcp_servers`.
    The agent's `nudge` is not used.
    """

    def __init__(self, settings: RemoteAgents, agent: ToolAgent) -> None:
        """Make the runner for one population.

        Args:
            settings: The population's remote-side settings.
            agent: The population's agent, whose system prompt and `max_model_calls` each session
                gets.
        """
        self.settings = settings
        self.agent = agent
        self.opened = 0
        self.closed = 0
        self.close_errors = 0
        self.turns = 0
        self.turn_errors = 0
        self.timeouts = 0
        self.service_errors = 0
        self.model_calls = 0
        self.tool_calls = 0
        self._closing: set[asyncio.Task] = set()

    async def start(self, agent: Agent) -> Finished:
        """Run an agent's one turn in a session of its own.

        Args:
            agent: The agent the host starts. Its input is one user message: a string, or a single
                user message in OpenAI Chat Completions JSON.

        Returns:
            `Finished`, with the turn as its output.

        Raises:
            ValueError: When the input is not one user message; no session is opened then.
            RuntimeError: When the turn failed, with the turn's error.
            TimeoutError: When the session had not opened, or the turn had not returned, after
                `timeout_s`.
            Exception: What the service's `open` or `send` raised.
        """
        message = _message(agent.input)
        settings = self.settings
        try:
            async with asyncio.timeout(settings.timeout_s) as limit:
                session = await settings.sessions.open(
                    agent.id,
                    pipeline=settings.pipeline,
                    system_prompt=self.agent.system_prompt,
                    mcp_servers=list(settings.mcp_servers),
                    max_rounds=self.agent.max_model_calls,
                    timeout_s=settings.timeout_s,
                )
        except Exception as exc:  # noqa: BLE001 - counted, then raised again
            raise self._failed(exc, limit, f"the session of agent {agent.id!r} did not open") from None
        self.opened += 1
        try:
            try:
                async with asyncio.timeout(settings.timeout_s) as limit:
                    turn = await settings.sessions.send(session, message)
            except Exception as exc:  # noqa: BLE001 - counted, then raised again
                raise self._failed(exc, limit, f"the turn of agent {agent.id!r} gave no result") from None
            self.turns += 1
            self.model_calls += turn.model_calls
            self.tool_calls += turn.tool_calls
        finally:
            await self._close(agent.id, session)
        if turn.error is not None:
            self.turn_errors += 1
            raise RuntimeError(f"the turn of agent {agent.id!r} failed: {turn.error}")
        return Finished(turn)

    async def resume(self, agent: Agent, done: dict[str, Any]) -> Finished:
        """Never called: a remote-side agent does not suspend on AUTONMI's side.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError(f"agent {agent.id!r} is a remote-side agent, which does not suspend")

    async def aclose(self) -> None:
        """Wait for the sessions still closing, for at most `timeout_s`.

        A session whose agent was cancelled closes in the background; its population awaits this
        on its way out, so that its process does not end before its sessions close.
        """
        if self._closing:
            await asyncio.wait(set(self._closing), timeout=self.settings.timeout_s)

    def stats(self) -> dict:
        """Return the counts of sessions, turns, failures, and the turns' model and tool calls.

        `turns` counts the turns that returned, and `turn_errors` those of them that failed.
        `timeouts` and `service_errors` count the agents whose session did not open, or whose turn
        did not return, in time or because the service raised. A session that does not close is
        counted in `close_errors`.
        """
        return {
            "sessions_opened": self.opened,
            "sessions_closed": self.closed,
            "close_errors": self.close_errors,
            "turns": self.turns,
            "turn_errors": self.turn_errors,
            "timeouts": self.timeouts,
            "service_errors": self.service_errors,
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
        }

    def _failed(self, exc: Exception, limit: asyncio.Timeout, what: str) -> Exception:
        """Count a session that did not open or a turn that did not return, and say why."""
        if isinstance(exc, TimeoutError) and limit.expired():
            self.timeouts += 1
            return TimeoutError(f"{what} in {self.settings.timeout_s} s")
        self.service_errors += 1
        return exc

    async def _close(self, agent_id: str, session: str) -> None:
        """Close a session, even when the agent is cancelled meanwhile; never raise over the turn's end."""
        task = asyncio.ensure_future(asyncio.wait_for(self.settings.sessions.close(session), self.settings.timeout_s))
        self._closing.add(task)
        task.add_done_callback(lambda done: self._closed(done, agent_id, session))
        with contextlib.suppress(Exception):  # counted and logged by _closed
            await asyncio.shield(task)

    def _closed(self, task: asyncio.Future, agent_id: str, session: str) -> None:
        """Count a session's close, once it has ended."""
        self._closing.discard(task)
        error = "cancelled" if task.cancelled() else task.exception()
        if error is None:
            self.closed += 1
            return
        self.close_errors += 1
        log.warning("agent %r: its session %r did not close: %r", agent_id, session, error)


def runner(settings: RemoteAgents, agent: Any) -> SessionRunner:
    """Return the agent host's runner for a population of remote-side agents.

    Args:
        settings: The population's remote-side settings.
        agent: The population's agent, from the application's `build`.

    Returns:
        A `SessionRunner` over `settings.sessions`.

    Raises:
        TypeError: When `agent` is not a `ToolAgent`: a scripted agent's code picks its steps on
            AUTONMI's side.
    """
    if not isinstance(agent, ToolAgent):
        raise TypeError(f"remote-side agents are tool-calling agents (ToolAgent), not {type(agent).__name__}")
    if agent.tools:
        log.warning(
            "remote-side agents call the MCP servers of their settings (RemoteAgents.mcp_servers); "
            "the agent's own %d tools stay on this side, unused",
            len(agent.tools),
        )
    return SessionRunner(settings, agent)


async def start_service(runtime: Any) -> AgentSessions:
    """Start RHAPSODY's agent sessions on Dragon's Agent Batch Generator, under a runtime.

    Not wired yet. Until it is, give `RemoteAgents` an `AgentSessions` of your own.

    Args:
        runtime: The campaign's runtime, whose Dragon nodes would run the sessions.

    Raises:
        NotImplementedError: Always, until RHAPSODY's agent sessions are wired.
    """
    # To wire, in RHAPSODY: a backend with initialize() and shutdown(), as its vLLM inference backend
    # has, that starts Dragon's Agent Batch Generator and its inference pipelines, one per node, and
    # whose handle pickles into a population's process. In AUTONMI: the AgentSessions over that
    # backend, returned here, and its shutdown when the campaign closes.
    raise NotImplementedError(
        "RHAPSODY's agent sessions on Dragon's Agent Batch Generator (dragon.ai.agent.batch) are not "
        "wired yet: give RemoteAgents an AgentSessions of your own (docs/concepts/remote-agents.md)"
    )


def _message(value: Any) -> str:
    """Return an agent's input as the one user message a turn takes."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and "messages" in value:
        value = value["messages"]
    if isinstance(value, Sequence) and not isinstance(value, str) and len(value) == 1:
        value = value[0]
    if isinstance(value, Mapping) and value.get("role") == "user" and isinstance(value.get("content"), str):
        return value["content"]
    raise ValueError(
        "a remote-side agent's input is one user message: a string, or a single user message with string "
        f"content; not {type(value).__name__}"
    )

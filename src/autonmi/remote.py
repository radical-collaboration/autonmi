"""Remote-side agents: each agent a session on Dragon's side, reached through RHAPSODY.

Not implemented yet: this module holds the interface and the seams for the wiring. The design is
`docs/concepts/remote-agents.md`.

Local-side agents, the default, run in their population's process on Flowgentic's agent host and
loop. Each model call goes through the population's fleet to a model server, with the whole
conversation. Remote-side agents (`PopulationConfig.remote`) are each a long-lived session of
RHAPSODY's agent sessions, which Dragon's Agent Batch Generator runs. The session holds the agent's
conversation and runs its turns on Dragon's side, one at a time, in order.

The path is AUTONMI, Flowgentic, RHAPSODY, Dragon: AUTONMI never calls Dragon. Flowgentic keeps the
agent host, the loop and the fleet. Each turn is a model call that the fleet admits, routes and
counts, sent by a fleet transport that speaks `AgentSessions` instead of HTTP. The tools run where
they run for local-side agents: task tools as tasks on the population's engine, MCP tools through
the tool service.

Until they are wired, `start_service` and `transports` raise `NotImplementedError`. A campaign given
`remote` raises it from `start_services`, before it starts anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

__all__ = ["AgentSessions", "RemoteAgents", "start_service", "transports"]

_NOT_WIRED = "remote-side agents are not wired yet (docs/concepts/remote-agents.md): {what}"


@dataclass(frozen=True)
class RemoteAgents:
    """How a population's agents run on the remote side.

    Attributes:
        model: The model's name, as the service serves it.
        max_tokens: Tokens per turn.
        timeout_s: Seconds per turn, its wait on Dragon's side included.
        service: The service's handle, from `start_service`, which the campaign fills in. It pickles
            into a population's process, as the tool services' Dragon queues do.
    """

    model: str
    max_tokens: int = 512
    timeout_s: float = 600.0
    service: Any = None


class AgentSessions(Protocol):
    """RHAPSODY's agent sessions: what the remote side offers, at RHAPSODY's boundary.

    A session is one agent's conversation, which the service holds from `open` to `close`. Its turns
    run one at a time, in the order they are sent. Messages, tool schemas and replies are OpenAI Chat
    Completions JSON, as a vLLM server's. A session never calls a tool: a turn returns the model's
    tool calls, and the next turn brings their results.
    """

    async def open(self, agent_id: str, *, model: str, system_prompt: str | None, tools: list[dict]) -> str:
        """Open a session for an agent, and return the session's id.

        Args:
            agent_id: The agent's id, unique in the campaign.
            model: The model's name.
            system_prompt: The system message the session puts first; None: none.
            tools: The tools' JSON schemas, as Chat Completions' `tools`: what the model may call.
        """
        ...

    async def turn(self, session: str, number: int, messages: list[dict], **sampling: Any) -> dict:
        """Run one turn: add `messages` to the conversation, call the model, and add its reply.

        Args:
            session: The session's id.
            number: The turn's number in the session, from 0. A turn sent again with a number the
                session has run returns that turn's reply and adds nothing, so a call that the fleet
                sends again after a failure is not added twice.
            messages: What the conversation lacks: the agent's first input, a user's message, or the
                results of the previous turn's tool calls.
            **sampling: This turn's settings, such as `max_tokens`, `temperature` and `extra_body`.

        Returns:
            A Chat Completions response: `choices[0].message`, with its content and `tool_calls`;
            `choices[0].finish_reason`; and `usage`, with the prompt, completion and cached tokens.
        """
        ...

    async def close(self, session: str) -> dict:
        """End the session and free what it holds; return its counts.

        The counts are the session's turns and tokens, and the times the service measured.
        """
        ...


async def start_service(settings: RemoteAgents, runtime: Any) -> Any:
    """Start the agent sessions' service for a campaign, under its runtime; return its handle.

    `Campaign.start_services` calls it first, so that a campaign that cannot run its agents on the
    remote side has started nothing. The campaign hands the handle to every population in
    `RemoteAgents.service`.

    TODO(Aymen): RHAPSODY's agent sessions on Dragon's Agent Batch Generator. A RHAPSODY backend with
    `initialize()` and `shutdown()`, as RHAPSODY's vLLM inference backend has, that offers
    `AgentSessions` through a handle that pickles into a population's process.

    TODO(Andrew): start it here through RHAPSODY's API, and stop it in `Campaign.close`.

    Raises:
        NotImplementedError: Always, until it is wired.
    """
    raise NotImplementedError(_NOT_WIRED.format(what="RHAPSODY's agent sessions"))


def transports(settings: RemoteAgents) -> list:
    """Return the population fleet's replicas for remote-side agents.

    The fleet admits, routes and counts each turn as it does each call to a model server. The agent
    loop, the tools and the store do not change.

    TODO(Andrew): a Flowgentic fleet transport (`flowgentic.fleet.Transport`) over
    `settings.service`, one per inference pipeline the service runs, so that the fleet's caps hold
    per pipeline. Its `complete(messages, tools, **kwargs)`:

    - opens the current agent's session at the agent's first call (`flowgentic.host.current_agent()`),
      with the system prompt and the tools' schemas the loop sends;
    - sends the messages the session lacks, with the turn's number, and reads the reply with
      `flowgentic.fleet.parse_completion`;
    - opens a new session with the whole conversation when the conversation no longer extends the
      session's, as after the loop's `trim`, or when the service has lost the session: Flowgentic
      still holds every message.

    It closes the agent's session when the agent ends: on the fleet's `agent_done`, which a transport
    does not hear yet.

    Raises:
        NotImplementedError: Always, until it is wired.
    """
    raise NotImplementedError(_NOT_WIRED.format(what="Flowgentic's transport for agent sessions"))

"""Remote-side agents: each agent a session on Dragon's side, reached through RHAPSODY.

Not implemented yet: this module holds the interface and the seams for the wiring. The design is
`docs/concepts/remote-agents.md`.

Local-side agents, the default, run in their population's process on Flowgentic's agent host and
loop. The loop makes each model call through the population's fleet, and runs each tool call on
AUTONMI's side. Remote-side agents (`PopulationConfig.remote`) are each a long-lived session of
Dragon's Agent Batch Generator, reached through RHAPSODY. A session keeps the agent's conversation
and runs its turns in order. A turn takes one message and makes the agent's model calls and tool
calls on Dragon's side, until the model answers.

The stack is AUTONMI, Flowgentic, AsyncFlow, RHAPSODY, Dragon: AUTONMI never calls Dragon.
Flowgentic keeps the agent host, which starts the agents, caps the live ones and reports each one's
end. A session runner takes the loop's place. The population's fleet has no model call to admit,
since the sessions make them on Dragon's side. The design note's proposal puts Flowgentic there
too: a fleet as the sessions' model client, and the population's tool runtime as an MCP server for
its task tools.

Until they are wired, `start_service` and `runner` raise `NotImplementedError`. A campaign given
`remote` raises it from `start_services`, before it starts anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from autonmi.agent import ToolAgent

__all__ = ["AgentSessions", "RemoteAgents", "runner", "start_service"]

_NOT_WIRED = "remote-side agents are not wired yet (docs/concepts/remote-agents.md): {what}"


@dataclass(frozen=True)
class RemoteAgents:
    """How a population's agents run on the remote side.

    Attributes:
        pipeline: The service's inference pipelines that the sessions' model calls go to, by name:
            each session uses that pipeline's replica on its own node.
        timeout_s: Seconds per turn.
        service: The service's handle, from `start_service`, which the campaign fills in. It pickles
            into a population's process, as the tool services' Dragon queues do.
    """

    pipeline: str = "default"
    timeout_s: float = 600.0
    service: Any = None


class AgentSessions(Protocol):
    """RHAPSODY's agent sessions: what the remote side offers, at RHAPSODY's boundary.

    A session is one agent's conversation, which the service keeps from `open` to `close`. Its turns
    run one at a time, in the order they are sent. A turn takes one message, and makes the agent's
    model calls and tool calls until the model answers or the turn's rounds run out. Messages are
    OpenAI Chat Completions JSON.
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
        """Open a session for an agent, and return the session's id.

        Args:
            agent_id: The agent's id, unique in the campaign.
            pipeline: The inference pipelines its model calls go to, by name.
            system_prompt: The agent's system prompt.
            mcp_servers: The URLs of the MCP servers whose tools the agent may call. They must be
                reachable from where the session runs.
            max_rounds: Model calls per turn, at most, each with the tool calls of its reply.
            timeout_s: Seconds per turn.
        """
        ...

    async def send(self, session: str, message: str) -> dict:
        """Run one turn with `message` as the user's, and return the turn's result.

        A turn that fails adds nothing to the conversation, and the session goes on.

        Returns:
            `turn`, the turn's number in the session, from 0; `answer`, the model's last reply, or
            None when the turn failed; `error`, why it failed, or None; `messages`, those the turn
            added, the model's tool calls and their results included; and `elapsed_s`.
        """
        ...

    async def close(self, session: str) -> None:
        """End the session and free what it holds."""
        ...


async def start_service(settings: RemoteAgents, runtime: Any) -> Any:
    """Start the agent sessions' service for a campaign, under its runtime; return its handle.

    `Campaign.start_services` calls it first, so that a campaign that cannot run its agents on the
    remote side has started nothing. The campaign hands the handle to every population in
    `RemoteAgents.service`.

    TODO(Aymen): RHAPSODY's agent sessions on Dragon's Agent Batch Generator. A RHAPSODY backend with
    `initialize()` and `shutdown()`, as RHAPSODY's vLLM inference backend has. It starts the
    inference pipelines, one per node, and offers `AgentSessions` through a handle that pickles into
    a population's process. With the design note's proposal, it also installs a Flowgentic fleet
    client as the sessions' model client, through Dragon's factory hook, in every Batch process before
    its first session.

    TODO(Andrew): start it here through RHAPSODY's API, and stop it in `Campaign.close`.

    Raises:
        NotImplementedError: Always, until it is wired.
    """
    raise NotImplementedError(_NOT_WIRED.format(what="RHAPSODY's agent sessions"))


def runner(settings: RemoteAgents, agent: ToolAgent) -> Any:
    """Return the population's runner for remote-side agents, whose agents are sessions.

    The agent host drives it as it drives the loop: it starts the agents, caps the live ones and
    reports each one's end. The population's fleet makes no call: the sessions make the model calls,
    on Dragon's side. Tool-calling agents only: a scripted agent's code picks its steps on AUTONMI's
    side.

    TODO(Andrew): a Flowgentic runner (`flowgentic.host.Runner`) over `settings.service`. Its
    `start(agent)`:

    - opens the agent's session with `agent.system_prompt`, the URLs of the MCP servers behind its
      MCP tools, and `agent.max_model_calls` as the turn's rounds;
    - sends the agent's input as one turn, and returns `Finished` with the turn's messages, or fails
      the agent with the turn's error;
    - closes the session, however the agent ends.

    It counts each agent's model calls and tool calls from the turn's messages, for the rows. With
    the design note's proposal, the URL of the population's tool runtime, serving its task tools over
    MCP, is among each session's MCP servers. Inline tools have no place on the remote side.

    Raises:
        NotImplementedError: Always, until it is wired.
    """
    raise NotImplementedError(_NOT_WIRED.format(what="Flowgentic's runner for agent sessions"))

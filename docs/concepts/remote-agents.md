# Remote-side agents

!!! warning "Experimental"
    Remote-side agents are opt-in and outside the stability promise of AUTONMI's releases: their
    interface (`autonmi.remote`) may change in any release. A run that does not ask for them runs as
    before.

A **local-side** agent runs in its population's process, on Flowgentic's loop, and every model call
goes through the population's fleet ([Populations](populations.md)). A **remote-side** agent runs in an
agent backend of RHAPSODY's, the *engine*. The engine holds the agent's conversation and makes its model
calls. AUTONMI sends it turns.

This version runs remote-side agents on an engine that a factory gives, such as RHAPSODY's echo engine
for tests, with their tools served by Flowgentic's tool bridge. Still to come: Dragon's agents
(`dragon.ai.agent.batch`, through RHAPSODY's `DragonAgentBackend`) and their vLLM inference pipelines.

## What it needs

Two pieces that no release has yet:

- **RHAPSODY's agent contract** (`rhapsody.backends.agents`): `AgentSpec`, `TurnResult` and the
  `AgentBackend` every engine implements, with its echo engine (`rhapsody.testing.echo_agent`).
  `requirements-remote.txt` pins the RHAPSODY commit AUTONMI is tested with. That commit has all of
  RHAPSODY 0.8.0, and reports that version, but it is not a release: installing it replaces the
  release's code, so install it, without its dependencies, in an environment of its own. As it reports
  the release's version, force the reinstall:

  ```bash
  uv pip install --no-deps --reinstall -r requirements-remote.txt
  ```

- **Flowgentic's owner of remote agents** (`flowgentic.remote`): `RemoteRunner`, the runner that
  Flowgentic's agent host drives for each remote-side agent, and `ToolBridge`, which serves an agent's
  tools to the engine over MCP. `requirements-remote.txt` pins the Flowgentic commit AUTONMI is tested
  with. That commit reports an older version than AUTONMI requires, but it has all of the release that
  AUTONMI uses.

Without them, a campaign with remote-side populations raises `ImportError` as it is made, saying what is
missing; a population whose agents have tools raises it without the tool bridge. The campaign also
imports what `engine` and `assign` name then, so that a name that is wrong fails before anything starts.
The tests of remote-side agents (`tests/test_remote.py`) skip without these pieces.

## Turn it on

```python
from autonmi import CampaignConfig, PopulationConfig
from autonmi.remote import RemoteAgents

remote = RemoteAgents(engine="rhapsody.testing.echo_agent:EchoAgentBackend")
config = CampaignConfig(run_dir="runs/remote", populations=2, population=PopulationConfig(remote=remote))
```

Every population of the campaign is then remote-side. `RemoteAgents`' settings are in
[Settings](../reference/settings.md#remoteagents).

## How a run goes

- **The engine.** `Campaign.start_services` makes the engine with its factory, in the campaign's
  process, in a RHAPSODY `Session` of its own (`autonmi.remote.AgentService`). One engine serves every
  population. `stop_services` closes the session, which stops every agent still live.
- **The populations** run as AsyncFlow blocks in the campaign's process, as local ones do. Each one runs
  its agents on Flowgentic's agent host, which starts at most `max_live` at once, with Flowgentic's
  `RemoteRunner` as their runner in place of the loop and the fleet.
- **An agent.** The runner builds the agent's `AgentSpec` with AUTONMI's factory and starts the agent on
  the engine. It sends the agent's input, a string or one user message, as one turn, and then, if the
  application's `nudge` gives a message, that message as a second turn; an agent whose session ended
  with its first turn gets no nudge. It then stops the agent, whatever its end, before the agent's
  slot on the host is free again. A cancelled agent is stopped in the background; the population waits
  for those stops, at most `stop_timeout_s`, before it ends.
- **The spec.** From the application's `ToolAgent`: `system_prompt` is the agent's `role`,
  `max_model_calls` its `max_tool_call_iterations`, and `turn_timeout_s` its `turn_timeout`. The engine
  bounds the model calls of each turn, so a nudged agent may make up to twice `max_model_calls`, where a
  local-side agent makes at most that many over its run. The engine
  makes the model calls, so `model_kwargs` and `on_call` are not used; the population warns once when
  they are set. `on_done` gets Flowgentic's `RemoteOutput`: the last turn's `answer`, and every turn's
  record in `turns`.
- **Tools.** When the application's agent has tools, each population serves them with Flowgentic's
  `ToolBridge`, over the population's tool runtime, while its agents run. Each agent's spec names the
  bridge's URL for that agent, `http://<bridge_host>:<port>/agents/<agent id>/mcp`, with the bridge's
  bearer token, as its MCP server, alias `app`. A call runs as its agent: task tools run as tasks of the
  population's engine, MCP tools through the campaign's tool services, and inline tools in the
  population, as a local-side agent's do, and the rows count the tasks as before. A tool's error goes
  back to the model as an error result. A task tool's call holds until its task ends, inside the turn,
  so `turn_timeout_s` must cover the longest task. A task tool's `suspend` does not apply: in today's
  agent contract a turn runs to its end (RHAPSODY's D3 reserves a suspended turn).
- **Pipelines.** Each population's agents get a pipeline by name: `pipeline` names one for every
  population, or one per population, and `assign`, `"module:function"` of an agent's id, picks one per
  agent in its place. Under Dragon the name will pick the vLLM pipeline the agent's model calls go to; on another
  engine it is a label in the rows.

An agent that does not start (its spec could not be built, `assign` raised, or the engine refused it) fails. So does an
agent whose turn fails, or whose session ends; nothing starts it again. Each agent's failure ends that
agent only.

## What it does not run

A campaign refuses, before it writes anything, remote-side populations with:

- `engine="dragon"` or `runtime="dragon"`, not wired in yet (`NotImplementedError`);
- with another engine, Dragon's settings: `max_history_messages` or `start_timeout_s` other than their
  defaults, or a pipeline's `model` or `hardware` (`NotImplementedError`). That engine would not use them;
- a population `backend` other than `"concurrent"`: remote-side populations run in the campaign's
  process;
- calls between agents (`CampaignConfig.calls`). A turn runs to its end: an agent whose turn waits on a
  call to an agent whose turn waits on it would wait until a timeout. Calls will need a turn that ends
  with the call pending, and gets the reply in its next turn;
- `simulation_gpus`, or a pipeline per population whose count is not the populations'.

`PopulationConfig` refuses `remote` with `model` (the model calls are the engine's), with `gpus`, and
with `conversations` (the engine holds the agents' conversations, and no runner of the population
records them). A remote-side population refuses scripted agents (`TypeError`), and its tool bridge
refuses agent tools and, without the campaign's tool services, MCP tools (`ValueError`). The campaign
warns for each of the fleet's settings that is set (`cap_requests`, `cap_tokens`, `reply_reserve`,
`stub_replicas`): no fleet makes remote-side agents' model calls.

The tool bridge serves plain HTTP: the bearer token crosses the network in the clear. `bridge_host` must
be an address on a network only the engine's workers reach. `RemoteAgents` refuses an address for
every interface (`0.0.0.0` or `::`, however written), one with spaces, and brackets or colons around
anything but an IPv6 address (a port, say). The campaign also resolves a name before anything starts,
and refuses one that does not resolve, or resolves to every interface.

## Scale

Everything runs in the campaign's process, on its event loop: the engine, every population's agent host
and tool bridge, and the runner of each agent. That holds the echo engine's tests and small runs;
Dragon's engine will run its agents in processes of its own. After each turn that ends DONE,
Flowgentic's runner also puts the agent's state in the store, its whole conversation so far included, so
that it could start the agent again from it; AUTONMI never asks it to (`max_restarts=0`), and the runner
deletes that state when the agent ends.

## Rows, stats and checks

Every remote-side agent's row has AUTONMI's usual fields, with:

- `model_calls`: the engine's model calls, summed over the agent's turns;
- `model_wait_s` and `model_service_s`: None, as the engine reports no times per model call;
- `suspensions`: 0, as no remote-side turn suspends today.

It also has `REMOTE_ROW_FIELDS`, which AUTONMI sets on remote-side rows over what the application's rows
give. The conformance kit runs agents on the local side, so its clause C16 leaves them out: a local-side
application may name a field of its own `turns` or `pipeline`.

| Field | What |
|---|---|
| `turns`, `turns_failed` | the agent's turns that ended DONE, and that failed |
| `prompt_tokens`, `output_tokens`, `cached_prompt_tokens` | the engine's token counts, summed over its turns |
| `usage_partial` | turns the engine ran whose usage it did not report, or reported as partial |
| `session_ended` | whether the agent's session ended with a turn |
| `pipeline` | the agent's pipeline; None if it did not start |

Each population's `population.json` has the runner's counts in `runner` (agents started, refused,
stopped, and not stopped, with why), `fleet_calls` None, and a `remote` section: the engine, the agents
by pipeline (the agents that started), the turns by end, the sends, the sessions that ended, the usage
summed, the turns found twice, and the tool bridge's counts in `bridge` (None without tools): its calls
by kind and by end, the requests it refused, and its set-up errors. The run directory's `remote/` holds
the session's files, and `remote/service.json` the engine's agents by state as its stop began, and what
the stop raised. In the store, the runner keeps each live agent's state under `remote/p<index>/`,
AUTONMI's prefix (C11), and deletes it when the agent ends.

The campaign adds four checks:

- `remote_agents_stopped`: each population's runner counted its agents' starts and stops, and stopped
  every agent it started, without an error, and none was left running;
- `remote_turns_reported_once`: no turn ended twice, no send was reported twice, and the runner's counts
  of the turns that ended and that failed are those in the rows. A send whose agent was cancelled during
  its turn is not reported, so the runner may count more sends;
- `remote_usage_complete`: every turn the engine ran reported its usage, none of it partial;
- `remote_tools_served`: each population's tool bridge had no set-up errors, refused no request for
  want of its token, and had no call still in flight once its agents had ended. A tool's own error is
  the model's to read, not a failure. A request without the token fails it, even a port scan's: on a
  network that only the engine's workers reach, none should come, so one is worth a look.

The run compares no fleet's calls with the rows, and no model server's tokens: no fleet makes
remote-side agents' model calls, so it registers neither `fleet_calls_match_the_rows` nor
`tokens_match_the_servers`.

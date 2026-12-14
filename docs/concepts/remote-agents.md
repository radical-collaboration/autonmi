# Remote-side agents

!!! warning "Experimental"
    Remote-side agents are opt-in and outside the stability promise of AUTONMI's releases: their
    interface (`autonmi.remote`) may change in any release. A run that does not ask for them runs as
    before.

A **local-side** agent runs in its population's process, on Flowgentic's loop, and every model call
goes through the population's fleet ([Populations](populations.md)). A **remote-side** agent runs in an
agent backend of RHAPSODY's, the *engine*. The engine holds the agent's conversation and makes its model
calls. AUTONMI sends it turns. The two are points on one continuum, which differ in what runs the
agent's loop and what hosts it ([A continuum of agents](../design/principles.md#a-continuum-of-agents)).

This version runs remote-side agents on Dragon's agents (`dragon.ai.agent.batch`, through RHAPSODY's
`DragonAgentBackend`, or its `DragonBatchAgentBackend` with `engine="dragon-batch"`), with a Dragon Batch
runtime and vLLM inference pipelines, on one node; or on an
engine that a factory gives, such as RHAPSODY's echo engine for tests. Flowgentic's tool bridge serves
the agents' tools.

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

- **Flowgentic's runner for remote agents** (`flowgentic.remote`): `RemoteRunner`, which
  Flowgentic's agent host drives for each remote-side agent, and `ToolBridge`, which serves an agent's
  tools to the engine over MCP. `requirements-remote.txt` pins the Flowgentic commit AUTONMI is tested
  with. That commit reports an older version than AUTONMI requires, but it has all of the release that
  AUTONMI uses.

Dragon's engine also needs a Dragon build that has its agent package (`dragon.ai.agent.batch`), which no
Dragon release has yet. Two engines run Dragon's agents, with the same settings. `engine="dragon"` is RHAPSODY's `DragonAgentBackend`, whose agents call the
model through a client of RHAPSODY's and whose turns report token counts. `engine="dragon-batch"` is
RHAPSODY's `DragonBatchAgentBackend`: it starts each agent as the agent package's `start_agents` does (the
package's `agent_session` on a Batch runtime session), sends its turns through that session, and stops it
with `stop_agents`; the agents make their model
calls with Dragon's own client, on the input queue their spec gives for their node, and their turns
report no token counts. The build also needs its inference package (`dragon.ai.inference`) and vLLM,
unless a test stands in for the model; and `aiohttp`, the one package that RHAPSODY's Dragon backends import besides
Dragon. Install `aiohttp` alone (`pip install aiohttp`), not RHAPSODY's `ai` or `dragon` extras: they
install Dragon from PyPI (`dragonhpc`), and the `ai` extra also PyTorch and vLLM built for CUDA, over the
site's own Dragon and vLLM, such as a ROCm build. A pipeline's `chat_template_kwargs` need a Dragon
whose agents take them ([Turn it on](#turn-it-on)).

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

On Dragon's engine, each `Pipeline` names a model, and the populations' agents send their model calls to
the pipeline that `pipeline` (or `assign`) names:

```python
from autonmi.remote import Pipeline, RemoteAgents

remote = RemoteAgents(
    engine="dragon",
    pipelines=(Pipeline("qwen", {"model_name": "Qwen/Qwen3-8B"}, {"num_gpus": 1}),),
    pipeline="qwen",
    batch={"num_nodes": 1},
)
```

The campaign keeps the runtime `"local"`, and its script runs under the Dragon launcher, on one node:
`dragon -s script.py`. A model that needs a Hugging Face token reads it from `HF_TOKEN`.

A pipeline's `chat_template_kwargs` go to the model's chat template on every model call of its agents:
`Pipeline("qwen", {"model_name": "Qwen/Qwen3-8B"}, chat_template_kwargs={"enable_thinking": False})`
turns Qwen3's thinking off. Without them, a model whose template thinks by default, as Qwen3's does,
thinks on the remote side, where the local side turns thinking off by default (`ModelSettings.thinking_off`).
They are the pipeline's, so agents that think and agents that do not need two pipelines. They need
RHAPSODY's `DragonAgentOptions` with its `chat_template_kwargs` field, which the commit that
`requirements-remote.txt` pins has, and a Dragon build whose agents' `AgentSpec` takes
`chat_template_kwargs`.

Without either, the campaign refuses a pipeline that sets them (`ImportError`, naming what lacks them),
before anything starts; pipelines that set none run as before. Dragon checks the keys as each
agent starts, and refuses those it sets from the request's other fields, such as `tools` and `messages`:
every agent of that pipeline then fails to start.

## How a run goes

- **The engine.** `Campaign.start_services` starts the engine in the campaign's process, in a RHAPSODY
  `Session` of its own (`autonmi.remote.AgentService`). One engine serves every population. On
  Dragon's engine it starts a Batch runtime (RHAPSODY's `DragonExecutionBackend`, with `batch`), then
  each pipeline (a `DragonVllmInferenceBackend`, in async streaming unless the pipeline's `model` turns
  it off), then the agents (`DragonAgentBackend`, or `DragonBatchAgentBackend`), each agent a session
  of the Batch runtime; if one
  fails to start, or the session cannot be made, it shuts down those that started. On another engine
  it calls the factory. `stop_services` stops the agent backend first, which stops every agent still
  live, then each pipeline, then the Batch runtime, each one even when one before it failed or was
  cancelled; then it raises the cancellation, or else the first error.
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
  they are set. On Dragon's engine, a pipeline's `chat_template_kwargs` reach the model's chat template,
  to turn thinking off, say, the same on every call; `model_kwargs` that change from call to call have no
  counterpart there. `on_done` gets Flowgentic's `RemoteOutput`: the last turn's `answer`, and every
  turn's record in `turns`.
- **Tools.** When the application's agent has tools, each population serves them with Flowgentic's
  `ToolBridge`, over the population's tool runtime, while its agents run. Each agent's spec names the
  bridge's URL for that agent, `http://<bridge_host>:<port>/agents/<agent id>/mcp`, with the bridge's
  bearer token, as its MCP server, alias `app`. A call runs as its agent: task tools run as tasks of the
  population's engine, MCP tools through the campaign's tool services, and inline tools in the
  population, as a local-side agent's do, and the rows count the tasks as before. A tool's error goes
  back to the model as an error result. A task tool's call holds until its task ends, inside the turn,
  so `turn_timeout_s` must cover the longest task. A task tool's `suspend` does not apply: in today's
  agent contract a turn runs to its end (RHAPSODY's D3 reserves a suspended turn). The agent's MCP
  server has `turn_timeout_s` as its `timeout`: Dragon's MCP client waits that long for every request, a
  tool call included, and a shorter timeout would end a longer call. Without a turn timeout, the
  server's timeout is the tool bridge's default, 600 s, so no tool call may take longer, though the turn
  has no limit.
- **Pipelines.** Each population's agents get a pipeline by name: `pipeline` names one for every
  population, or one per population, and `assign`, `"module:function"` of an agent's id, picks one per
  agent in its place. On Dragon's engine the name picks the vLLM pipeline the agent's model calls go to:
  its spec's Dragon options (`DragonAgentOptions`) map every host of the Batch runtime to that pipeline's
  input queue, and set `max_history_messages` and the pipeline's `chat_template_kwargs`, when it gives
  them. The agents of one pipeline share those options. On another engine the name is a label in the
  rows.
- **GPUs.** Dragon places every pipeline on the first GPUs of its nodes (`hardware`'s `num_gpus`, all of
  them by default), so pipelines on one node share GPUs. vLLM takes 95% of a GPU's memory by default:
  give each pipeline a `gpu_memory_utilization` in its `model` that leaves room for the others, such as
  `0.45` for each of two.

An agent that does not start (its spec could not be built, `assign` raised, or the engine refused it) fails. So does an
agent whose turn fails, or whose session ends; nothing starts it again. Each agent's failure ends that
agent only.

## What it does not run

A campaign refuses, before it writes anything, remote-side populations with:

- `runtime="dragon"`, not wired in yet (`NotImplementedError`): the populations run in the campaign's
  process, which holds the engine's session, so Dragon's engine runs with the runtime `"local"`, under
  the Dragon launcher;
- with another engine, Dragon's settings: `max_history_messages`, `start_timeout_s` or `batch` other
  than their defaults, or a pipeline's `model`, `hardware` or `chat_template_kwargs` (`ValueError`).
  That engine would not use them;
- a population `backend` other than `"concurrent"`: remote-side populations run in the campaign's
  process;
- calls between agents (`CampaignConfig.calls`). A turn runs to its end: an agent whose turn waits on a
  call to an agent whose turn waits on it would wait until a timeout. Calls will need a turn that ends
  with the call pending, and gets the reply in its next turn;
- `simulation_gpus`, or a pipeline per population whose count is not the populations'.

`RemoteAgents` refuses Dragon's engine without pipelines, a pipeline whose `model` names no
`model_name`, and a `stop_timeout_s` of zero, and refuses any timeout that is not a finite number.
`Pipeline` refuses a `model`, `hardware` or `chat_template_kwargs` that is not a dict, and a `model`
with `hf_token`, which `campaign.json` would record. On Dragon's engine, the campaign refuses a field
that Dragon's `ModelConfig` or `HardwareConfig` does not have; Dragon checks the fields' values only as
the pipeline starts. Dragon's engine runs on one node for now ([Scale](#scale)). On more, an agent with tools
needs a `bridge_host` that every host reaches: a population refuses a loopback address there.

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

## Node-local inference on Dragon

`RemoteAgents.node_local_inference=True` makes an agent select the inference queue on its
actual execution host, rather than the single queue of its logical pipeline. It also creates
that queue's internal channels on the inference host, through RHAPSODY's
`DragonVllmInferenceBackend.input_queue_host` and `allocation_hosts()`. RHAPSODY owns the
Dragon topology lookup and placement policy; AUTONMI passes only hostnames. Install a RHAPSODY version with that API
first; the pinned older version runs the default mode but refuses this one.

For a runtime over two nodes, define one physical pipeline at each node offset:

```python
remote = RemoteAgents(
    engine="dragon-batch",  # also works with "dragon"
    pipelines=tuple(
        Pipeline(
            f"model-{i}",
            {"model_name": model_directory},
            {"num_nodes": 1, "num_gpus": 8, "node_offset": i},
        )
        for i in range(2)
    ),
    pipeline="model-0",  # logical label; the agent's host selects the physical pipeline
    batch={"num_nodes": 2, "workers_per_node": 8},
    bridge_host=campaign_network_address,
    node_local_inference=True,
)
```

Requirements: one single-node pipeline for every runtime node, unique offsets from zero,
Batch spanning the same nodes, and identical model and chat-template settings on every pipeline.
Different models cannot silently replace an agent's selected model. Configurations that violate
these requirements fail; no cross-node inference fallback is used.

Host mapping follows `System.nodes` in the same order as Dragon inference's `node_offset`, not
alphabetically sorted hostnames. AUTONMI gives every logical pipeline the same host-to-queue map;
Dragon's agent runtime selects its entry using the agent's execution hostname. A common model-client
cache key shares the client per host. `remote/service.json` records physical `pipeline_hosts`.

The placement policy puts the input queue's channels in that host's default memory pool.
RHAPSODY retains queue ownership and shutdown behavior. Tool bridges, simulation workers, and
agent placement are unchanged; multi-node agents with tools still need a reachable bridge address.
This mode does not require each population's agents to stay on one node.

The default is False and retains the existing selected-pipeline routing. Pipeline startup remains
concurrent in both modes. `tests/dragon_node_local.py` checks real queue channel placement and
agent-host routing with fake inference workers, without loading model weights.

## Native tool registries (experimental)

Dragon agents may execute an application's native registry instead of calling the
population's MCP ToolBridge. This is opt-in; existing remote tool execution is unchanged.

```python
remote = RemoteAgents(
    engine="dragon-batch",
    pipelines=(Pipeline("model", {"model_name": "/models/example"}),),
    pipeline="model",
    native_tools="myapp.dragon_tools:registry",
    native_tool_context={"store_descriptor": "application-owned descriptor"},
)
```

The `module:registry` reference is passed to RHAPSODY's `AgentSpec.tools`. It is
resolved by Dragon on its execution workers, not imported by the campaign process.
The module and its dependencies must be available on every worker. Both `dragon`
and `dragon-batch` support this; other engine factories are refused. No direct
Dragon imports are added to AUTONMI by this mode. Application adapters may import Dragon.

The application's `ToolAgent` must have `tools=[]` and no `on_task` callback.
Mixing these with a native registry is rejected rather than silently ignoring them.
`native_tool_context` is copied into Dragon's per-agent options; it must contain
serializable configuration/service descriptors, not live runtimes, locks or loops.
Use JSON-compatible descriptors for campaign provenance. Tools read it through
Dragon's current-agent context. Do not put credentials in configuration records.

No ToolBridge is constructed in this mode. `bridge_host` need not be reachable
when there are no bridged tools. The registry executes in the agent process;
under Batch its resources can be shared by sessions in that manager process.
Attach resources lazily and use bounded off-loop I/O for blocking queue/store calls.
Do not create a simulation pool per agent. A separate service layer must enforce
any per-node simulation-worker budget and choose node-local queues. AUTONMI's
experimental [native task pools](native-task-pools.md) own that lifecycle through
RHAPSODY; application simulation functions and storage remain separate.

This is not a transparent adapter for Flowgentic's `task_tool` or `mcp_tool`.
The application owns native tool state, simulation submission, admission, task
keys, retries/deduplication, cancellation, telemetry and record collection. Native
calls do not produce population ToolRuntime task records or invoke `on_task`.
Existing `on_done`, row building and application checks still run; they must read
the native adapter's records. An existing MCP-dependent application cannot enable
this flag without providing that adapter. A registry can explicitly call external
MCP services, but those services retain their own startup/capacity costs.

The reference is reported as `native_tools` in remote population stats; a missing
registry or invalid context fails at worker startup/tool execution rather than
falling back to MCP. `tests/dragon_native_tools.py` exercises import, context,
agent identity, store writes and final results through both Dragon backends with
fake inference and real native tool execution; it is not a model performance test.

## Scale

Every population's agent host and tool bridge, and the runner of each agent, run in the campaign's
process, on its event loop, and so does an engine that a factory gives, such as the echo engine. Dragon's
engine runs its agents in Dragon's Batch runtime and their model calls in its vLLM pipelines, in processes
of their own, on one node for now:

- **One node.** Each pipeline is one vLLM backend with one input queue, and its agents' options give
  every host of the Batch runtime that queue (`dict.fromkeys(hosts, ...)`). Every agent of a pipeline,
  on whatever host, would put its model calls on that one queue, and the pipeline's instance on any of
  its nodes may take them (Dragon spreads a pipeline over every node of the runtime by default), so
  model calls would leave their agent's node: remote-side agents run on one node. On several nodes,
  run one campaign per node, each with its own Batch runtime and pipelines
  ([Dragon](../guides/dragon.md)): each runtime has one host, whose agents call the pipelines on their
  own node. One Batch runtime across nodes needs a pipeline per host, each host's
  agents sending their calls to the pipeline on their own node: that is on the roadmap for AUTONMI
  0.3.0, with runtimes over partitions of nodes, chosen per run ([Deployment on Dragon](../design/deployment.md)).
- **`max_live`.** Set the populations' `max_live` at scale. Its default, None, lets every agent of a
  population start at once. Under Dragon, the engine gives each agent's start `start_timeout_s`, 300 s
  by default: an agent that the Batch runtime has not started by then fails. Agents past `max_live`
  wait for a place on their population's agent host.

After each turn that ends DONE,
Flowgentic's runner also puts the agent's state in the store, its whole conversation so far included, so
that it could start the agent again from it; AUTONMI never asks it to (`max_restarts=0`), and the runner
deletes that state when the agent ends.

## Rows, stats and checks

Every remote-side agent's row has AUTONMI's usual fields, with:

- `model_calls`: the engine's model calls, summed over the agent's turns. Under `"dragon-batch"`, whose
  agents report no usage, a turn counts the assistant messages it added, one per model call of a turn
  that ends. Dragon returns no messages for a failed turn (a model error, its timeout,
  its limit of model calls), so its calls count none, and a final answer Dragon asks again for, as it
  was cut short, counts one call of two: under `"dragon-batch"` the count is a lower bound;
- `model_wait_s` and `model_service_s`: None, as the engine reports no times per model call;
- `suspensions`: 0, as no remote-side turn suspends today.

It also has `REMOTE_ROW_FIELDS`, which AUTONMI sets on remote-side rows over what the application's rows
give. The conformance kit runs agents on the local side, so its clause C16 leaves them out: a local-side
application may name a field of its own `turns` or `pipeline`.

| Field | What |
|---|---|
| `turns`, `turns_failed` | the agent's turns that ended DONE, and that failed |
| `prompt_tokens`, `output_tokens`, `cached_prompt_tokens` | the engine's token counts, summed over its turns; 0 for a turn without usage, so 0 under `"dragon-batch"` |
| `usage_partial` | turns the engine ran whose usage it reported as partial, or, on an engine other than `"dragon-batch"`, did not report |
| `session_ended` | whether the agent's session ended with a turn |
| `pipeline` | the agent's pipeline; None if it did not start |

Each population's `population.json` has the runner's counts in `runner` (agents started, refused,
stopped, and not stopped, with why), `fleet_calls` None, and a `remote` section: the engine, the agents
by pipeline (the agents that started), the turns by end, the sends, the sessions that ended, the usage
summed, the turns with partial usage (`usage_partial`) and, under `"dragon-batch"`, without usage (`usage_missing`), the turns
found twice, and the tool bridge's counts in `bridge` (None without tools): its calls
by kind and by end, the requests it refused, and its set-up errors. The run directory's `remote/` holds
the session's files, and `remote/service.json` the engine's agents by state as its stop began, what the
stop raised, and on Dragon's engine the Batch runtime's hosts and the pipelines. In the store, the runner
keeps each live agent's state under `remote/p<index>/`, AUTONMI's prefix (C11), and deletes it when the
agent ends. Flowgentic's runner counts a turn without usage as partial in its own `runner` counts, with no
model calls or tokens. AUTONMI does the same on every engine but `"dragon-batch"` (`USAGE_OPTIONAL_ENGINES`),
whose agents never report usage: there its `remote` counts the turn in `usage_missing`, and its rows count
its calls from its messages.

The campaign adds four checks:

- `remote_agents_stopped`: each population's runner counted its agents' starts and stops, and stopped
  every agent it started, without an error, and none was left running;
- `remote_turns_reported_once`: no turn ended twice, no send was reported twice, and the runner's counts
  of the turns that ended and that failed are those in the rows. A send whose agent was cancelled during
  its turn is not reported, so the runner may count more sends;
- `remote_usage_complete`: every turn the engine ran reported its usage, none of it partial. Under
  `"dragon-batch"` a turn without usage passes, as every turn there does: Dragon's turns report no token
  counts, so the run has none, and counts the model calls from the turns' messages. The check's detail
  gives those turns;
- `remote_tools_served`: each population's tool bridge had no set-up errors, refused no request for
  want of its token, and had no call still in flight once its agents had ended. A tool's own error is
  the model's to read, not a failure. A request without the token fails it, even a port scan's: on a
  network that only the engine's workers reach, none should come, so one is worth a look.

The run compares no fleet's calls with the rows, and no model server's tokens: no fleet makes
remote-side agents' model calls, so it registers neither `fleet_calls_match_the_rows` nor
`tokens_match_the_servers`.

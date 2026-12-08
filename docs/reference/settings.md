# Settings

A campaign's settings are dataclasses, recorded in the run's `campaign.json`. Environment variables
configure the job scripts, the tests and debugging.

## `CampaignConfig`

`autonmi.campaign.CampaignConfig`, the campaign's settings.

| Field | Default | What it sets |
|---|---|---|
| `run_dir` | required | the run directory; it must not hold a run |
| `populations` | 1 | how many populations the agents are split into |
| `population` | `PopulationConfig()` | how each population runs (below) |
| `runtime` | `"local"` | `"local"` or `"dragon"` |
| `mcp_servers` | 4 | the application's MCP servers, passed to `definition.services` |
| `toolservices` | 8 | tool services, at most one per population |
| `mcp_clients`, `mcp_per_client` | 8, 16 | MCP clients per tool service (at least one per server), and calls in flight on each |
| `service_timeout_s` | 120 | how long the tool services may take to start and to stop |
| `telemetry` | `Telemetry()` | Flowgentic's OpenTelemetry export (below); None: none configured |
| `timeout_s` | None | the populations' time, all together; past it they are cancelled and the run fails |
| `cancel_grace_s` | 60 | how long cancelled populations get to end |
| `store_managers`, `store_manager_gib` | 4, 2.0 | under Dragon, RaDEX's managers per node, and each one's memory (at most 2 GiB) |
| `store_timeout_s` | 10 | under Dragon, the store's timeout (Dragon's DDict `timeout`): how long each of a manager's sends and receives may wait, and how long the store's start may take. Below the clients' own 30 s, which it does not change. None: no limit, Dragon's default ([Run under Dragon](../guides/dragon.md#the-stores-timeout)) |
| `simulation_gpus` | None | the simulations' GPUs on each node: None, `"all"`, a list, or a dict per node ([Placement](../concepts/placement.md)) |
| `calls` | None | how the agents call each other (below); None: they do not ([Calls between agents](../concepts/calls.md)) |
| `agents_may_miss` | 0.0 | the share of the agents, from 0 to 1, that a check of the agents one by one may find at fault and still pass ([The run's checks](../concepts/telemetry.md#the-runs-checks)) |

## `PopulationConfig`

`autonmi.population.PopulationConfig`, how each population runs. The campaign sets `share`, `host` and
`gpus` (from `simulation_gpus`) per population, and under Dragon `backend` and `otel`.

| Field | Default | What it sets |
|---|---|---|
| `workers` | 8 | simulation workers: a thread pool locally, the native backend's pool workers under Dragon |
| `executor` | None | locally, `"module:function"` of `workers` that returns the simulations' executor, such as `"autonmi.pools:spawn_pool"`; None: a thread pool |
| `reuse_event_loop` | False | one event loop per worker thread; needs a RHAPSODY whose Concurrent backend takes it, else the population raises `TypeError` |
| `gpus` | None | this population's GPUs; give the campaign's `simulation_gpus` instead |
| `gpu_slots` | 1 | simulations at once on each GPU |
| `max_live` | None | agents live at once, suspended ones included; None: all |
| `conversations` | False | tool-calling agents on the local side: write the conversation of every agent that did not end `done` with its result to `app/conversations-p<index>.jsonl`; not with `remote` |
| `stagger_batch`, `stagger_interval_s` | 100, 0.5 | agents started per batch, and seconds between batches |
| `gc_threshold` | 100,000 | the collector's first threshold |
| `cap_tokens`, `cap_requests` | 235,000, 96 | admission per model replica, across every population; `cap_tokens=0` counts requests only |
| `reply_reserve` | 64 | tokens counted for each reply |
| `stub_replicas` | 1 | replicas of the application's stub |
| `model` | None | the model servers' `autonmi.models.ModelSettings` ([Model servers](../guides/model-servers.md)); None: the stub |
| `retries` | 2 | runs again of a scripted agent's simulation whose worker died; scripted agents only |
| `max_retries` | None | lost simulations the population runs again, at most, over all its agents; past it a lost simulation fails its agent; None: no cap. Scripted agents only: a population of tool-calling agents warns and ignores it |
| `rhapsody_telemetry` | True | RHAPSODY's telemetry, checkpoint and `MiniApp` part for the population's engine |
| `node_samplers` | None | under Dragon, whether that telemetry samples the nodes; None: on one node yes, across nodes no |
| `resource_poll_interval` | 1.0 | seconds between RHAPSODY's samples of resources |
| `remote` | None | experimental: the agents run on the remote side, on an agent backend of RHAPSODY's (below); None: on the local side ([Remote-side agents](../concepts/remote-agents.md)) |

## `Calls`

`autonmi.calls.Calls`, how a campaign's agents call each other. Calls need a2a-hpc, and a definition
with `can_be_called` ([Calls between agents](../concepts/calls.md)).

| Field | Default | What it sets |
|---|---|---|
| `serving` | 64 | called runs live at once in each population, on its serving host |
| `max_waiting` | None | called runs waiting for a slot in each population, past which new calls are refused as busy and sent again until their deadlines; None: `serving` |
| `deadline_s` | 60.0 | a call's deadline, when its tool or action gives none |
| `tls`, `token` | True, True | TLS between the populations, and a token every call carries, both minted for the run |
| `ready_timeout_s` | 300.0 | how long the campaign waits for every population's endpoint; past it the run fails |
| `a2a` | `{}` | a2a-hpc's own settings, by section (`"endpoint"`, `"client"`), for tuning; AUTONMI sets the endpoint's name, address and port, and the client's address |

## `RemoteAgents`

`autonmi.remote.RemoteAgents`, how the populations run their agents on the remote side. Experimental;
it needs RHAPSODY's agent contract and Flowgentic's owner of remote agents and tool bridge, which no
release has yet ([Remote-side agents](../concepts/remote-agents.md)).

| Field | Default | What it sets |
|---|---|---|
| `engine` | required | the agent backend: `"dragon"`, Dragon's agents on RHAPSODY's `DragonAgentBackend`, in a campaign the Dragon launcher runs, on one node; `"dragon-batch"`, the same on RHAPSODY's `DragonBatchAgentBackend`, through Dragon's own agent batch API and model client, whose turns report no token counts; or `"module:factory"` of one of RHAPSODY's `AgentBackend`s, such as `"rhapsody.testing.echo_agent:EchoAgentBackend"` |
| `pipelines` | `()` | the inference pipelines, each an `autonmi.remote.Pipeline`: `name`, and under Dragon the `model` and `hardware` fields of Dragon's `ModelConfig` and `HardwareConfig`. `model` needs `model_name`; `use_async_streaming` is True and `tp_size` 1 unless it says otherwise; the Hugging Face token comes from `HF_TOKEN`, never from `model`. A pipeline's `chat_template_kwargs`, under Dragon, go to the model's chat template on every model call of its agents, such as `{"enable_thinking": False}`; empty, a model whose template thinks by default, as Qwen3's does, thinks. They need RHAPSODY's `DragonAgentOptions.chat_template_kwargs`, which `requirements-remote.txt`'s commit has, and a Dragon whose agents take them; without either, the campaign refuses a pipeline that sets them. Dragon's engine needs at least one pipeline; with another engine, leave `model`, `hardware` and `chat_template_kwargs` empty |
| `pipeline` | `"default"` | the pipeline of every population's agents, or a tuple of one per population; not used with `assign` |
| `assign` | None | `"module:function"` of an agent's id that returns its pipeline's name, in place of `pipeline` |
| `turn_timeout_s` | 600.0 | how long one turn may take in the engine; None: no limit |
| `max_history_messages` | None | under Dragon, the messages an agent keeps in its context, at least 1; None: all. With another engine, the campaign refuses any other value |
| `start_timeout_s` | 300.0 | under `"dragon"`, seconds an agent's start may take; `"dragon-batch"` does not use it: its agents start through Dragon's `start_agents`, which does not wait for a start, and a session that cannot start fails its agent's first turn. Set the populations' `max_live` at scale, as by default every agent starts at once ([Scale](../concepts/remote-agents.md#scale)). With another engine, the campaign refuses any other value |
| `stop_timeout_s` | 30.0 | how long each agent's stop may take, and how long a population waits, once its agents have ended, for the stops of those that were cancelled; under Dragon more than zero |
| `bridge_host` | `"127.0.0.1"` | the address each population's tool bridge listens on, which the engine's workers must reach; the bridge serves plain HTTP with a bearer token, so an address on a network only they reach, never one for every interface (`0.0.0.0`, `::`) |
| `batch` | `{}` | under Dragon, the arguments of the Batch runtime that runs the agents (RHAPSODY's `DragonExecutionBackend(batch_kwargs=...)`), such as `{"num_nodes": 1, "workers_per_node": 8}`; empty: Dragon's defaults. With another engine, the campaign refuses any other value |

## `Telemetry`

`autonmi.telemetry.Telemetry`, Flowgentic's OpenTelemetry export.

| Field | Default | What it sets |
|---|---|---|
| `span_ratio` | 0.1 | the share of agents whose spans are kept: 1.0 every span, 0 none |
| `interval_s` | 10.0 | seconds between metric exports |
| `span_queue` | 65,536 | the span processor's queue |
| `exemplars` | False | whether metrics keep exemplars |

`Telemetry.every_span()` keeps every span, with metrics every second, for runs that compare spans with
calls.

## Environment variables

| Variable | Read by | What it sets |
|---|---|---|
| `AUTONMI_STACKS` | the example mini-app, populations under Dragon | write every thread's stack every so many seconds ([Run under Dragon](../guides/dragon.md)) |
| `AUTONMI_DRAGON_TEST`, `AUTONMI_DRAGON_GPU`, `AUTONMI_DRAGON_GPUS`, `AUTONMI_DRAGON_LAUNCH`, `AUTONMI_DRAGON_POPULATIONS`, `AUTONMI_DRAGON_NODE_GPUS`, `AUTONMI_DRAGON_AGENTS`, `AUTONMI_DRAGON_CUDA`, `AUTONMI_KILL_GRACE`, `AUTONMI_RHAPSODY_FAKES` | the Dragon tests; the conformance kit reads `AUTONMI_DRAGON_TEST` | which Dragon tests run, and how ([Run under Dragon](../guides/dragon.md)) |
| `AUTONMI_VENV`, `AUTONMI_OVERLAY`, `AUTONMI_RUNS`, `AUTONMI_MODEL`, `AUTONMI_CUDART` | the job scripts, from `jobs/local.env` | the environment, more paths on `PYTHONPATH`, the run directories, the model's weights, the CUDA runtime for Dragon |
| `AUTONMI_MODEL_NAME`, `AUTONMI_TOOL_PARSER`, `AUTONMI_REASONING`, `AUTONMI_REASONING_START`, `AUTONMI_REASONING_END`, `AUTONMI_TP`, `AUTONMI_VLLM_ARGS`, `AUTONMI_VLLM_ENV`, `AUTONMI_VLLM_RESTARTS` | the model jobs | the model servers ([Model servers](../guides/model-servers.md)) |
| `AUTONMI_SIF`, `AUTONMI_BIND`, `AUTONMI_SERVERS`, `AUTONMI_ATTENTION`, `AUTONMI_AITER_DIR` | the model job for AMD GPUs | the image with vLLM, what is bound into it, the number of servers, the attention backend, where AITER builds its kernels ([Model servers](../guides/model-servers.md#amd-gpus)) |
| `HF_TOKEN` | remote-side agents on Dragon's engine | the Hugging Face token of every pipeline's model |
| `AUTONMI_LIVE_STATE` | `live/stack.sh` | the live dashboard's state directory |
| `AUTONMI_REPO`, `AUTONMI_COMMIT` | the job scripts | set by `jobs/submit` and `jobs/env.sh`: the checkout the jobs run from, and its commit, which each job prints |

`jobs/local.env` holds the cluster's settings: copy `jobs/local.env.example`, which lists them (see
[Run under Dragon](../guides/dragon.md#on-slurm)).

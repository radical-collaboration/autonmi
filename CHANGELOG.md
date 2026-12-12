# Changelog

AUTONMI's notable changes, newest first, in the format of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

## 0.2.0 - 2026-12-12

Two experimental features: calls between a campaign's agents, over a2a-hpc, and remote-side agents, which run on an agent backend of RHAPSODY's: Dragon's agents, through RHAPSODY's `DragonAgentBackend` (`engine="dragon"`) or its `DragonBatchAgentBackend`, on Dragon's own agent batch API (`engine="dragon-batch"`). Both are opt-in and outside the stability promise, and both need pieces that are not on PyPI, which install from git (`requirements-calls.txt`, `requirements-remote.txt`): the documentation's Getting started page says how. Remote-side agents run at scale with one Dragon runtime, and one campaign, per node; one runtime over several nodes runs with settings only, with the limits given below. Also a model job for AMD Instinct GPUs, which can serve the model on a campaign's own nodes, a Design section in the documentation, Flowgentic 0.7.2, and a fix: `AUTONMI_STACKS` no longer ends the process it watches. `requirements.txt` pins the versions AUTONMI is tested with, all from PyPI: Flowgentic 0.7.2, AsyncFlow 0.8.0, RHAPSODY 0.8.0 and wfMiniAPI 0.3.0. Runs under Dragon also need Dragon 0.15, from PyPI or a site's own build, and RaDEX, from its source.

### Added

- A campaign's agents can call each other (`autonmi.calls`, `CampaignConfig.calls`), over a2a-hpc, an A2A
  transport for HPC that is not on PyPI: install it from its repository where calls are on
  (`requirements-calls.txt`). Each population answers calls through an a2a-hpc endpoint, on an agent host of
  their own beside its agents' host, so that a called run never waits behind the population's agents, and
  makes its agents' calls through one a2a-hpc client. The campaign publishes the endpoints' table through the
  store, and every population answers calls until every population's agents have ended. A call is a fresh run
  of the called agent, which a2a-hpc's hash places; calls go one level deep. A tool-calling agent calls with
  `PopulationContext.call_tool()`, a scripted agent with the action `Call`; the caller waits in place for the
  reply. The definition says which ids can be called with `can_be_called(agent_id)`, and may shape a called
  run's input with `called_input(agent_id, message)`. Called runs get rows in `app/calls-p<index>.jsonl`, the
  calls each population's agents made get records in `populations/p<index>/calls-made.jsonl`, the agents'
  rows get `calls_answered`, `calls_failed` and `calls_refused`, and `population.json` gets a `calls` section.
  The conformance kit's toys gain two that call each other.
- Checks and contract clauses for calls. With calls on, a campaign checks its calls (`every_call_ended`,
  `calls_made_match_calls_served`, `every_called_run_has_a_row`, `autonmi.calls.checks`) and records its
  coordinator in `app/calls.json`; each call's record names the population it was sent to; the run's checks of
  model calls and tasks count the called runs' rows. The agent contract gains C28 to C34; C11 adds the
  store's `calls/` keys, and C16 the call counts. The conformance kit runs a definition with `can_be_called`
  with calls on, checks C28 before it runs and C29 to C33 in each run, and adds a run, `calls`, with few slots
  to answer calls.
- Calls under Dragon: `tests/dragon_calls.py` runs a campaign whose agents call each other, each population a
  Dragon process with its own endpoint and client, on one node or several, and the Dragon job runs the
  conformance kit on the two calling toys. Each population's stats give its process's CPU time (`cpu_s`). The
  documentation gains a page, Calls between agents, and calls in the guide, the settings, the run directory
  and the install.
- Remote-side agents, experimental (`autonmi.remote`, `PopulationConfig.remote`): a campaign's populations can
  run their agents on an agent backend of RHAPSODY's, the engine, which holds each agent's conversation and
  makes its model calls. The campaign starts one engine, from a `"module:factory"`, in a RHAPSODY `Session` in
  its process; each population runs its agents on Flowgentic's agent host with Flowgentic's runner for remote
  agents as their runner, which starts each agent from the spec AUTONMI builds out of the application's
  `ToolAgent`, sends its input as one turn and its nudge as a second, and stops it however it ends. The engine
  bounds the model calls per turn, so a nudged agent may make up to twice its `max_model_calls`. An agent's
  tools are served to the engine over MCP by Flowgentic's tool bridge, one URL per agent, on `bridge_host`:
  task tools run as tasks of the population's engine, MCP tools through the tool services, inline tools in
  the population. Each population, or each agent (`assign`), gets an inference pipeline by name. Rows gain
  `REMOTE_ROW_FIELDS` (turns, token counts, partial usage, an ended session, the pipeline), `population.json`
  a `remote` section (with the turns without usage under `"dragon-batch"`, `usage_missing`), and the run four checks
  (`remote_agents_stopped`, `remote_turns_reported_once`,
  `remote_usage_complete`, `remote_tools_served`). It needs RHAPSODY's agent contract and Flowgentic's runner
  for remote agents and tool bridge, which no release has yet (`requirements-remote.txt` pins both commits;
  without them, the tests of remote-side agents skip).
  On Dragon's engine (`engine="dragon"`) the campaign starts a Dragon Batch runtime (`batch`), a vLLM
  inference pipeline per `Pipeline` (RHAPSODY's `DragonVllmInferenceBackend`, in async streaming by default),
  and Dragon's agents (`dragon.ai.agent.batch`, through RHAPSODY's `DragonAgentBackend`), in a campaign that
  the Dragon launcher runs, and stops the agents first and the Batch runtime last. Each agent's
  spec maps every host to its pipeline's input queue, and its MCP server waits `turn_timeout_s` for a tool
  call (a shorter timeout would end a longer one). The Hugging Face token comes from `HF_TOKEN`.
  A pipeline's `chat_template_kwargs`, such as `{"enable_thinking": False}`, go to the model's chat
  template on every model call of its agents. They need a Dragon whose agents take them and RHAPSODY's
  `DragonAgentOptions.chat_template_kwargs`, which the pinned commit has; the campaign refuses them before
  it starts when either is missing.
  `engine="dragon-batch"` runs the same pieces with RHAPSODY's `DragonBatchAgentBackend` for the agents: it
  starts them as Dragon's `start_agents` does, sends their turns through Dragon's sessions, and stops them
  with Dragon's `stop_agents`, and they call the model with Dragon's own client. Its turns report no token
  counts. Under it, a turn without usage counts its model calls from the assistant messages it added (a
  lower bound: a failed Dragon turn returns none), its tokens as 0, and passes `remote_usage_complete`;
  the run's `model_calls` and `model_calls_per_s` are then lower bounds too. On every other engine, which
  reports usage, such a turn counts as partial and fails the check (`remote.USAGE_OPTIONAL_ENGINES`).
  `RemoteAgents.engine` is required; Dragon's engine needs `pipelines`. With another engine, the campaign
  refuses Dragon's settings (`max_history_messages`, `start_timeout_s`, `batch`, a pipeline's `model`,
  `hardware` and `chat_template_kwargs`), and it warns for the fleet's settings on every engine. Pipelines
  on one node share its first GPUs. Not yet: the runtime `"dragon"` for remote-side
  populations, calls between agents, GPUs for simulations. Clause C11 reserves the store's `remote/` keys; C16 leaves
  `REMOTE_ROW_FIELDS` out, as the conformance kit runs the local side.
- Remote-side agents over several nodes, in one Dragon runtime, run with settings only, and with limits.
  `batch` with `num_nodes` spreads the Batch runtime, and so the agents, over the nodes; a pipeline's
  `hardware` with `num_nodes` gives one pipeline over the nodes' GPUs, and one pipeline per node takes
  `num_nodes` 1 and a `node_offset` each, with each population naming one of them. With tools, `bridge_host`
  must be the campaign's node's address on a network the other nodes reach. Tested with `engine="dragon-batch"`.
  With one pipeline, every agent's model calls go to its one input queue, and the campaign's node serves most
  of them, so the rate of model calls per node falls as nodes are added. One pipeline per node spreads the
  calls evenly on 4 nodes; on 8 it stalled in Dragon's TCP transport on the campaign's node, which is under
  study with the Dragon team. After runs with one pipeline on several nodes, Dragon's runtime can hang as it
  shuts down: give the job a time limit. Every agent's tool calls go through the tool bridges in the
  campaign's one process, which becomes a point of contention once model calls stay on their node. The
  tested way to run remote-side agents at scale is one Dragon runtime, and one campaign, per node. The
  documentation's Remote-side agents page ("Scale") and Status and roadmap give the details.
- `jobs/model-rocm.sh` and `jobs/submit model-rocm`: the model job for AMD Instinct GPUs, with a ROCm build of vLLM
  run from an apptainer image, one server per GPU of the job, each on one entry of Slurm's `ROCR_VISIBLE_DEVICES`. It
  serves with `VLLM_ROCM_USE_AITER=1` and `--attention-backend ROCM_AITER_UNIFIED_ATTN` by default: with vLLM's own
  choice of backend, one MI355X took 59 s for a 100,000-token prompt that this backend answers in 6 s (the
  documentation's Model servers page, "AMD GPUs"). With `AUTONMI_AITER_DIR`, AITER builds its kernels in a shared
  directory per image. The job's servers share one compile cache, which the first fills before the others start
  together, each on ports below the range the kernel gives out; each runs in a process group of its own, which the job
  ends before it restarts a dead server; and the job cleans up when Slurm ends it.
- `jobs/with-models.sh FLEET COMMAND...`: in a job's batch script, runs `COMMAND` with the AMD model job's servers on
  every node of the job, so that the job's own GPUs serve the campaign's model (the documentation's Model servers
  page, "On the campaign's own nodes"). A node whose servers give up ends alone: the other nodes' servers keep
  serving, and `COMMAND` carries on.
- `AUTONMI_VLLM_ENV`: `NAME=VALUE` pairs put in every vLLM server's environment. They cannot change the AMD model
  job's own settings for each server, such as its GPU and ports. The model jobs print the attention backend each
  server chose, or that its log named none, and stop on a word that is not `NAME=VALUE`.
- `PopulationConfig.conversations` (the mini-app's `--conversations`): a population of tool-calling agents
  writes the conversation of every agent that did not end `done` with its result (it failed, as at its limit
  of model calls, or ended without delivering it) to `app/conversations-p<index>.jsonl`: its id, status,
  error and messages. An agent that ended `done` gives all its messages. One that failed gives those of its
  last model call and what the runner added to them since; the results of tools it suspended on are not
  among them. Off by default: the population keeps every agent's messages until its agents have ended. Runs
  served for calls keep none. A remote-side population refuses it (`ValueError`): the engine holds its agents'
  conversations, and no runner of the population records them.
- The documentation site, https://radical-collaboration.github.io/autonmi/, for the latest release. The release
  workflow deploys it from the tag (`.github/workflows/pages.yml`), and `pages` can be run by hand for a
  release tag. `pyproject.toml` gives it as the project's documentation.
- `CampaignConfig.agents_may_miss` and `examples/miniapp.py --agents-may-miss SHARE`: the share of the agents
  that a check of the agents one by one may find at fault and still pass. `Check` gains `missed`, the count
  such a check gives; `every_done_agent_has_its_result` and the toys' checks give it, and `app/checks.json`
  records it with the allowance (`missed`, `allowed`). The default, 0, is the behaviour before. With a model
  server, about one agent in a thousand of the tool-calling toy's ends without its result or with a wrong
  sum, and failed every run.
- `examples/miniapp.py --chat-template-args JSON`: the chat-template arguments sent with every model call
  (`ModelSettings.thinking_off`), for a model whose template takes other arguments than Qwen3's. The parser
  takes only a JSON object and refuses any other value.
- The documentation gains a Design section (`docs/design/`), between Getting started and Concepts, with three new
  diagrams. Principles: building blocks, control of an agent's loop and ownership of its host, the continuum of
  agents, and coupling. Deployment on Dragon: 1 to N Dragon runtimes, each over a partition
  of nodes, sized by coupling, with partitions the default at scale; an illustrative example; choosing N; and how a
  runtime over several nodes works. Building blocks: AsyncFlow, Flowgentic, RHAPSODY, Dragon, RaDEX, vLLM, Workflow
  Mini-Apps and a2a-hpc, each with the interface AUTONMI uses and a link to its documentation; the stack diagram,
  which moves here from the home page, now tags each layer with control or ownership. Status and roadmap: what runs
  today, the 0.3.0 steps, and the measurements to make. Docs, docstrings and comments now call `flowgentic.remote`
  Flowgentic's runner for remote agents, not its owner.

### Changed

- Flowgentic 0.7.2 or later (`flowgentic[mcp]>=0.7.2,<0.8`), pinned in `requirements.txt`. Flowgentic 0.7.1
  fails to import with `opentelemetry-api` 1.46.0, which takes `get_logger`'s version by keyword only, and warns
  with 1.46.1, which deprecates `opentelemetry._logs`; 0.7.2 imports with both and does not warn.
  `pip install autonmi-py==0.1.1` already picks up Flowgentic 0.7.2, but 0.1.1's `requirements.txt` pins 0.7.1.
- The guide to Dragon has a section on a single-node runtime on each node of a job, with measurements of
  it beside one runtime across nodes (`docs/guides/dragon.md`).
- The tool-calling toy's agents are told their numbers: `lookup` returns them all, and without lookups the
  agent's input lists them. Before, only the stub knew how many, so a model server could not report the sum
  the checks expect. The system prompt asks for the `double` calls in one reply, and an agent that ends
  without reporting is nudged once.
- `examples/miniapp.py --max-tokens` defaults to 4096, from 512, which a model that reasons before it
  answers can spend on reasoning alone.

### Fixed

- `AUTONMI_STACKS` no longer ends the process it watches. The stacks were written by
  `faulthandler.dump_traceback_later`, whose thread reads the frames of running threads without the
  interpreter lock: at 300 s it ended 7 of 1,063 one-hour runs of the example mini-app with a segmentation
  fault, each a few seconds after a multiple of 300 s, the stack file cut off inside a frame. A thread of
  Python's now writes them, under the lock. A process that never releases the lock writes none.

## 0.1.1 - 2026-11-30

AUTONMI's first release on PyPI: `pip install autonmi-py`, then `import autonmi`. PyPI refuses the name `autonmi` as too close to an existing project's, so the distribution is `autonmi-py`, as RHAPSODY's is `rhapsody-py`. Every dependency installs from PyPI, and `requirements.txt` pins the versions it is tested with: Flowgentic 0.7.1, AsyncFlow 0.8.0, RHAPSODY 0.8.0 and wfMiniAPI 0.3.0. Runs under Dragon also need Dragon, from PyPI, and RaDEX, which still installs from its source.

### Added

- Releases go to PyPI. A `v*` tag uploads the wheel and the sdist to TestPyPI, installs the wheel from there in a fresh environment, then uploads the same files to PyPI, by Trusted Publishing with attestations, before it makes the GitHub release. CONTRIBUTING.md has the steps, and what a maintainer sets up once on PyPI, TestPyPI and GitHub.
- The release rehearsal checks the wheel and the sdist with `twine check --strict`, and installs the wheel in a fresh environment with its dependencies from PyPI.
- `py.typed`: type checkers read `autonmi`'s annotations (PEP 561).
- PyPI's metadata: the license as an SPDX expression with its file (PEP 639), the authors, classifiers, keywords and the project's URLs.
- Python 3.13: CI runs the tests on 3.12 and 3.13.
- The workflows' actions are pinned to commits, and Dependabot proposes their new versions.
- `autonmi.store.awaited(store, name, *args)`: a store's call, awaited off the event loop: the store's own async call when it has one (Flowgentic's `RadexStore` after 0.7.0), else on one of four threads of the process's own, not the loop's default executor, which RHAPSODY and the model recovery use too. Async code on a population's event loop calls the store through it (the documentation's Services page, "The store"). The nudge of an agent that ended without its result, scripted agents' suspensions, and the conformance kit's tool-calling toy's `report` tool now await the store: a call made on the loop that waited for a slow node's manager held every agent of the population. On Flowgentic 0.7.0 this holds fully for scripted agents only: its `LoopRunner` still calls the store on the loop when a tool-calling agent suspends, resumes or ends, and so does a nudged agent's resume. Flowgentic 0.7.1 moves those calls off the loop.

### Changed

- Flowgentic 0.7.1 or later (`flowgentic[mcp]>=0.7.1,<0.8`): its `LoopRunner` calls the store off the event loop when a tool-calling agent suspends, resumes or ends, so a slow store holds no other agent of the population then either.
- `requirements.txt` installs every dependency from PyPI: Flowgentic 0.7.1, which was its release's wheel, and AsyncFlow 0.8.0 and wfMiniAPI 0.3.0, which were commits that declared those versions. CI clones workflow-mini-apps at its tag `v0.3.0`.
- The install is `pip install autonmi`; a clone with `requirements.txt` runs the examples and the tests. Runs under Dragon need Dragon (`pip install dragonhpc`) and RaDEX, which installs from its source: RaDEX is not on PyPI.
- Remote-side agents (`dragon.ai.agent.batch`) are experimental and in no release: they rely on an experimental version of RHAPSODY backed by a custom Dragon wheel.
- The README's links and images are absolute, so that they work on PyPI's page.
- A release's notes install from PyPI.
- Building AUTONMI needs setuptools 77 or later.
- The sdist leaves out the tests, which need the rest of the repository: run them from a clone.
- Under Dragon the store has a timeout, `CampaignConfig.store_timeout_s` (10 s), Dragon's DDict `timeout`: each of a manager's sends and receives waits at most that long, so a manager whose reply waits on a client that stopped reading, as on a slow node, gives up on it and answers its other clients. Before, the managers waited forever (Dragon's default, still `store_timeout_s=None`). The clients' own timeout stays 30 s. Dragon bounds the store's start with the same timeout: a start that takes longer fails, `Campaign.start_services` raises `TimeoutError`, and what the start had started of the store runs until the Dragon runtime ends; a start that takes more than half of it is logged as a warning (the guide "Run under Dragon", "The store's timeout").

## 0.1.0 - 2026-11-30

AsyncFlow 0.8.0 and wfMiniAPI 0.3.0 are not released yet, so `requirements.txt` installs commits that declare those versions: AsyncFlow `dc72a8b`, the head of its `release/v0.8.0` branch, and workflow-mini-apps `e7ab056`, the head of its `release/v0.3.0`. RHAPSODY 0.8.0 installs from PyPI, and Flowgentic 0.7.0 from its release's wheel.

### Added

- Releases: a `v*` tag builds the wheel, the sdist and the documentation (zipped, to open without a server) and attaches them, with `requirements.txt`, to the tag's GitHub release. CONTRIBUTING.md has the checklist.
- Lint rules for ruff, with a ratchet for the files written before them, and a blocking `lint` job in CI.
- pre-commit hooks: ruff, ruff-format, and checks for private keys, large files, trailing whitespace and final newlines.
- A `pyright` job in CI, in basic mode, that fails when its error count rises above 53.
- Line coverage in the test jobs' output, reported only.
- AGENTS.md, CONTRIBUTING.md and this changelog.
- A tool-calling toy beside the scripted one in `autonmi.conformance.toy` (`ToolToy`, factories `tool_definition` and `tool_definition_without_lookups`): an MCP lookup on servers it starts, a task that suspends and writes to the store, and a stub that answers from the messages alone.
- `examples/miniapp.py`, a mini-app that runs any application by its factory (`--definition module:function`), with the runtime, model-server and telemetry options the screening mini-app had.
- A `gpu` test marker, unknown markers refused (`--strict-markers`), and a time limit per test (`pytest-timeout`, in the `test` extra).
- `jobs/submit framework-dragon` (`jobs/framework-dragon.sh`): the tests with Dragon, then the conformance kit's Dragon run on the toys, as a Slurm job.
- `autonmi` exports what a mini-app script and an application need: `Campaign`, `CampaignConfig`, `PopulationConfig`, `PopulationResult`, `Telemetry`, `AgentDefinition`, `AgentSpec`, `PopulationContext`, `ToolAgent`, `Check`, `ScriptedAgent`, and `__version__`. Every module declares its public names in `__all__`.
- `autonmi.models.ModelSettings`, a frozen dataclass of the model servers' settings, each default held once.
- `autonmi.agent.TASK_COUNTS` and `ROW_FIELDS`: the fields AUTONMI adds to every row, defined once.
- Google-style docstrings for `autonmi.models`, `autonmi.telemetry`, `autonmi.vllm`, `autonmi.store` and `autonmi.mcp`, in the API reference: the model settings' fields, the units and shape of the servers' counters, and that `autonmi.telemetry.configure` sets the process's OpenTelemetry providers once per process.
- `autonmi.pools`' API reference says what a dead worker costs under each executor, how GPUs are numbered and pinned, and why a script on spawned pools needs the `if __name__ == "__main__":` guard. The placement page lists what each GPU variable holds in a local worker.
- `AgentDefinition`'s methods state their contract in the API reference: when and in which process AUTONMI calls each, and what `services` must return. Ruff's docstring rules hold in every module of `autonmi`.
- Three diagrams, in the README and the documentation: where AUTONMI sits among the systems it runs on, with the seams where another tool fits (model servers, MCP servers, the store, the execution backend, the runtime); AUTONMI's architecture, its components by module and the interfaces at its edge; and how a campaign runs across nodes. The README's opening says what 0.1.0 runs; agents that talk to each other over A2A, and agents in other frameworks, are planned.

### Changed

- The dependencies are ranges within the minor versions AUTONMI is tested with: RHAPSODY 0.8, AsyncFlow 0.8, Flowgentic 0.7 and wfMiniAPI 0.3. Flowgentic 0.7.0 installs from its release's wheel, without its `rhapsody` extra, which caps RHAPSODY below 0.8.
- Populations with CPU workers run on several nodes: RHAPSODY 0.8.0's native backend has `hosts=` (rhapsody#169), which keeps each population's workers on its node. With an older RHAPSODY the campaign refuses to start them.
- Flowgentic 0.7 replaces 0.6 (`flowgentic[mcp]>=0.7,<0.8`), so a2a-hpc installs in AUTONMI's environment. AUTONMI uses none of what 0.7.0 adds yet.
- One environment. The framework's dependencies are the base ones; `requirements.txt` replaces `requirements-ci.txt`, `requirements-framework.txt` and `requirements-live.txt`, and installs wfMiniAPI from its commit, without a clone. The `framework` and `demo` extras are gone; `pytest-cov` is in the `test` extra.
- `import autonmi` imports the names it exports at once.
- CI: one `tests` job replaces `unit`, `framework` and `live`.
- **Breaking:** `autonmi.models.wait_for_servers` returns a `ModelSettings`, not a dict, and takes its fields after the two files as keywords; `PopulationConfig.model` and `api_key` take one. Read `model.endpoints`, a tuple, not `model["endpoints"]`. `poll_s` is a field: the interval while waiting for the servers and during an outage. `thinking_off=None` no longer means Qwen3's switch: leave it out for the switch, or pass `{}` to send no chat-template arguments.
- **Breaking:** `autonmi.store.open_store` returns Flowgentic's stores (`flowgentic.store.MemoryStore`, `RadexStore`). AUTONMI's `Store`, `MemoryStore`, `RadexStore` and `LogHistogram` are gone, with the stores' timing (`metrics()`) and `delete_if_present`: import `MemoryStore` from `flowgentic.store`.
- **Breaking:** the MCP server helpers `free_ports`, `wait_port` and `stop_servers` move from `autonmi.toolservice` to `autonmi.mcp`. The tool service itself is internal (`autonmi._toolservice`), as are the runtimes (`autonmi.runtime` becomes `autonmi._runtime`) and placement (`autonmi._placement`: `assign_hosts`, `on_node`, `native_backend_kwargs`, `node_samplers`, and the Dragon functions of `autonmi.pools`).
- **Breaking:** internal names have a leading underscore or left their module's public names: `autonmi.scripted.ScriptRunner`, `TASK_ERRORS`; `autonmi.models.transport`, `endpoints_of`, `model_transports`, `ServerRecovery`, `model_recovery`, `healthy`, `THINKING_OFF`; `autonmi.telemetry.read`; `autonmi.assemble.tasks_of`, `CATEGORY`, `VLLM_COUNTERS`, `TASK_FIELDS`; `autonmi.vllm.GAUGES`, `COUNTERS`; `autonmi.pools.gpu_env`, `local_gpus`, `split_gpus`, `without_gpus`, `is_task_tool`, `GPU_VARIABLES`; `autonmi.population.TASK_OUTCOMES` (now `autonmi.agent.TASK_COUNTS`); `autonmi.conformance.CLAUSES`, `dragon_available`. The names that run reports and configurations hold stay: `autonmi.assemble:verify_rows`, `simulations_match`, `fleet_calls_match`, `verify_vllm`, `tokens_match_the_servers`, `autonmi.telemetry:verify_export`, `verify_sampled_export`, and `autonmi.pools:spawn_pool`.

### Removed

- The screening application (`autonmi.apps.screening`), its mini-app (`examples/screening/miniapp.py`) and `scripts/parity_screening.py`. The agentic screening mini-app lives in workflow-mini-apps; run your own application with `examples/miniapp.py --definition`.
- The demo (`autonmi.demo`, `autonmi-launch`), its job scripts, tests and pages, `scripts/compare_e2e.py`, and the old names (the `rascal` package, `rascal-launch`, the `RASCAL_*` settings). The demo lives in the `autonmi-demo` repository.
- What only the demo used: the runtimes' `compute`, `describe()` and `DragonRuntime.dictionary_stats()`, `autonmi.vllm.kv_capacity`, and `autonmi.toolservice.cpu_s`.

### Fixed

- The tests no longer leave `rhapsody.session.*` and `asyncflow.session.*` directories in the checkout: they run in a temporary directory.
- The example mini-app and the docs' examples give AsyncFlow a work directory inside the run, so a run leaves no `asyncflow.session.*` directory in the working directory.
- The Dragon GPU tests pass on AMD GPUs: when `CUDA_VISIBLE_DEVICES` names no GPU, the toy simulation reports `ROCR_VISIBLE_DEVICES`, with which Dragon pins AMD GPUs; and `tests/dragon_nodes.py gpu` uses PyTorch only when it is installed.
- Local GPU pools pin their workers with `CUDA_VISIBLE_DEVICES` when the job sets both it and `ROCR_VISIBLE_DEVICES`, as Slurm can on NVIDIA nodes. Before, they set only `ROCR_VISIBLE_DEVICES` there, which CUDA ignores, so each worker saw every GPU of the job. `simulation_gpus="all"` without Dragon also counts `CUDA_VISIBLE_DEVICES` first. With `ROCR_VISIBLE_DEVICES` empty and `CUDA_VISIBLE_DEVICES` unset, a pool now finds no GPU instead of pinning `CUDA_VISIBLE_DEVICES`.
- A local GPU worker gets `HIP_VISIBLE_DEVICES` set to its GPU's position among those `ROCR_VISIBLE_DEVICES` leaves visible, whether or not the job set it. On AMD GPUs HIP reads it before `CUDA_VISIBLE_DEVICES`, as a position in ROCr's list, and PyTorch's device count can ignore `CUDA_VISIBLE_DEVICES` when `ROCR_VISIBLE_DEVICES` is set. Before, with both set to a list such as `4,6` (Slurm can set both), GPU 1's worker saw no GPU, and with `0,1` its PyTorch counted every GPU of the job; pinned through `ROCR_VISIBLE_DEVICES`, a `HIP_VISIBLE_DEVICES` that the job set could leave it no GPU, or make PyTorch raise.
- The Dragon GPU tests check what CUDA sees only when PyTorch sees a GPU. With a CPU-only PyTorch they failed, though the placement was right.

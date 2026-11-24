# Knobs

The workflow is one setting of the benchmark's parameters, `autonmi.demo.config.Benchmark`. Every run
records the parameters it used. `autonmi-launch` takes each as an option, except the physics'
constants (`start_offset`, `contraction`, `converge_tol`, `verify_tol`). The screening mini-app takes
`--seed`, `--lookup-calls`, `--sims-per-agent`, `--sim-median`, `--suspend-fraction` and `--no-burn`
(see [the command line](../reference/cli.md)).

| Parameter | Option | Default |
|---|---|---|
| Simulations per agent | `--sims-per-agent` | 0: the scoring function decides, 2 or 3; k gives every agent exactly k, at most `--max-sims` (4) |
| MCP calls per agent | `--lookup-calls` | 1; 0 puts the starting parameters in the task |
| Model calls per agent | follows from the tool calls | `lookup_calls + 2 × simulations + 2`, plus `N × (simulations + 1)` with notes |
| Notes per decision point | `--plan-calls` | 0; N: calls to an in-process `note` tool before each decision |
| Padding of tool results | `--tool-result-tokens` | 0; K: about K tokens of a reference document in each lookup, of the spectrum in each analysis |
| Simulation durations | `--sim-distribution`, `--sim-median`, `--sim-sigma`, `--sim-range` | lognormal, median 10 s, σ 0.5; or `fixed`; or `uniform` over a range such as `--sim-range 30 300` |
| Simulation output | `--sim-out-elems` | 1,024 float64 values to the store |
| CPU use of a simulation | `--no-burn` | spins a CPU for its duration; with `--no-burn` it sleeps |
| MCP latency | `--mcp-latency-ms` | 5 to 50 ms |
| How often agents suspend | `--suspend-fraction`, `--no-suspend` | 1: before every simulation; a seeded draw per simulation otherwise |
| Agents per process | `--agents-per-process`, `--processes` | at most 5,000; 2 processes |
| Simulation cost per candidate | `--sim-cost-sigma` | 0: the same for all; σ gives each candidate a seeded lognormal cost scale (median 1) that multiplies its simulations |
| The reasoning knob | `--think-budget`, `--think-policy`, `--think-budget-max`, `--think-gain`, `--think-gain-on` | budget 0: thinking off; gain 0: no gain, the cost only |

## The reasoning knob

The knob tunes each agent's reasoning to the simulation it uses. Reasoning has a real cost and a
modeled gain.

- **The cost:** thinking tokens on the GPUs. An agent's *decision calls* (the model calls after a
  reference lookup or an analysis, or with `--lookup-calls 0` the first call, which choose the next
  simulation or stop) get a thinking budget; its
  other calls keep thinking off. The fleet sends vLLM `thinking_token_budget` with thinking on, and
  raises `max_tokens` by the budget.
- **The gain:** better proposals, so fewer simulations to converge. The analysis of a simulation whose
  conditions a decision call chose points at next conditions `contraction / (1 + gain × log2(1 + b /
  256))` times as far from the optimum. With `--think-gain-on used` (the default), b is min(budget,
  thinking tokens the call used): a model that thinks less than its budget gains less. With `asked`,
  b is the budget. With `--think-gain 0`, the default, the knob shows cost only: give a gain to model
one.
- **Per agent:** `--think-policy fixed` gives every agent the budget B; `proportional` gives agent i
  B × s_i, its candidate's cost scale (`--sim-cost-sigma`), clipped to `--think-budget-max` (8,192).

With the gain on the tokens used, each agent's simulations depend on how much the model thought, so
they are not known in advance: the run verifies each agent's report, and the summary says so
(`verification.simulations_known_in_advance`). With the gain on the budget asked for, the scoring
function knows each agent's simulations in advance.

The model servers need a reasoning parser: set `AUTONMI_REASONING=qwen3` when submitting the model job
(see [Model servers](../guides/model-servers.md)). The model's settings are configuration, Qwen3-8B's by
default: `autonmi-launch` takes the thinking switch (`--thinking-off`, `--thinking-on`, chat-template
arguments as JSON) and `--model-name`. A budget of 0 with thinking on does not stop the thinking in
vLLM 0.19.1, so calls without a budget keep thinking off.

vLLM 0.19's chat API does not split thinking tokens out of its usage, so the fleet counts them from the
reasoning text: exactly with `--tokenizer <model directory>`, otherwise by the reasoning's share of the
reply's characters. The text itself is dropped, so it stays out of the conversation. The stub thinks
min(budget, a natural length), a seeded lognormal like Qwen3-8B's on this workflow (median
`--stub-think-median`, 320 tokens; `--stub-think-sigma` 0.25; a median of 0 thinks the whole budget), at
`--stub-decode-rate` tokens per second (30). The summary's `results.thinking` has the thinking tokens
and whether the budget held; `results.decision_calls` counts the decision calls, and
`results.decision_calls_without_tool_call` those that answered with no tool call.

**Other models.** NVIDIA Nemotron 3 Nano 30B-A3B (FP8) runs with `AUTONMI_MODEL_NAME=Nemotron-3-Nano
AUTONMI_TOOL_PARSER=qwen3_coder AUTONMI_REASONING=nemotron_v3` and the same thinking switch. Where
FlashInfer cannot build its attention kernels for the FP8 KV cache, add
`AUTONMI_VLLM_ARGS="--attention-backend TRITON_ATTN"`. With thinking off it runs the workflow and
verifies, but vLLM caches a Mamba hybrid's prefixes only in whole blocks of several thousand tokens, so
the workflow's contexts get no prefix-cache hits. With a budget it does not take vLLM's forced end of
thinking: it keeps reasoning in its answer, and some decision calls lose their tool call. The knob
needs Qwen3 for now.

## A GPU-heavy setting

The default setting makes about 8.6 short model calls per agent around two or three simulations, so
CPUs set the time. Agents that read documents, plan and reflect, and reason before they act lean on the
models instead. Two knobs, with the reasoning knob and a bigger model, make that setting:

- **`--plan-calls N`: model calls not tied to HPC work.** Each decision point (the choice of each
  simulation, and of the report) starts with N calls to `note(text)`, a cheap in-process tool that
  records the agent's plan before its first simulation and a reflection after each analysis. An agent
  that runs s simulations makes `N × (s + 1)` more model calls. Every call at a decision point after N
  or more notes is a decision call and gets the thinking budget. The physics is unchanged, so runs
  still verify. The summary counts each agent's notes per decision point (`results.notes`); notes
  beyond N or short of it are counted, not checked.
- **`--tool-result-tokens K`: longer contexts.** Each reference lookup returns, after its fields, a
  reference document of about K tokens: seeded sentences of words that are one token each with Qwen3's
  tokenizer. Each analysis returns, after its fields, the simulation's spectrum sampled to about K
  tokens of numbers. The fields the agent needs stay as they are, so a correct run does not depend on
  reading the padding.

With either knob on, the check `decision_calls_give_tool_calls` fails when a decision call answers
without a tool call, or a reply at a decision point before its N-th note does: either way the agent
stops there. The summary records prompt and completion tokens per call, and the notes per decision
point.

For a model larger than one GPU, see [Model servers](../guides/model-servers.md).

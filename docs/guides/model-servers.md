# Model servers

Without settings, each population's fleet calls the application's stub. With
`PopulationConfig.model` set, it calls OpenAI-compatible model servers, such as vLLM's, which run in a
job of their own. AUTONMI finds them through two files, as the repository's model job writes them:

- `endpoints`: one base URL per line, without `/v1`, written once every server answers;
- `api-key`: the servers' key, readable by its owner only.

## In a script

`autonmi.models.wait_for_servers` waits until every server in `endpoints` answers `/health`, and
returns the fleet's settings, a frozen `autonmi.models.ModelSettings`
([API](../api/autonmi/models.md)):

```python
from autonmi import CampaignConfig, PopulationConfig
from autonmi.models import wait_for_servers

model = await wait_for_servers("FLEET/endpoints", "FLEET/api-key", name="Qwen3-8B", max_tokens=512)
config = CampaignConfig(run_dir=..., population=PopulationConfig(model=model))
```

| `ModelSettings` field | Default | What it is |
|---|---|---|
| `endpoints`, `endpoints_file` | `()`, None | the servers' base URLs (a tuple), and the file read again after an outage |
| `api_key_file` | None | the key's file; never the key itself, since the settings go into the run's records |
| `name` | `Qwen3-8B` | the served model's name |
| `max_tokens` | 512 | per reply |
| `timeout_s` | 600 | per call |
| `thinking_off` | `{"enable_thinking": False}` | chat-template arguments sent with every call; `{}` sends none, so a model whose template thinks by default, as Qwen3's does, thinks |
| `outage_s` | 1,800 | how long a call waits for its server to come back ([Failures](../concepts/failures.md)) |
| `poll_s` | 5 | seconds between checks of the servers, while waiting for them and during an outage |

`wait_for_servers` takes the fields after its two files as keywords, and raises `TypeError` for a
keyword that is not one. It waits at most `wait_s` (1,800 s) for every server to answer, and raises
`TimeoutError` past it. The example mini-app's `--model-wait` sets `wait_s`.

Each population gets one Flowgentic `HTTPTransport` per server, with temperature 0. The settings have
no field for the key itself: they go into the run's records.

To compare the fleet's token counts with the servers' own, the script samples the servers' counters
over the campaign with `autonmi.vllm.VllmSampler` and writes them to `RUN/vllm/vllm.json` before it
calls `campaign.check()`, which then adds the check `tokens_match_the_servers` when the campaign has the
run's `MiniApp` and Flowgentic's export. The example mini-app, `examples/miniapp.py`, does this
with `--model openai`.

`vllm.json` holds, per server, the samples' times in Unix seconds and ten of vLLM's metrics as the
server reported them, summed over their labels: running and waiting requests, KV cache use, tokens,
prefix-cache queries and hits, preemptions and successful requests. Counters count since the
server started; `kv_cache_usage_perc` is a fraction per engine, 1 for a full cache. A sample a
server missed is counted in `errors` and leaves no entry. The names are in the
[API reference](../api/autonmi/vllm.md).

## Try it on a laptop

The tests run this path against two fake vLLM servers (`tests/fake_vllm.py`) that answer with the
tool-calling toy's stub, with vLLM's `/health`, chat API and counters:

```bash
.venv/bin/python -m pytest -q tests/test_autonmi.py -k "model_servers or outage"
```

One server refuses its first requests in the second test; the fleet waits it out, and the run's
checks, `tokens_match_the_servers` among them, pass.

## The model job on Slurm

`jobs/submit model FLEET [sbatch options]` submits `jobs/model.sh` with the cluster's settings from
`jobs/local.env` (see [Run under Dragon](dragon.md#on-slurm)). It is written for NVIDIA GPUs; for AMD
GPUs see [below](#amd-gpus). It starts one `vllm serve` per GPU of the
job, one at a time, and writes into `FLEET`: `endpoints` and `api-key`, `gpu.csv` (`nvidia-smi` every
second) and a log per server.

```bash
jobs/submit model FLEET --cpus-per-task=8 --mem=64G --time=01:30:00
```

- The servers run with prefix caching, automatic tool choice, a context of 32,768 tokens, 90 % of each
  GPU's memory, and `--enable-prompt-tokens-details`, so each call records how much of its prompt was
  still in the server's prefix cache.
- A server that dies is started again on its own port, up to `AUTONMI_VLLM_RESTARTS` times (3); past
  that the job ends.
- The job is requeueable. A requeued job starts over with the same key, on new ports; campaigns read
  `endpoints` again while they wait.
- It ends when `FLEET/stop` appears, or at its time limit. One model job can serve several campaigns.

| Variable | Default | What it sets |
|---|---|---|
| `AUTONMI_MODEL` | | the model's weights (a directory) |
| `AUTONMI_MODEL_NAME` | `Qwen3-8B` | the served name; give a mini-app the same with `--model-name` |
| `AUTONMI_TOOL_PARSER` | `hermes` | vLLM's tool-call parser |
| `AUTONMI_REASONING` | unset: no parser, and requests with a thinking budget fail | vLLM's reasoning parser, such as `qwen3` |
| `AUTONMI_REASONING_START`, `AUTONMI_REASONING_END` | `<think>`, `</think>` | what starts and ends the thinking |
| `AUTONMI_TP` | 1 | GPUs per server (tensor parallelism) |
| `AUTONMI_VLLM_ARGS` | | more `vllm serve` options; they come last, so a `--max-model-len` here replaces the 32,768 |
| `AUTONMI_VLLM_ENV` | | `NAME=VALUE` pairs separated by spaces, put in every server's environment |
| `AUTONMI_VLLM_RESTARTS` | 3 | restarts of a server that dies |

Once a server answers, the job prints its KV cache size and the attention backend vLLM chose. Check
the backend: vLLM's defaults are not the fastest settings on every GPU.

## AMD GPUs

`jobs/submit model-rocm FLEET [sbatch options]` submits `jobs/model-rocm.sh`: the same job for a node
of AMD Instinct GPUs, with a ROCm build of vLLM run from an apptainer image. It starts one server per
GPU, each pinned with `HIP_VISIBLE_DEVICES`, writes the same files into `FLEET` (`gpu.csv` from
`rocm-smi`), and restarts and stops as `jobs/model.sh` does. It has no `AUTONMI_TP`.

Left to its defaults, a ROCm build of vLLM can pick its Triton attention, which is slow on long
prompts. The job therefore serves with AITER's unified attention unless told otherwise. On one MI355X
(288 GB), a 30B model quantized to MXFP4 and a context of 131,072 tokens:

| Requests at once, tokens each | vLLM's defaults | `VLLM_ROCM_USE_AITER=1` and `--attention-backend ROCM_AITER_UNIFIED_ATTN` |
|---|---|---|
| 1 of 100,000 | 59 s | 6 s |
| 4 of 100,000 | 129 s | 14 s |
| 8 of 25,000 | 33 s | 7 s |

Each request generated 200 tokens. The variable alone changes nothing: the backend has to be named.
`--max-num-batched-tokens` is best left at vLLM's default: 131,072 gave no speed-up and shrank the KV
cache from 10.2 M to 3.9 M tokens.

| Variable | Default | What it sets |
|---|---|---|
| `AUTONMI_SIF` | required | the apptainer image with vLLM |
| `AUTONMI_BIND` | | directories bound into the container, separated by commas: where the model and `FLEET` are |
| `AUTONMI_SERVERS` | the node's GPUs (`SLURM_GPUS_ON_NODE`), else 8 | servers, one per GPU from GPU 0 |
| `AUTONMI_VLLM_ENV` | `VLLM_ROCM_USE_AITER=1` | the servers' environment; empty for none |
| `AUTONMI_ATTENTION` | `ROCM_AITER_UNIFIED_ATTN` | vLLM's `--attention-backend`; empty for vLLM's choice |
| `AUTONMI_AITER_DIR` | | a writable directory on a shared file system for a copy of the image's AITER package, bound over the original: AITER compiles kernels into its package directory on first use, and an image is read-only. Without it, an image whose AITER kernels are not compiled yet fails at start with `No module named 'aiter.jit.module_aiter_core'` |

The model's variables (`AUTONMI_MODEL`, `AUTONMI_MODEL_NAME`, `AUTONMI_TOOL_PARSER`, `AUTONMI_REASONING`
and its two markers, `AUTONMI_VLLM_ARGS`, `AUTONMI_VLLM_RESTARTS`) are those of the table above.

## A model larger than one GPU

`AUTONMI_TP=k jobs/submit model ...` starts one vLLM server per k GPUs of the job
(`--tensor-parallel-size k`). The fleet sees one replica per server, with its admission caps.

On hosts whose GPUs report peer access that their IOMMU then blocks, tensor parallelism hangs twice,
and needs two settings in `jobs/local.env`:

```bash
export NCCL_P2P_DISABLE=1                        # else NCCL hangs at start-up; with it, NCCL goes through host memory
AUTONMI_VLLM_ARGS="--disable-custom-all-reduce"  # else vLLM's own all-reduce hangs after a few minutes of serving
```

The first must be exported: the job scripts read `jobs/local.env` but pass on only what is exported,
and NCCL runs inside vLLM. Without the second, the server starts, serves for a few minutes, then its
engine times out waiting for its workers (`shm_broadcast` `TimeoutError`).

## Admission caps

Each replica admits calls while its live context in flight stays under `cap_tokens` and its requests in
flight under `cap_requests`, whichever binds first. The defaults are where one 96 GB GPU's throughput
peaked for Qwen3-8B on the screening workflow:

- 235,000 tokens of live context, with long contexts (7,400 tokens per call): well before the prefix
  cache starts evicting contexts about to be reused;
- 96 requests, with short contexts (1,500 tokens per call): past that, decoding slows with the number
  of sequences.

For another model or GPU, measure before you change them.

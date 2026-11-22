# The framework's runs on rust (21 Nov, MTU-188 and MTU-196)

The job scripts of the framework's first runs under Dragon, as they ran on rust. They are not yet
generalized like `jobs/submit` and `jobs/local.env`: the paths of rust's environments are at the top
of `env.sh` and `gpu_lib.sh`, and the scripts expect to be installed in `~/rascal-demo/mtu188/dragon/`.

| Script | What it runs |
|---|---|
| `env.sh` | the framework's environment: its venv (Flowgentic `main`, AsyncFlow, wfMiniAPI), Dragon from the demo's venv through a `.pth`, the demo's RHAPSODY and RaDEX overlay first on the path; `FW_CODE` is the framework's code |
| `nest_probe.py`, `nest_probe.sbatch` | the first check: populations as Dragon processes, each with an AsyncFlow engine on its own native backend, and their `MiniApp` parts assembled |
| `framework_dragon.sbatch` | the screening mini-app under `dragon -s`, CPU only (the stub) |
| `repeat.sbatch` | the same K times, with stack dumps (`AUTONMI_STACKS`), to catch a hang at exit |
| `gpu_lib.sh` | fresh model servers per run (the demo's `jobs/model.sh`), the demo and the framework under `dragon -s` |
| `gpu_check.sbatch` | the framework against one vLLM server, 100 agents |
| `compare.sbatch` | the demo and the framework on one node with two GPUs, each with fresh servers (`ORDER` sets which first) |

`scripts/compare_e2e.py` puts the two runs side by side. The records:
claude-collab `autonmi/experiments/2026-11-21-e2e-dragon-vllm/`.

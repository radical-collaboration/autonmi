# Changelog

AUTONMI's notable changes, newest first, in the format of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Added

- Lint rules for ruff, with a ratchet for the files written before them, and a blocking `lint` job in CI.
- pre-commit hooks: ruff, ruff-format, and checks for private keys, large files, trailing whitespace and final newlines.
- A `pyright` job in CI, in basic mode, that fails when its error count rises above 53.
- Line coverage in the test jobs' output, reported only.
- AGENTS.md, CONTRIBUTING.md and this changelog.
- A tool-calling toy beside the scripted one in `autonmi.conformance.toy` (`ToolToy`, factories `tool_definition` and `tool_definition_without_lookups`): an MCP lookup on servers it starts, a task that suspends and writes to the store, and a stub that answers from the messages alone.
- `examples/miniapp.py`, a mini-app that runs any application by its factory (`--definition module:function`), with the runtime, model-server and telemetry options the screening mini-app had.
- A `gpu` test marker, unknown markers refused (`--strict-markers`), and a time limit per test (`pytest-timeout`, in the `test` extra).
- `jobs/submit framework-dragon` (`jobs/framework-dragon.sh`): the tests with Dragon, then the conformance kit's Dragon run on the toys, as a Slurm job.

### Changed

- One environment. The framework's dependencies are the base ones; `requirements.txt` replaces `requirements-ci.txt`, `requirements-framework.txt` and `requirements-live.txt`, and installs wfMiniAPI from its commit, without a clone. The `framework` and `demo` extras are gone; `pytest-cov` is in the `test` extra.
- `import autonmi` imports the names it exports at once.
- CI: one `tests` job replaces `unit`, `framework` and `live`.

### Removed

- The screening application (`autonmi.apps.screening`), its mini-app (`examples/screening/miniapp.py`) and `scripts/parity_screening.py`. The agentic screening mini-app lives in workflow-mini-apps; run your own application with `examples/miniapp.py --definition`.
- The demo (`autonmi.demo`, `autonmi-launch`), its job scripts, tests and pages, `scripts/compare_e2e.py`, and the old names (the `rascal` package, `rascal-launch`, the `RASCAL_*` settings). The demo lives in the `autonmi-demo` repository.

### Fixed

- The tests no longer leave `rhapsody.session.*` and `asyncflow.session.*` directories in the checkout: they run in a temporary directory.
- The example mini-app and the docs' examples give AsyncFlow a work directory inside the run, so a run leaves no `asyncflow.session.*` directory in the working directory.
- The Dragon GPU tests pass on AMD GPUs: when `CUDA_VISIBLE_DEVICES` names no GPU, the toy simulation reports `ROCR_VISIBLE_DEVICES`, with which Dragon pins AMD GPUs; and `tests/dragon_nodes.py gpu` uses PyTorch only when it is installed.
- Local GPU pools pin their workers with `CUDA_VISIBLE_DEVICES` when the job sets both it and `ROCR_VISIBLE_DEVICES`, as Slurm can on NVIDIA nodes. Before, they set only `ROCR_VISIBLE_DEVICES` there, which CUDA ignores, so each worker saw every GPU of the job. They also pin `HIP_VISIBLE_DEVICES` when it lists GPUs, since HIP reads it before `CUDA_VISIBLE_DEVICES`. `simulation_gpus="all"` without Dragon also counts `CUDA_VISIBLE_DEVICES` first. With `ROCR_VISIBLE_DEVICES` empty and `CUDA_VISIBLE_DEVICES` unset, a pool now finds no GPU instead of pinning `CUDA_VISIBLE_DEVICES`.

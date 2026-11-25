# Changelog

AUTONMI's notable changes, newest first, in the format of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Added

- Lint rules for ruff, with a ratchet for the files written before them, and a blocking `lint` job in CI.
- pre-commit hooks: ruff, ruff-format, and checks for private keys, large files, trailing whitespace and final newlines.
- A `pyright` job in CI, in basic mode on the framework, that reports and does not fail.
- Line coverage in the test jobs' output, reported only.
- AGENTS.md, CONTRIBUTING.md and this changelog.
- The demo's campaigns across the nodes of one Dragon runtime (`autonmi-launch` under `jobs/submit campaign -N`). They need RHAPSODY's native backend with `hosts=`.
- The summary's `read_back`, and its check `reports_read_back_from_store`: the launcher reads the reports back with a fresh store client, and uses the agents' records when the store cannot be read.
- `jobs/scale`: campaigns from 1,000 agents on one CPU node to 300,000 on 30, as one chain of Slurm jobs.

### Fixed

- Under Dragon, `autonmi-launch` exits once its summary is written, without waiting for a Dragon call that does not return.
- `jobs/old_names.sh` keeps every element of an old setting that is an array.
- The tests no longer leave `rhapsody.session.*` and `asyncflow.session.*` directories in the checkout: they run in a temporary directory.
- The Dragon GPU tests pass on AMD GPUs: when `CUDA_VISIBLE_DEVICES` names no GPU, the toy simulation reports `ROCR_VISIBLE_DEVICES`, with which Dragon pins AMD GPUs; and `tests/dragon_nodes.py gpu` uses PyTorch only when it is installed.
- Local GPU pools pin their workers with `CUDA_VISIBLE_DEVICES` when the job sets both it and `ROCR_VISIBLE_DEVICES`, as Slurm can on NVIDIA nodes. Before, they set only `ROCR_VISIBLE_DEVICES` there, which CUDA ignores, so each worker saw every GPU of the job. They also pin `HIP_VISIBLE_DEVICES` when it lists GPUs, since HIP reads it before `CUDA_VISIBLE_DEVICES`. `simulation_gpus="all"` without Dragon also counts `CUDA_VISIBLE_DEVICES` first. With `ROCR_VISIBLE_DEVICES` empty and `CUDA_VISIBLE_DEVICES` unset, a pool now finds no GPU instead of pinning `CUDA_VISIBLE_DEVICES`.

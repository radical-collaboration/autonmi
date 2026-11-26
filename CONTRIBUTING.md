# Contributing to AUTONMI

The rules for code and prose, which reviews check, are the quality rubric in AGENTS.md.

## Environment

Install as [Getting started](docs/getting-started.md#install) says, with the clone of
workflow-mini-apps: the conformance kit's shape check needs it, and CI has it.

## Tests

```bash
.venv/bin/python -m pytest -q -rs
```

The tests run in a temporary directory (`tests/conftest.py`) and leave nothing in the checkout. Each
has 300 s to finish, a test under Dragon 1,800 s. Markers must be declared in `pyproject.toml`
(`--strict-markers`): `dragon`, `gpu` and `live`.

Coverage: add `--cov=autonmi`. It counts the pytest process, not the processes a campaign starts. CI
reports it and sets no threshold.

### Tests under Dragon

They need a node with Dragon, RaDEX and RHAPSODY's native backend, and skip themselves unless
`AUTONMI_DRAGON_TEST=1`. They start their own Dragon runtime: run them outside `dragon`.

```bash
AUTONMI_DRAGON_TEST=1 python -m pytest -rs
```

`AUTONMI_DRAGON_GPU=<id>` (or `AUTONMI_DRAGON_GPUS=0,1`) adds the GPU tests on one node, and
`AUTONMI_DRAGON_NODE_GPUS=1` the GPU test across nodes. In a job of several nodes,
`AUTONMI_DRAGON_LAUNCH` gives `test_nodes.py`'s runs the launcher's options for them.

On a Slurm cluster, `jobs/submit framework-dragon` runs them, then the conformance kit's Dragon run,
with the settings in `jobs/local.env` (copied from `jobs/local.env.example`, never committed): see
[Run under Dragon](docs/guides/dragon.md#on-slurm).

## Lint

```bash
uv tool install pre-commit
pre-commit install                                            # ruff, ruff-format and the file checks, on every commit
uvx ruff@0.17.6 check . && uvx ruff@0.17.6 format --check .   # what CI's lint job runs
```

The rules and their reasons are in `pyproject.toml`, under `[tool.ruff.lint]`. The findings in files written before the rules came in are listed under `per-file-ignores`: a cleanup removes a file's codes, and nothing adds one. `pyright` checks `src/autonmi` and `examples/` in basic mode (`[tool.pyright]`); CI fails when its error count rises above 53.

## Pull requests

- Branch from `main`. One change per pull request.
- CI passes.
- Say which tests ran, with their counts, and whether the Dragon tests ran.
- Add a line under "Unreleased" in `CHANGELOG.md` for anything a user would notice.
- A maintainer reviews and merges.

## Naming

- AUTONMI in prose; `autonmi` in code: packages, modules, `AUTONMI_*` settings, job names and branches.
- A test is named for the behaviour it checks, as a sentence: `test_a_campaign_keeps_the_conversations_of_its_first_agents`.
- Docstrings follow the Google style.

# Contributing to AUTONMI

AUTONMI has two parts with different dependencies: the framework (`src/autonmi`) and the LangGraph demo it grew from (`src/autonmi/demo`). Each needs its own Python environment. The rules for code and prose, which reviews check, are the quality rubric in AGENTS.md.

## Environments

Python 3.12. The commands use [uv](https://docs.astral.sh/uv/).

The demo, on Flowgentic 0.5.1:

```bash
uv venv --python 3.12 .venv/demo
uv pip install --python .venv/demo/bin/python -r requirements-ci.txt -e '.[test,demo]'
```

Add `-r requirements-live.txt` for the live dashboard's tests.

The framework, on Flowgentic 0.6.0 and the AsyncFlow, RHAPSODY and workflow-mini-apps commits that `requirements-framework.txt` pins. workflow-mini-apps comes from a clone, at the commit CI uses:

```bash
git clone https://github.com/radical-cybertools/workflow-mini-apps ../workflow-mini-apps
git -C ../workflow-mini-apps checkout 57a886ac81ccc3c805ea9f0b64b1da262e02ceb3
uv venv --python 3.12 .venv/framework
uv pip install --python .venv/framework/bin/python -r requirements-framework.txt -e ../workflow-mini-apps -e '.[test,framework]'
```

The two cannot share an environment: Flowgentic 0.6.0 changes the fleet API the demo uses.

## Tests

The tests run in a temporary directory (`tests/conftest.py`) and leave nothing in the checkout. Each
has 300 s to finish, a test under Dragon 1,800 s. Markers must be declared in `pyproject.toml`
(`--strict-markers`): `framework` (applied by `tests/conftest.py` to the framework's test files, which
skip without its environment), `dragon`, `gpu` and `live`.

- Demo environment: `.venv/demo/bin/python -m pytest -q`. The framework's tests skip themselves there.
- Framework environment: `.venv/framework/bin/python -m pytest -q` with the test files that CI's `framework` job lists in `.github/workflows/tests.yml`.
- Coverage: add `--cov=autonmi`, with `pytest-cov` installed. It counts the pytest process, not the processes a campaign starts. CI reports it and sets no threshold.

### Tests under Dragon

They need a node with Dragon, RaDEX and RHAPSODY's native backend, and skip themselves unless `AUTONMI_DRAGON_TEST=1`.

- The framework's Dragon tests, in `test_autonmi.py`, `test_recovery.py` and `test_nodes.py`, start their own Dragon runtime. Run them outside `dragon`, in the framework environment:

  ```bash
  AUTONMI_DRAGON_TEST=1 python -m pytest -rs tests/test_autonmi.py tests/test_recovery.py tests/test_nodes.py
  ```

  `AUTONMI_DRAGON_GPU=<id>` (or `AUTONMI_DRAGON_GPUS=0,1`) adds the GPU tests on one node, and `AUTONMI_DRAGON_NODE_GPUS=1` the GPU test across nodes. In a job of several nodes, `AUTONMI_DRAGON_LAUNCH` gives `test_nodes.py`'s runs the launcher's options for them.
- The demo's test runs inside Dragon, in the demo environment:

  ```bash
  AUTONMI_DRAGON_TEST=1 dragon -s jobs/pytest_dragon.py -m dragon tests/test_end_to_end.py
  ```

  On a Slurm cluster, `jobs/submit test` submits it, with the settings in `jobs/local.env` (copied from `jobs/local.env.example`, never committed).

## Lint

```bash
uv tool install pre-commit
pre-commit install                                            # ruff, ruff-format and the file checks, on every commit
uvx ruff@0.17.6 check . && uvx ruff@0.17.6 format --check .   # what CI's lint job runs
```

The rules and their reasons are in `pyproject.toml`, under `[tool.ruff.lint]`. The findings in files written before the rules came in are listed under `per-file-ignores`: a cleanup removes a file's codes, and nothing adds one. `pyright` checks the framework in its environment, in basic mode (`[tool.pyright]`); CI reports its errors.

## Pull requests

- Branch from `main`. One change per pull request.
- CI passes. The `pyright` job reports only.
- Say which tests ran, in which environment, with their counts, and whether the Dragon tests ran.
- Add a line under "Unreleased" in `CHANGELOG.md` for anything a user would notice.
- A maintainer reviews and merges.

## Naming

- AUTONMI in prose; `autonmi` in code: packages, modules, `AUTONMI_*` settings, job names and branches.
- The old names (the `rascal` package, `rascal-launch`, the `RASCAL_*` settings) still work and warn. Use the new ones.
- A test is named for the behaviour it checks, as a sentence: `test_a_campaign_keeps_the_conversations_of_its_first_agents`.
- Docstrings follow the Google style.

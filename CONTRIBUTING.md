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

## Releases

Versions follow SemVer 0.x: a minor release may break the API, and its changelog says what breaks and
how to migrate; a patch release only fixes. The version lives in `pyproject.toml` alone. A release is a
GitHub release, made by `.github/workflows/release.yml` from a `v*` tag: the wheel, the sdist, the
documentation zipped (it opens without a server) and `requirements.txt`, with the changelog's section as
its notes. Nothing goes to PyPI while the repository is private.

1. A pull request from `release/vX.Y.Z`, or `release/vX.Y.ZrcN` for a release candidate:
   - `version` in `pyproject.toml`: `X.Y.Z`, or `X.Y.ZrcN`.
   - `CHANGELOG.md`: the open section (`## Unreleased`, or `## X.Y.Z - Unreleased` once a release
     candidate has named it) becomes `## X.Y.Z - YYYY-MM-DD`, with a new, empty `## Unreleased` above it;
     for a release candidate it becomes `## X.Y.Z - Unreleased`.
   - `requirements.txt`: released versions, matching the ranges in `pyproject.toml`. A dependency still
     at a commit is named in the changelog's section.
2. CI passes on it, the release rehearsal included: it builds what the release attaches, checks the
   version against the branch's name and the changelog, and keeps the files as an artifact.
3. The gate, on a Slurm cluster with Dragon, with the rehearsal's files and a copy of the branch without
   `src/`: the job scripts put `src/` on `PYTHONPATH`, so without it the installed wheel is what runs. In
   a fresh environment with Dragon and RaDEX:

   ```bash
   pip install -r requirements.txt 'autonmi-X.Y.Z-py3-none-any.whl[test]'
   git clone https://github.com/radical-cybertools/workflow-mini-apps ../workflow-mini-apps
   git -C ../workflow-mini-apps checkout <the version requirements.txt installs>
   pip install --no-deps -e ../workflow-mini-apps   # the conformance kit's shape check needs the clone
   python -m pytest -q -rs
   jobs/submit framework-dragon
   ```

   `jobs/local.env` names that environment as `AUTONMI_VENV`, with `AUTONMI_OVERLAY` empty, so that
   nothing shadows the requirements. Every test passes or skips for a stated reason (hardware the node
   lacks, an upstream change not released yet), and the job's three steps pass: the tests under Dragon,
   and the conformance kit's Dragon runs on the two toys.
4. Merge with a merge commit, then tag the merge commit and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "AUTONMI X.Y.Z" <merge commit>
   git push origin vX.Y.Z
   ```

   The release workflow makes the release; a pre-release version makes a pre-release.
5. Check the release's page: four files, and the notes. A tag is never moved: a broken release is
   followed by the next release candidate or patch.

## Naming

- AUTONMI in prose; `autonmi` in code: packages, modules, `AUTONMI_*` settings, job names and branches.
- A test is named for the behaviour it checks, as a sentence: `test_a_campaign_keeps_the_conversations_of_its_first_agents`.
- Docstrings follow the Google style.

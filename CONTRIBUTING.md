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
how to migrate; a patch release only fixes. The version lives in `pyproject.toml` alone.

A `v*` tag releases, by `.github/workflows/release.yml`. It builds the wheel and the sdist once, uploads
them to TestPyPI, installs the wheel from there in a fresh environment, and uploads the same files to
PyPI. Then it makes the GitHub release: the wheel, the sdist, the documentation zipped (it opens without a
server) and `requirements.txt`, with the changelog's section as its notes. The uploads use PyPI's Trusted
Publishing, so no token is stored anywhere, and carry attestations of where they were built.

1. A pull request from `release/vX.Y.Z`, or `release/vX.Y.ZrcN` for a release candidate:
   - `version` in `pyproject.toml`: `X.Y.Z`, or `X.Y.ZrcN`.
   - `CHANGELOG.md`: the open section (`## Unreleased`, or `## X.Y.Z - Unreleased` once a release
     candidate has named it) becomes `## X.Y.Z - YYYY-MM-DD`, with a new, empty `## Unreleased` above it;
     for a release candidate it becomes `## X.Y.Z - Unreleased`.
   - `requirements.txt`: releases on PyPI, matching the ranges in `pyproject.toml`. `pip install autonmi-py`
     resolves those ranges on PyPI, so every dependency must be there.
2. CI passes on it, the release rehearsal included: it builds what the release attaches, checks the wheel
   and the sdist as PyPI does (`twine check --strict`), checks the version against the branch's name and
   the changelog, installs the wheel in a fresh environment with its dependencies from PyPI, and keeps
   the files as two artifacts: `dist`, the wheel and the sdist, and `release-vX.Y.Z`, the documentation,
   `requirements.txt` and the notes. Nothing is uploaded.
3. The gate, on a Slurm cluster with Dragon, with the rehearsal's files and a copy of the branch without
   `src/`: the job scripts put `src/` on `PYTHONPATH`, so without it the installed wheel is what runs. In
   a fresh environment with Dragon and RaDEX:

   ```bash
   gh run download <the rehearsal's run id> --repo radical-collaboration/autonmi -n dist -n release-vX.Y.Z
   pip install -r release-vX.Y.Z/requirements.txt 'dist/autonmi_py-X.Y.Z-py3-none-any.whl[test]'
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
4. Merge with a merge commit, then tag the merge commit and push the tag. Push no `v*` tag before the
   one-off setup below is done: from then on, a `v*` tag publishes.

   ```bash
   git tag -a vX.Y.Z -m "AUTONMI X.Y.Z" <merge commit>
   git push origin vX.Y.Z
   ```

   The release workflow makes the release; a pre-release version makes a pre-release, on PyPI too.
5. The workflow's jobs, in order, each after the one before passes:
   - `release build`: the rehearsal's steps, on the tag, and a check that the tag's commit is on `main`.
   - `testpypi`: uploads the wheel and the sdist to TestPyPI, in the `testpypi` environment.
   - `testpypi-install`: checks that TestPyPI's two files have the SHA-256 of `release build`'s, downloads
     the wheel, installs it in a fresh environment with its dependencies from PyPI (a package on TestPyPI
     can be anyone's), and imports `autonmi` at the tag's version.
   - `pypi`: uploads the same files to PyPI, in the `pypi` environment, once a required reviewer approves.
     Before you approve, check the TestPyPI upload yourself, in a fresh environment:

     ```bash
     python -m venv /tmp/autonmi-X.Y.Z && cd /tmp/autonmi-X.Y.Z
     bin/pip download --no-deps --index-url https://test.pypi.org/simple/ autonmi-py==X.Y.Z
     bin/pip install autonmi_py-X.Y.Z-py3-none-any.whl   # its dependencies from PyPI
     bin/python -c "import autonmi; print(autonmi.__version__)"
     ```

   - `github-release`: makes the GitHub release.
   - `docs-site`: builds the documentation from the tag and deploys it to
     [radical-collaboration.github.io/autonmi](https://radical-collaboration.github.io/autonmi/), by
     `.github/workflows/pages.yml`, if the release is the latest one: a pre-release leaves the site as it
     is. To deploy it again for a release tag, run `pages` by hand ("Actions", "pages", "Run workflow").

   When a job fails, fix the cause outside the workflow (a publisher, an environment, TestPyPI's index)
   and use "Re-run failed jobs", never "Re-run all jobs". A new `release build` makes files with other
   bytes, which TestPyPI and PyPI refuse for a version they hold, and the version would be left on
   TestPyPI, or on PyPI, without its GitHub release.
6. Check the pages: on PyPI, the version, the README with its images, and the files' provenance; on
   GitHub, the release's four files and its notes; the documentation site at the new version. A tag is never moved, and PyPI never takes a version
   twice: a broken release is yanked on PyPI and followed by the next release candidate or patch.

### Setting up PyPI and TestPyPI, once

A maintainer with admin rights on the repository, and accounts on [PyPI](https://pypi.org) and
[TestPyPI](https://test.pypi.org) (two separate accounts), does this before the first release to PyPI, in
this order. The publishers come last: once they exist, a `v*` tag publishes, so the rules that guard the
tag must be there first. Push no `v*` tag until all of it is done.

1. Make the repository public. GitHub's Free plan gives environments' rules to public repositories only.
2. Under the repository's "Settings", "Environments", create `testpypi` and `pypi`. On both, allow
   deployments from tags matching `v*` only. On `pypi`, add the maintainers who approve uploads as required
   reviewers.
3. Under "Settings", "Rules", "Rulesets", add a tag ruleset for tags matching `v*` that restricts their
   creation, update and deletion, with the maintainers who release on its bypass list. Then only they can
   push a `v*` tag.
4. On TestPyPI, under "Your account", "Publishing", add a pending publisher for GitHub: the project name
   `autonmi-py`, the owner `radical-collaboration`, the repository `autonmi`, the workflow `release.yml` and
   the environment `testpypi`. A pending publisher does not reserve the name: the first upload creates the
   project, with its publisher.
5. On PyPI, the same, with the environment `pypi`.
6. After the first release, add the other maintainers to the project on PyPI and TestPyPI
   ("Collaborators").
7. For the documentation site: under "Settings", "Pages", set the source to "GitHub Actions". That creates
   the `github-pages` environment: allow deployments from `main` (to run `pages` by hand) and from tags
   matching `v*` (the release workflow).

## Naming

- AUTONMI in prose; `autonmi` in code: packages, modules, `AUTONMI_*` settings, job names and branches.
- A test is named for the behaviour it checks, as a sentence: `test_a_campaign_keeps_the_conversations_of_its_first_agents`.
- Docstrings follow the Google style.

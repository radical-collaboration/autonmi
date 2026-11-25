# AUTONMI: guide for coding agents

AUTONMI runs populations of agents at HPC scale on Flowgentic, AsyncFlow, RHAPSODY, RaDEX and Dragon. `src/autonmi` is the framework; the LangGraph demo it grew from lives in the `autonmi-demo` repository. CONTRIBUTING.md is the guide for people: the environment, tests under Dragon, pull requests, naming.

## Environment

One environment: `requirements.txt` with `.[test]`, and workflow-mini-apps from a clone for the conformance kit's shape check (docs/getting-started.md, "Install"). A test skips itself when Dragon, a GPU or that clone is missing: report which tests ran, and count a skip as not run.

## Before a pull request

- `ruff check .` and `ruff format --check .` pass. `pre-commit install` runs both on every commit.
- The tests of every environment the change touches pass, with the same results as `main` or the difference explained.
- A change to code that runs under Dragon (populations, pools, the runtime, the toys, `tests/dragon_*.py`) passes its Dragon tests on a node with Dragon (CONTRIBUTING.md, "Tests under Dragon").
- `CHANGELOG.md` gets a line under "Unreleased" for anything a user would notice.

## Lint

- The rules, and the reason for each, are `[tool.ruff.lint]` in `pyproject.toml`.
- The ratchet: `per-file-ignores` lists each file's findings from when the rules came in. A listed code silences that rule in the whole file, new lines too, and ruff does not report a code a file no longer needs. So: new code passes every rule, fix a finding rather than list it, and when you clean a file, delete the codes it no longer needs.
- A finding the code must keep is silenced on its line, with its reason: `# noqa: BLE001 - a probe must not stop the sampler`.
- `pyright` checks `src/autonmi` and `examples/` in basic mode (`[tool.pyright]`). CI fails when its error count rises above 53; a change adds none.

## Gotchas

- Some docstrings are run-time data: a module's `__doc__` given to `argparse` is its `--help` (`examples/miniapp.py`, `autonmi.conformance`). Editing one changes what the command prints: say so in the PR.
- RHAPSODY's `Session` and AsyncFlow's `WorkflowEngine` write `rhapsody.session.*` and `asyncflow.session.*` into their `work_dir`, which defaults to the working directory. Pass a `work_dir` inside the run directory. `tests/conftest.py` runs the tests in a temporary directory, so a test run leaves nothing in the checkout.
- `ruff format` also formats the Python blocks in Markdown files, and turns a pymdownx snippet include (`--8<-- "file.py"`) into `--8 < --"file.py"`. Wrap such a block in `<!-- fmt: off -->` and `<!-- fmt: on -->`.

## Quality rubric

Every change meets it, and reviews check it.

- Every line earns its place; deleting is better than adding.
- Docstrings state the contract: what it does, arguments, returns, raises, invariants and side effects. They don't restate the code. The summary line is imperative. No "This function…".
- Comments say why, never what.
- No speculative abstractions, unused options, defensive code for impossible states, or broad `except`.
- No marketing words ("powerful", "seamless", "robust"), no emojis, no filler.
- Prose: short sentences, facts with their conditions.
- AUTONMI in prose, `autonmi` in code.
- Nothing invented: every claim checked against the code, every example run.
- No cluster names or login details, no internal task IDs in the repository.

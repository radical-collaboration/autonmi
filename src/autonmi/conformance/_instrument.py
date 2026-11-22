"""The definition the kit runs: the application's own, with what the kit records and changes.

`Instrumented` wraps an application's definition. It records, per population, each agent's tasks by
their outcome (from the tool runtime's records) and the rows as the application returned them,
before AUTONMI adds its fields; with `suspend_all`, every task tool suspends its agent. It is
picklable when the definition is: under Dragon the campaign pickles it into each population's
process. It lives in a module of its own, not in the kit's script, so that it pickles by this
module's name when the script runs as `__main__`.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

KIT_DIR = "conformance"  # the kit's own records, in each run's directory
_STATE = "autonmi.conformance"  # the kit's key in a population's state


class Instrumented:
    """An application's definition, as the kit runs it (see the module's docstring)."""

    def __init__(self, inner: Any, suspend_all: bool = False) -> None:
        self.inner = inner
        self.suspend_all = suspend_all
        self.name = inner.name
        self.knobs = inner.knobs

    def agents(self):
        return self.inner.agents()

    def stub(self, replica: int):
        return self.inner.stub(replica)

    def services(self, run_dir: Path, servers: int = 1):
        services = getattr(self.inner, "services", None)
        return services(run_dir, servers) if services is not None else ([], [])

    def verify(self, rows: list[dict], store: Any):
        return self.inner.verify(rows, store)

    def build(self, pop):
        from autonmi.scripted import ScriptedAgent

        agent = self.inner.build(pop)
        tasks: dict[str, Counter] = defaultdict(Counter)
        pop.state[_STATE] = {"tasks": tasks}
        own = agent.on_task

        def on_task(record) -> None:
            tasks[record.info.agent_id][record.outcome] += 1
            if own is not None:
                own(record)

        agent.on_task = on_task
        if self.suspend_all:
            from flowgentic.tools import TaskTool

            if isinstance(agent, ScriptedAgent):
                agent.simulate = dataclasses.replace(agent.simulate, suspend=True)
            else:
                agent.tools = [
                    dataclasses.replace(t, suspend=True) if isinstance(t, TaskTool) else t for t in agent.tools
                ]
        return agent

    def rows(self, pop) -> list[dict]:
        rows = self.inner.rows(pop)
        kit = Path(pop.run_dir) / KIT_DIR
        kit.mkdir(parents=True, exist_ok=True)
        name = f"p{pop.index:03d}"
        try:
            json.dumps(rows)
            error = None
        except (TypeError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        raw = {"rows": json.loads(json.dumps(rows, default=repr)), "serialisable": error is None, "error": error}
        (kit / f"raw-rows-{name}.json").write_text(json.dumps(raw) + "\n")
        tasks = (pop.state.get(_STATE) or {}).get("tasks", {})
        (kit / f"tasks-{name}.json").write_text(json.dumps({a: dict(c) for a, c in tasks.items()}) + "\n")
        return rows


def load(name: str):
    """The object `module:attribute` names."""
    import importlib

    module, _, attr = name.partition(":")
    if not module or not attr:
        raise ValueError(f"{name!r} is not 'module:attribute'")
    obj = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def agent_ids_after_unpickling(blob: bytes) -> list[str]:
    """In a spawned process: the definition, unpickled, and its agents' ids."""
    import pickle

    return [a.id for a in pickle.loads(blob).agents()]

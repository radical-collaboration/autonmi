"""The definition the kit runs: the application's own, with what the kit records and changes.

`Instrumented` wraps an application's definition. It records, per population, each agent's tasks by
their outcome (from the tool runtime's records) and the rows as the application returned them,
before AUTONMI adds its fields; with `suspend_all`, every task tool suspends its agent; with
`rerun=n`, once every agent of a population has ended, it runs the first n tasks that completed
again, with the same arguments, to see that a task is safe to run again for the same call. It is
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

__all__ = ["KIT_DIR", "Instrumented", "agent_ids_after_unpickling", "callable_after_unpickling", "load"]

KIT_DIR = "conformance"  # the kit's own records, in each run's directory
_STATE = "autonmi.conformance"  # the kit's key in a population's state


class Instrumented:
    """An application's definition, as the kit runs it (see the module's docstring)."""

    def __init__(self, inner: Any, suspend_all: bool = False, rerun: int = 0) -> None:
        self.inner = inner
        self.suspend_all = suspend_all
        self.rerun = rerun
        self.name = inner.name
        self.knobs = inner.knobs
        for member in ("can_be_called", "called_input"):  # calls between agents, when the definition has them
            if hasattr(inner, member):
                setattr(self, member, getattr(inner, member))

    def agents(self):
        return self.inner.agents()

    def stub(self, replica: int):
        return self.inner.stub(replica)

    def services(self, run_dir: Path, servers: int = 1):
        return self.inner.services(run_dir, servers)

    def verify(self, rows: list[dict], store: Any):
        return self.inner.verify(rows, store)

    def build(self, pop):
        from autonmi.scripted import ScriptedAgent

        agent = self.inner.build(pop)
        tasks: dict[str, Counter] = defaultdict(Counter)
        again: list = []  # the first tasks that completed, to run again: (record, its value)
        pop.state[_STATE] = {"tasks": tasks, "again": again}
        own = agent.on_task

        def on_task(record) -> None:
            tasks[record.info.agent_id][record.outcome] += 1
            if record.ok and len(again) < self.rerun:
                again.append(record)
            if own is not None:
                own(record)

        agent.on_task = on_task
        from flowgentic.tools import TaskTool

        tools = [agent.simulate] if isinstance(agent, ScriptedAgent) else agent.tools
        pop.state[_STATE]["tools"] = {t.name: t for t in tools if isinstance(t, TaskTool)}
        if self.suspend_all:
            if isinstance(agent, ScriptedAgent):
                if isinstance(agent.simulate, TaskTool):  # an agent may run no simulation (None)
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
        state = pop.state.get(_STATE) or {}
        tasks = state.get("tasks", {})
        (kit / f"tasks-{name}.json").write_text(json.dumps({a: dict(c) for a, c in tasks.items()}) + "\n")
        if self.rerun:
            reruns = [_again(state["tools"].get(r.info.tool), r) for r in state.get("again", [])]
            (kit / f"rerun-{name}.json").write_text(json.dumps(reruns) + "\n")
        return rows


def _again(tool, record) -> dict:
    """Run a completed task's function again, with the same arguments, in a thread of this process.

    This process has the population's store open. Returns the task's tool, agent and call, whether it
    ran, and whether it gave the same value. A run past 600 s is reported as failed and left to end on
    its own: the kit does not wait for it.
    """
    import asyncio
    import inspect
    from concurrent.futures import ThreadPoolExecutor

    out = {"tool": record.info.tool, "agent_id": record.info.agent_id, "call_id": record.info.call_id}
    if tool is None:
        return {**out, "ok": False, "error": "the task's tool is not among the agent's task tools"}

    def call():
        value = tool.fn(**record.info.kwargs)
        return asyncio.run(value) if inspect.isawaitable(value) else value

    pool = ThreadPoolExecutor(1)
    try:
        value = pool.submit(call).result(timeout=600)
    except Exception as exc:  # noqa: BLE001 - reported
        return {**out, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
    finally:
        pool.shutdown(wait=False)

    def seen(v):
        v = tool.output(v) if tool.output is not None else v
        return json.dumps(v, default=repr, sort_keys=True)

    return {**out, "ok": True, "same": seen(value) == seen(record.value)}


def load(name: str):
    """Import the object that `module:attribute` names."""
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


def callable_after_unpickling(blob: bytes, ids: list[str]) -> list[bool]:
    """In a spawned process: the definition, unpickled, and whether `can_be_called` accepts each id."""
    import pickle

    can = pickle.loads(blob).can_be_called
    return [bool(can(i)) for i in ids]

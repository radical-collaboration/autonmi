"""Native task service ownership stays behind RHAPSODY's boundary."""

import ast
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonmi import native_tasks


def test_facade_owns_backend_context_and_preserves_task_errors(monkeypatch):
    dragon_tasks = pytest.importorskip("rhapsody.backends.execution.dragon_tasks")

    events = []
    descriptor = SimpleNamespace(hosts=("node",), queues={"node": "queue"})

    @contextmanager
    def pools(task, workers):
        events.append((task, workers))
        try:
            yield descriptor
        finally:
            events.append("closed")

    monkeypatch.setattr(dragon_tasks, "dragon_task_pools", pools)
    with pytest.raises(RuntimeError, match="workflow"), native_tasks.native_task_pools("app:simulate", 96) as actual:
        assert actual is descriptor
        raise RuntimeError("workflow")
    assert events == [("app:simulate", 96), "closed"]


def test_host_discovery_delegates_to_rhapsody(monkeypatch):
    dragon_tasks = pytest.importorskip("rhapsody.backends.execution.dragon_tasks")

    monkeypatch.setattr(dragon_tasks, "allocation_hosts", lambda: ("node-z", "node-a"))
    assert native_tasks.native_task_hosts() == ("node-z", "node-a")


def test_no_direct_dragon_imports():
    tree = ast.parse(Path(native_tasks.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("dragon")
        elif isinstance(node, ast.Import):
            assert all(not alias.name.startswith("dragon") for alias in node.names)

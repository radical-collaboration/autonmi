"""Where the launcher puts the agent processes, and the local runtime's placement arguments."""

from __future__ import annotations

import queue

import pytest

from autonmi.demo.launch.runtime import LocalRuntime, assign_hosts


@pytest.mark.parametrize(
    "processes, nodes, expected",
    [
        (2, ["a"], ["a", "a"]),
        (4, ["a", "b"], ["a", "a", "b", "b"]),
        (5, ["a", "b"], ["a", "a", "a", "b", "b"]),
        (3, ["a", "b", "c"], ["a", "b", "c"]),
        (2, ["a", "b", "c"], ["a", "b"]),
        (6, ["a", "b", "c"], ["a", "a", "b", "b", "c", "c"]),
    ],
)
def test_agent_processes_go_to_the_nodes_in_contiguous_blocks(processes, nodes, expected):
    assert assign_hosts(processes, nodes) == expected


def test_every_node_gets_its_share_at_scale():
    nodes = [f"n{i:02d}" for i in range(95)]
    placed = assign_hosts(200, nodes)
    counts = [placed.count(n) for n in nodes]
    assert sum(counts) == 200
    assert max(counts) - min(counts) <= 1
    assert placed == sorted(placed)  # blocks, in the nodes' order


def test_no_nodes_is_an_error():
    with pytest.raises(ValueError):
        assign_hosts(2, [])


def test_the_local_runtime_has_one_node_and_ignores_placements():
    rt = LocalRuntime()
    assert rt.nodes == [rt.head]
    assert rt.describe()["nodes"] == [rt.head]
    q = rt.queue(4, host=rt.head)
    assert isinstance(q, queue.Queue)
    out = []
    t = rt.start(out.append, ("ran",), "placed", host="any-node")
    t.join(timeout=5)
    assert out == ["ran"]

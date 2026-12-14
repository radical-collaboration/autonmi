"""Manage native simulation pools through RHAPSODY without importing Dragon."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def native_task_hosts() -> tuple[str, ...]:
    """Return allocation-order hosts of the existing runtime through RHAPSODY."""
    from rhapsody.backends.execution.dragon_tasks import allocation_hosts

    return allocation_hosts()


@contextmanager
def native_task_pools(task: str, workers_per_node: int = 96) -> Iterator[Any]:
    """Own shared per-node pools for direct native-tool simulation submission.

    Args:
        task: Importable synchronous module:function. Workers receive requests as
            (keyword_arguments, reply_handle), returning results with reply_handle.put.
            Exceptions become dictionaries with a reserved error key.
        workers_per_node: Total simulation workers on each node, shared by populations.

    Yield RHAPSODY's live hosts/queues descriptor. The context owns and closes queues
    and workers; clients must not destroy them. Use inside one existing Dragon runtime.
    Storage and inference are separate services. This experimental path does not
    implement AsyncFlow admission, task accounting, retries or deduplication. Already
    admitted work can outlive a cancelled agent wait. RHAPSODY handles placement,
    bounded graceful shutdown, and forced close after workflow failures/timeouts.
    """
    from rhapsody.backends.execution.dragon_tasks import dragon_task_pools

    with dragon_task_pools(task, workers_per_node) as pools:
        yield pools

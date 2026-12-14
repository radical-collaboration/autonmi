# Native simulation task pools (experimental)

AUTONMI can own host-local simulation queues and worker pools for native tools:

```python
from autonmi.native_tasks import native_task_hosts, native_task_pools

# Inside an already running Dragon runtime, not a separate runtime per node.
print(native_task_hosts())
with native_task_pools("myapp.simulation:compute", workers_per_node=96) as pools:
    # pools.hosts is in allocation order; pools.queues maps hostname -> live queue.
    # Pass these live queue handles to your application here.
    ...
```

This requires RHAPSODY's new `backends.execution.dragon_tasks` module. It is not
available just by installing an older remote dependency pin. All workers must
be able to import the task reference. AUTONMI imports no Dragon modules; RHAPSODY
handles native placement, queue creation and the single allocation-wide ProcessGroup.
The worker budget is total per node, shared by every population using that pool.

## Request/reply protocol

Send `(keyword_arguments, reply_handle)` to the execution host's queue. The handle
must be picklable and implement `put(value)`; it belongs to the client, not the
worker. Successful results are returned unchanged. Task exceptions become
`{"error": "ExceptionType: message"}`; successful dictionaries must not use that
reserved error key. The task must be synchronous. Storage attachment and argument
preparation are application responsibilities; do not pass live event loops/clients.

The pool context owns queues/workers. On successful exit it sends STOP after queued
work, waits for a bounded graceful join, and closes workers; on workflow failure it
closes workers directly. A graceful join timeout escalates through stop/close.
Queues are destroyed after workers. Own application storage in an outer context so
it remains alive until the pool exits. No runtime or inference pipeline is launched
by this API. A ProcessGroup start is not an application-specific readiness protocol.

## Explicit semantic boundary

This moves lifecycle ownership into AUTONMI; it is NOT an implementation of the
full AsyncFlow/ToolRuntime task contract. There is no admission policy, durable
per-agent task accounting, automatic retry/deduplication or recovery. A cancelled
client wait does not withdraw admitted work. Worker or reply-delivery failures can
leave the client waiting until its timeout. SIGKILL/broken-runtime cleanup cannot
be guaranteed by a Python context manager. Do not equate pool submission with a
Batch/AsyncFlow task or claim conformance from successful application reports.

The native screening variant composes this API with its own shared dictionary and
simulation computation. It no longer creates queues/process groups or serves a
simulation request loop. Framework integration of richer task semantics should
be a separately specified feature rather than silently changing this protocol.

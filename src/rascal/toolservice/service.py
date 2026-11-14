"""The tool service: one process that calls MCP tools for every agent process, fed over queues.

From the MTU-80 prototype, reduced to MCP calls, with MTU-98's supervised client pool. Agent
processes send requests on one request queue; the service answers each process on its own reply
queue. Under Dragon these are Dragon queues and the service is a Dragon process; in local runs they
are `queue.Queue`s and the service is a thread. Both have the same `put` and `get` interface.

A request is `(uid, tool, args, src, t_ask)`: the call's uid (`{thread_id}.{tool_call_id}`), the
MCP tool's name and arguments, the index of the asking process, and when it asked. Processes send
lists of requests, pickled; `None` stops the service. A completion is `(uid, ok, payload, stamps)`:
`payload` is the tool's result (a dict) or the error's text, and `stamps` is
`(t_recv, t_call, t_done)`. The service sends lists of completions, pickled.

A repeated uid is answered without calling again: while the first call runs, the new asker joins
its waiters; once it has finished, the asker gets the kept completion at once.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import queue
import threading
import time
import traceback
from array import array
from collections import Counter, defaultdict

from rascal.telemetry import percentiles

CHUNK = 512  # requests or completions per queue message


def pack(obj) -> bytes:
    return pickle.dumps(obj, protocol=5)


unpack = pickle.loads


def mcp_data(result) -> tuple[bool, object]:
    """`(ok, data)` from an MCP `CallToolResult`: its structured content or its text."""
    is_error = getattr(result, "is_error", None)
    if is_error is None:
        is_error = getattr(result, "isError", False)
    texts = [getattr(b, "text", None) for b in (getattr(result, "content", None) or [])]
    texts = [t for t in texts if t]
    if is_error:
        return False, " ".join(texts)[:500] or "the tool failed"
    sc = getattr(result, "structured_content", None)
    if sc is None:
        sc = getattr(result, "structuredContent", None)
    if isinstance(sc, dict):
        return True, sc["result"] if set(sc) == {"result"} else sc
    for t in texts:
        try:
            return True, json.loads(t)
        except ValueError:
            return True, {"text": t}
    return False, f"no data in MCP result {result!r}"[:300]


class _Rec:
    __slots__ = ("completion", "t_recv", "waiters")

    def __init__(self, src: int, t_recv: float) -> None:
        self.waiters = [src]
        self.completion = None
        self.t_recv = t_recv


class ToolService:
    """See the module's docstring. `out(src, completions)` sends a list of completions to process `src`."""

    def __init__(self, pool, out, call_timeout: float = 120.0) -> None:
        self.pool = pool
        self.out = out
        self.call_timeout = call_timeout
        self.recs: dict[str, _Rec] = {}
        self.outbox: dict[int, list] = defaultdict(list)
        self._flush_scheduled = False
        self.inflight = 0
        self.received = 0
        self.repeats_running = 0
        self.repeats_done = 0
        self.ok: Counter[str] = Counter()
        self.failed: Counter[str] = Counter()
        self.failures: list[str] = []
        self.queue_s = array("d")  # received to call started
        self.call_s = array("d")  # the call, through the pool
        self._tasks: set[asyncio.Task] = set()

    def on_requests(self, msgs: list, t_recv: float) -> None:
        loop = asyncio.get_running_loop()
        for uid, tool, args, src, _t_ask in msgs:
            self.received += 1
            rec = self.recs.get(uid)
            if rec is None:
                rec = self.recs[uid] = _Rec(src, t_recv)
                self.inflight += 1
                task = loop.create_task(self._call(uid, rec, tool, args))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
            elif rec.completion is None:
                self.repeats_running += 1
                rec.waiters.append(src)
            else:
                self.repeats_done += 1
                self._queue(src, rec.completion)

    async def _call(self, uid: str, rec: _Rec, tool: str, args: dict) -> None:
        t_call = time.time()
        try:
            result = await self.pool.call(tool, args, timeout=self.call_timeout, idempotent=True)
            ok, payload = mcp_data(result)
        except Exception as exc:  # noqa: BLE001 - reported to the agent
            ok, payload = False, f"{type(exc).__name__}: {exc}"[:500]
        t_done = time.time()
        self.inflight -= 1
        (self.ok if ok else self.failed)[tool] += 1
        if not ok and len(self.failures) < 10:
            self.failures.append(f"{uid}: {payload}"[:300])
        self.queue_s.append(t_call - rec.t_recv)
        self.call_s.append(t_done - t_call)
        rec.completion = (uid, ok, payload, (rec.t_recv, t_call, t_done))
        for src in rec.waiters:
            self._queue(src, rec.completion)
        rec.waiters = []

    def _queue(self, src: int, completion: tuple) -> None:
        self.outbox[src].append(completion)
        if not self._flush_scheduled:
            self._flush_scheduled = True
            asyncio.get_running_loop().call_soon(self._flush)

    def _flush(self) -> None:
        self._flush_scheduled = False
        outbox, self.outbox = self.outbox, defaultdict(list)
        for src, items in outbox.items():
            self.out(src, items)

    async def drain(self, timeout: float = 60.0) -> None:
        end = time.monotonic() + timeout
        while self.inflight and time.monotonic() < end:
            await asyncio.sleep(0.05)
        self._flush()

    def metrics(self) -> dict:
        return {
            "received": self.received,
            "unique": len(self.recs),
            "repeats_running": self.repeats_running,
            "repeats_done": self.repeats_done,
            "ok": dict(self.ok),
            "failed": dict(self.failed),
            "failures": self.failures,
            "queue_s": percentiles(self.queue_s),
            "call_s": percentiles(self.call_s),
        }


class QueueReader(threading.Thread):
    """Blocks on a queue, unpickles what arrived, and hands each pass to the event loop at once.

    Each message is a pickled list of items, or `None`, which stops the reader after `on_stop()`
    runs on the loop. `stop()` also stops it, within a second.
    """

    def __init__(self, q, loop, handler, on_stop=None, name: str = "queue-reader", max_messages: int = 256) -> None:
        super().__init__(name=name, daemon=True)
        self.q = q
        self.loop = loop
        self.handler = handler
        self.on_stop = on_stop
        self.max_messages = max_messages
        self.passes = 0
        self.items = 0
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                raw = self.q.get(timeout=1.0)
            except queue.Empty:
                continue
            except Exception as exc:  # noqa: BLE001 - a queue error must not end the reader silently
                print(f"{self.name}: get failed: {exc!r}", flush=True)
                time.sleep(0.1)
                continue
            raws = [raw]
            while len(raws) < self.max_messages:
                try:
                    raws.append(self.q.get(block=False))
                except Exception:  # noqa: BLE001 - queue.Empty, or Dragon's equivalent
                    break
            items, stop = [], False
            for r in raws:
                m = unpack(r)
                if m is None:
                    stop = True
                else:
                    items.extend(m)
            t = time.time()
            self.passes += 1
            self.items += len(items)
            if items:
                self.loop.call_soon_threadsafe(self.handler, items, t)
            if stop:
                if self.on_stop is not None:
                    self.loop.call_soon_threadsafe(self.on_stop)
                return


def service_main(cfg: dict, req_q, reply_qs: list, ctrl_q) -> None:
    """Run the tool service until `None` arrives on `req_q`; report on `ctrl_q`."""
    try:
        asyncio.run(_serve(cfg, req_q, reply_qs, ctrl_q))
    except BaseException:
        ctrl_q.put(("service-failed", traceback.format_exc()[-4000:]))
        raise


async def _serve(cfg: dict, req_q, reply_qs: list, ctrl_q) -> None:
    from rascal.toolservice.mcp_pool import SupervisedMcpPool

    loop = asyncio.get_running_loop()
    messages = [0]

    def out(src: int, items: list) -> None:
        for i in range(0, len(items), CHUNK):
            reply_qs[src].put(pack(items[i : i + CHUNK]))
            messages[0] += 1

    pool = SupervisedMcpPool(cfg["mcp_url"], clients=cfg.get("clients", 8), per_client=cfg.get("per_client", 16))
    await pool.start(wait=1, timeout=cfg.get("connect_timeout", 60.0))
    svc = ToolService(pool, out, call_timeout=cfg.get("call_timeout", 120.0))
    stopped = asyncio.Event()
    reader = QueueReader(req_q, loop, svc.on_requests, on_stop=stopped.set, name="toolservice-requests")
    reader.start()
    t_ready = time.time()
    ctrl_q.put(("service-ready", {"pool": pool.stats()}))
    await stopped.wait()
    await svc.drain()
    m = svc.metrics()
    m["reply_messages"] = messages[0]
    m["reader_passes"] = reader.passes
    m["pool"] = pool.stats()
    m["up_s"] = round(time.time() - t_ready, 1)
    ctrl_q.put(("service-done", m))
    await pool.close(timeout=5.0)

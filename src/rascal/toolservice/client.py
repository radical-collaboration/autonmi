"""The agent process's side of the tool service.

`await client.call(uid, tool, args)` sends a request and returns the tool's result, or raises
`ToolServiceError` with the service's error text. The requests made in one pass of the event loop
go out together. A reader thread blocks on the process's reply queue and hands completions to the
loop. A second call with a uid still in flight shares the first call's answer.
"""

from __future__ import annotations

import asyncio
import time
from array import array

from rascal.telemetry import percentiles
from rascal.toolservice.service import CHUNK, QueueReader, pack


class ToolServiceError(Exception):
    pass


class ToolServiceClient:
    def __init__(self, req_q, reply_q, src: int) -> None:
        self.req_q = req_q
        self.reply_q = reply_q
        self.src = src
        self.pending: dict[str, asyncio.Future] = {}
        self.outbox: list = []
        self._flush_scheduled = False
        self.reader: QueueReader | None = None
        self.sent = 0
        self.answered = 0
        self.errors = 0
        self.messages = 0
        self.total_s = array("d")  # asked to answered, in this process
        self.at_service_s = array("d")  # received by the service to its answer
        self.transport_s = array("d")  # the rest: queues both ways and the loops' delays
        self._asked: dict[str, float] = {}

    def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.reader = QueueReader(self.reply_q, self.loop, self._on_completions, name=f"toolservice-replies-{self.src}")
        self.reader.start()

    def stop(self) -> None:
        if self.reader is not None:
            self.reader.stop()

    async def call(self, uid: str, tool: str, args: dict) -> dict:
        fut = self.pending.get(uid)
        if fut is None:
            fut = self.pending[uid] = self.loop.create_future()
            now = time.time()
            self._asked[uid] = now
            self.outbox.append((uid, tool, args, self.src, now))
            self.sent += 1
            if not self._flush_scheduled:
                self._flush_scheduled = True
                self.loop.call_soon(self._flush)
        return await asyncio.shield(fut)

    def _flush(self) -> None:
        self._flush_scheduled = False
        items, self.outbox = self.outbox, []
        for i in range(0, len(items), CHUNK):
            self.req_q.put(pack(items[i : i + CHUNK]))
            self.messages += 1

    def _on_completions(self, items: list, t: float) -> None:
        for uid, ok, payload, (t_recv, _t_call, t_done) in items:
            fut = self.pending.pop(uid, None)
            asked = self._asked.pop(uid, None)
            if fut is None or fut.done():
                continue
            self.answered += 1
            if asked is not None:
                total = t - asked
                self.total_s.append(total)
                self.at_service_s.append(t_done - t_recv)
                self.transport_s.append(total - (t_done - t_recv))
            if ok:
                fut.set_result(payload)
            else:
                self.errors += 1
                fut.set_exception(ToolServiceError(str(payload)))

    def metrics(self) -> dict:
        return {
            "sent": self.sent,
            "answered": self.answered,
            "errors": self.errors,
            "unanswered": len(self.pending),
            "request_messages": self.messages,
            "total_s": percentiles(self.total_s),
            "at_service_s": percentiles(self.at_service_s),
            "transport_s": percentiles(self.transport_s),
        }

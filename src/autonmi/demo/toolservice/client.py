"""The agent process's side of the tool service: Flowgentic's client, with the time split.

`await client.call(uid, tool, args)` sends a request and returns the tool's result, or raises
Flowgentic's `ToolServiceError`. Each answer's time is split into its time at the service and the
rest (queues both ways and the loops' delays).
"""

from __future__ import annotations

from array import array

from flowgentic.tools.service import ToolServiceClient as FlowgenticClient

from autonmi.demo.telemetry import percentiles


class ToolServiceClient(FlowgenticClient):
    def __init__(self, req_q, reply_q, src: int) -> None:
        super().__init__(req_q, reply_q, src, listener=self._timed)
        self.total_s = array("d")  # asked to answered, in this process
        self.at_service_s = array("d")  # received by the service to its answer
        self.transport_s = array("d")  # the rest
        self.lookups_by_agent: dict[str, list] = {}  # agent -> [calls, seconds]

    def _timed(self, uid: str, total: float, at_service: float) -> None:
        self.total_s.append(total)
        self.at_service_s.append(at_service)
        self.transport_s.append(total - at_service)
        rec = self.lookups_by_agent.setdefault(uid.split("/", 1)[0], [0, 0.0])
        rec[0] += 1
        rec[1] += total

    def metrics(self) -> dict:
        return {
            **self.stats(),
            "total_s": percentiles(self.total_s),
            "at_service_s": percentiles(self.at_service_s),
            "transport_s": percentiles(self.transport_s),
        }

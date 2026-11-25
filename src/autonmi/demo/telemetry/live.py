"""Stream an agent process's telemetry to an OpenTelemetry collector over OTLP, for the live dashboard.

The run's files and `summary.json` are its record, checked once it ends; this stream is for watching
it while it goes, on the dashboard in `live/`. It carries what the components already record through
OpenTelemetry, and nothing of the demo's own:

- Flowgentic's metrics and spans: agents in each state, model requests at each replica, the
  admission wait, tool calls, the event loop. Flowgentic records them through OpenTelemetry's global
  providers, which `configure()` sets for the process;
- RHAPSODY's, from each agent process's session (the simulations): `rhapsody_options()` gives the
  session a reader and a span processor that export to the same collector, with the same resource.

The model servers' own metrics do not pass through here: the stack's Prometheus scrapes them.

Flowgentic 0.6.0 has this as `flowgentic.otlp.configure()`; the demo stays on 0.5.1, which has none,
so this sets the SDK up the same way, with the same defaults (spans sampled per agent, at 0.1; no
exemplars; cumulative metrics every 5 s) and the same resource: `service.namespace` the run,
`service.name` the process's role (`agents`), `service.instance.id` the process (`agents-<i>`; in
a local run, whose agent hosts are threads of one process, `local`). A
dashboard built on these names also reads the framework's processes, which use Flowgentic's.

    telemetry = configure(LiveConfig(endpoint="http://localhost:4318", run="campaign-7"), "agents-0")
    await session.start_telemetry(**telemetry.rhapsody_options())
    ...  # the agents run
    telemetry.shutdown()

Optional, and off unless `autonmi-launch --otlp` asks for it: the demo runs without it. It needs the
OpenTelemetry SDK and its OTLP/HTTP exporter, which are not among the demo's requirements
(`requirements-live.txt`, or the `live` extra), and imports them only when a run streams.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

SAMPLE = 0.1
"""The share of agents whose spans are kept, each with its whole trace."""
INTERVAL_S = 5.0
"""Seconds between metric exports: the dashboard refreshes every 5 s."""
TIMEOUT_S = 10.0
"""Seconds an export waits for the collector, retries included; also what a shutdown waits for each
signal with the collector down."""
QUEUE_SIZE = 8_192
"""Spans each span processor holds for the collector, about 30 MB if it is down; more are dropped."""
MISSING = (
    "streaming to the live dashboard (--otlp) needs the OpenTelemetry SDK and its OTLP/HTTP exporter, "
    "which the demo does not install: pip install -r requirements-live.txt (or '.[live]'), or run without --otlp"
)
NO_COLLECTOR = (
    "streaming to the live dashboard (--otlp) needs the collector's address: give --otlp URL, or set "
    "OTEL_EXPORTER_OTLP_ENDPOINT (`source LIVE/agents.env`, as `live/stack.sh env` prints it)"
)


def require() -> None:
    """Fail at once, with what to install, when the SDK or its exporter is missing. The demo calls it
    only when a run streams, before it starts anything."""
    try:
        import opentelemetry.exporter.otlp.proto.http.metric_exporter
        import opentelemetry.sdk.metrics  # noqa: F401
    except ImportError as exc:
        raise ModuleNotFoundError(f"{MISSING} ({exc})", name=getattr(exc, "name", None)) from exc


@dataclass
class LiveConfig:
    """Where and how a run streams. `headers` carries the collector's token and is never recorded."""

    endpoint: str | None = None  # the collector's OTLP/HTTP base URL; None: OTEL_EXPORTER_OTLP_ENDPOINT
    # as OTEL_EXPORTER_OTLP_HEADERS: "Authorization=Bearer%20<token>"; kept out of the repr and the summary
    headers: str | None = field(default=None, repr=False)
    run: str = ""  # service.namespace: the run's name on the dashboard
    sample: float = SAMPLE
    interval_s: float = INTERVAL_S
    spans: bool = True  # False: metrics only (a stack without a trace store)
    rhapsody: bool = True  # RHAPSODY's telemetry in each agent process: the simulations
    timeout_s: float = TIMEOUT_S

    def __post_init__(self) -> None:
        if not 0 <= self.sample <= 1:
            raise ValueError(f"sample must be between 0 and 1, not {self.sample}")
        if self.interval_s <= 0:
            raise ValueError(f"interval_s must be positive, not {self.interval_s}")

    @classmethod
    def from_env(cls, endpoint: str | None = None, **kwargs: Any) -> LiveConfig:
        """The collector's address and token from OpenTelemetry's environment, as `live/stack.sh env`
        prints it, unless given; `OTEL_TRACES_EXPORTER=none` turns spans off."""
        env = os.environ
        if env.get("OTEL_TRACES_EXPORTER", "").strip().lower() == "none":
            kwargs.setdefault("spans", False)
        return cls(
            endpoint=endpoint or env.get("OTEL_EXPORTER_OTLP_ENDPOINT") or None,
            headers=env.get("OTEL_EXPORTER_OTLP_HEADERS") or None,
            **kwargs,
        )

    def asdict(self) -> dict:
        d = dataclasses.asdict(self)
        d["headers"] = "<set>" if self.headers else None
        return d


class LiveTelemetry:
    """One process's OpenTelemetry SDK, exporting to a collector over OTLP/HTTP."""

    def __init__(self, cfg: LiveConfig, service: str, instance: str) -> None:
        require()
        from opentelemetry.sdk.metrics import AlwaysOffExemplarFilter, MeterProvider
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

        self.cfg = cfg
        self.resource = Resource.create(
            {"service.namespace": cfg.run, "service.name": service, "service.instance.id": instance}
        )
        self._closed = False
        self.meter_provider = MeterProvider(
            resource=self.resource, metric_readers=[self._reader()], exemplar_filter=AlwaysOffExemplarFilter()
        )
        self.tracer_provider = None
        if cfg.spans:
            self.tracer_provider = TracerProvider(
                resource=self.resource, sampler=ParentBased(TraceIdRatioBased(cfg.sample))
            )
            self.tracer_provider.add_span_processor(self._processor())

    def rhapsody_options(self) -> dict[str, Any]:
        """Options for RHAPSODY's `Session.start_telemetry()`: a reader and a span processor of its own,
        exporting with this process's resource. Each call makes new ones; the session shuts them down
        when it closes. Start the agents in a context of their own (`agents_context()`), or they are
        children of RHAPSODY's session span and all keep their spans."""
        options: dict[str, Any] = {"metric_readers": [self._reader()], "resource": self.resource}
        if self.tracer_provider is not None:
            options["span_processors"] = [self._processor()]
        return options

    def shutdown(self) -> None:
        """Export what is left and stop; with the collector down, about `timeout_s` per signal."""
        if self._closed:
            return
        self._closed = True
        self.meter_provider.shutdown(timeout_millis=1_000 * self.cfg.timeout_s)
        if self.tracer_provider is not None:
            self.tracer_provider.shutdown()

    # --- the exporters --------------------------------------------------------------------------

    def _url(self, signal: str) -> str | None:
        if not self.cfg.endpoint:
            return None  # the exporter reads OTEL_EXPORTER_OTLP_ENDPOINT
        return f"{self.cfg.endpoint.rstrip('/')}/v1/{signal}"

    def _headers(self) -> dict[str, str] | None:
        if not self.cfg.headers:
            return None  # the exporter reads OTEL_EXPORTER_OTLP_HEADERS
        from opentelemetry.util.re import parse_env_headers

        return parse_env_headers(self.cfg.headers, liberal=True)

    def _reader(self):
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.sdk.metrics import (
            Counter,
            Histogram,
            ObservableCounter,
            ObservableGauge,
            ObservableUpDownCounter,
            UpDownCounter,
        )
        from opentelemetry.sdk.metrics.export import AggregationTemporality, PeriodicExportingMetricReader

        # Cumulative whatever the environment prefers: an export that fails is dropped, and the next
        # one carries the totals.
        cumulative = dict.fromkeys(
            (Counter, UpDownCounter, Histogram, ObservableCounter, ObservableUpDownCounter, ObservableGauge),
            AggregationTemporality.CUMULATIVE,
        )
        exporter = OTLPMetricExporter(
            endpoint=self._url("metrics"),
            headers=self._headers(),
            timeout=self.cfg.timeout_s,
            preferred_temporality=cumulative,
        )
        return PeriodicExportingMetricReader(exporter, export_interval_millis=1_000 * self.cfg.interval_s)

    def _processor(self):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(endpoint=self._url("traces"), headers=self._headers(), timeout=self.cfg.timeout_s)
        return _BoundedSpanProcessor(exporter, self.cfg.timeout_s)


_lock = threading.Lock()
_current: LiveTelemetry | None = None
_users = 0


def configure(cfg: LiveConfig, instance: str, service: str = "agents") -> LiveTelemetry:
    """Set this process's meter and tracer providers to stream to the collector; return them.

    One SDK per process: a second call in the same process (a local run's agent hosts are threads of
    one process) returns the first one, and `release()` stops it after the last user's call.

    Raises `RuntimeError` when something else set the process's providers first: the SDK keeps the
    first ones, and Flowgentic's telemetry would not reach the collector. So a process streams one
    run: OpenTelemetry sets its providers once, and a call after the last `release()` raises too.
    """
    global _current, _users
    from opentelemetry import metrics, trace

    with _lock:
        if _current is None:
            telemetry = LiveTelemetry(cfg, service, instance)
            metrics.set_meter_provider(telemetry.meter_provider)
            if metrics.get_meter_provider() is not telemetry.meter_provider:
                telemetry.shutdown()
                raise RuntimeError(
                    "a meter provider is set already in this process (a process streams one run): "
                    "the stream would be empty"
                )
            if telemetry.tracer_provider is not None:
                trace.set_tracer_provider(telemetry.tracer_provider)
                if trace.get_tracer_provider() is not telemetry.tracer_provider:
                    telemetry.shutdown()
                    raise RuntimeError("a tracer provider is set already in this process")
            _current = telemetry
        _users += 1
        return _current


def release() -> None:
    """One user of the process's telemetry is done; the last one shuts it down."""
    global _current, _users
    with _lock:
        _users = max(0, _users - 1)
        if _users == 0 and _current is not None:
            telemetry, _current = _current, None  # not handed out again once shut down
            telemetry.shutdown()


class agents_context:
    """A context of its own for the agents, as Flowgentic's live-dashboard page shows: RHAPSODY's
    `start_telemetry()` leaves its session span current, and agents started under it would be its
    children, all kept, in one trace. Here each agent's span is a root, sampled on its own."""

    def __enter__(self) -> None:
        from opentelemetry import context, trace

        self._token = context.attach(trace.set_span_in_context(trace.INVALID_SPAN))

    def __exit__(self, *exc: object) -> None:
        from opentelemetry import context

        context.detach(self._token)


@functools.cache
def _bounded_processor_class():
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

    class Bounded(SpanExporter):
        """Drops each export asked for after the deadline the processor's shutdown sets."""

        def __init__(self, exporter) -> None:
            self.exporter, self.deadline = exporter, math.inf

        def export(self, spans):
            if time.monotonic() >= self.deadline:
                return SpanExportResult.FAILURE
            return self.exporter.export(spans)

        def shutdown(self) -> None:
            self.exporter.shutdown()

        def force_flush(self, timeout_millis: int = 30_000) -> bool:
            return self.exporter.force_flush(timeout_millis)

    class BoundedSpanProcessor(BatchSpanProcessor):
        """A batch processor whose shutdown takes about `bound_s` with the collector down, not one
        export per queued batch (RHAPSODY's session closes it too)."""

        def __init__(self, exporter, bound_s: float) -> None:
            self._bounded, self._bound_s = Bounded(exporter), bound_s
            super().__init__(self._bounded, max_queue_size=QUEUE_SIZE)

        def shutdown(self) -> None:
            self._bounded.deadline = time.monotonic() + self._bound_s
            super().shutdown()

    return BoundedSpanProcessor


def _BoundedSpanProcessor(exporter, bound_s: float):
    return _bounded_processor_class()(exporter, bound_s)

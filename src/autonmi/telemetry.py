"""The process's OpenTelemetry, configured into the run directory: what Flowgentic contributes.

Flowgentic records through the OpenTelemetry API only (agents by state, agent time, the fleet's
calls, requests, retries and tokens, tool durations, loop lag, collector pauses; `invoke_agent`,
`execute_tool` and `chat` spans). The application configures the SDK. `configure` configures it to
write `<run>/otel/metrics.jsonl` and `<run>/otel/spans.jsonl` (or, for a population in a process of
its own, `<run>/otel/<population>/`), with the run and the process as resource attributes, as
Flowgentic's telemetry page shows. The campaign calls it: once in the mini-app's process locally, in
each population's process under Dragon.

`Telemetry` holds the settings. Its defaults are Flowgentic's setup for scale: a tenth of the agents'
traces (`ParentBased(TraceIdRatioBased(0.1))`), no exemplars, metrics every 10 s, a span queue that
holds a burst. A parity run keeps every span (`Telemetry.every_span()`).

RHAPSODY's own telemetry keeps its own providers and writes its checkpoints; nothing here touches it.

`verify_export` and `verify_sampled_export` are the export's verifiers for the run's wfMiniAPI
`MiniApp` (`app.component`), on Flowgentic's own reader, `flowgentic.telemetry.read_export`.
"""

from __future__ import annotations

import logging
import os
import socket
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Telemetry", "configure", "flush", "verify_export", "verify_sampled_export"]

log = logging.getLogger(__name__)

_providers: list = []  # the meter and tracer providers configure() installed, for flush()


@dataclass(frozen=True)
class Telemetry:
    """How a process's OpenTelemetry export is configured (`configure`)."""

    # the share of agents whose traces are kept: 1.0 every span, 0 none (metrics only)
    span_ratio: float = 0.1
    interval_s: float = 10.0  # between metric exports
    span_queue: int = 65_536  # the span processor's queue; the SDK's default, 2,048, drops a burst
    exemplars: bool = False  # the SDK keeps one for every value recorded in a sampled span

    @classmethod
    def every_span(cls, interval_s: float = 1.0) -> Telemetry:
        """Every span, metrics every `interval_s`: for parity runs, which compare spans with calls."""
        return cls(span_ratio=1.0, interval_s=interval_s)

    @property
    def sampled(self) -> bool:
        return 0 < self.span_ratio < 1


def flush() -> None:
    """Export what the providers hold now, e.g. once every agent has ended."""
    for provider in _providers:
        provider.force_flush()


def configure(run_dir: Path, run_id: str, settings: Telemetry | None = None, name: str | None = None):
    """Install a meter provider (and a tracer provider) that write into `run_dir/otel/` (or
    `run_dir/otel/<name>/`); return a function that flushes and shuts them down.

    A process whose OpenTelemetry SDK is already configured keeps it: this warns and returns a
    function that does nothing."""
    from opentelemetry import metrics, trace
    from opentelemetry.sdk.metrics import AlwaysOffExemplarFilter, MeterProvider
    from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

    s = settings or Telemetry()
    if isinstance(metrics.get_meter_provider(), MeterProvider):
        log.warning("OpenTelemetry's SDK is already configured in this process: its export is left as it is")
        return lambda: None
    out = Path(run_dir) / "otel"
    if name:
        out = out / name
    out.mkdir(parents=True, exist_ok=True)
    attributes = {
        "service.name": "autonmi",
        "service.instance.id": f"{socket.gethostname()}/{os.getpid()}",
        "autonmi.run.id": run_id,
    }
    if name:
        attributes["autonmi.population"] = name
    resource = Resource.create(attributes)
    mfile = open(out / "metrics.jsonl", "w", buffering=1)  # noqa: SIM115 - closed by shutdown()
    reader = PeriodicExportingMetricReader(
        ConsoleMetricExporter(out=mfile, formatter=lambda data: data.to_json(indent=None) + "\n"),
        export_interval_millis=int(s.interval_s * 1000),
    )
    mp = MeterProvider(
        resource=resource,
        metric_readers=[reader],
        exemplar_filter=None if s.exemplars else AlwaysOffExemplarFilter(),
    )
    metrics.set_meter_provider(mp)
    tp = sfile = None
    if s.span_ratio > 0:
        sfile = open(out / "spans.jsonl", "w", buffering=1)  # noqa: SIM115 - closed by shutdown()
        sampler = ParentBased(TraceIdRatioBased(s.span_ratio)) if s.sampled else None
        tp = TracerProvider(resource=resource, **({"sampler": sampler} if sampler else {}))
        tp.add_span_processor(
            BatchSpanProcessor(
                ConsoleSpanExporter(out=sfile, formatter=lambda span: span.to_json(indent=None) + "\n"),
                max_queue_size=s.span_queue,
            )
        )
        trace.set_tracer_provider(tp)
    _providers[:] = [mp] + ([tp] if tp is not None else [])

    def shutdown() -> None:
        _providers.clear()
        mp.force_flush()
        mp.shutdown()
        mfile.close()
        if tp is not None:
            tp.force_flush()
            tp.shutdown()
            sfile.close()

    return shutdown


_last: dict = {}  # the last export read, by its files' sizes and times: the verifier's and the checks'


def _read(files):
    """`flowgentic.telemetry.read_export(files)`, read once while its files stay as they are."""
    from flowgentic.telemetry import read_export

    root = Path(files)
    stamp = tuple(
        (str(p), p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted([*root.rglob("metrics.jsonl"), *root.rglob("spans.jsonl")])
    )
    if _last.get("key") != (str(root), stamp):
        _last.update(key=(str(root), stamp), export=read_export(root))
    return _last["export"]


def verify_export(files, *, sampled: bool = False):
    """The OpenTelemetry export's verifier (`flowgentic.telemetry.read_export` and its `check()`):
    Flowgentic's metrics are there, from every process that ran agents, no file was cut short, and
    each fleet's `chat` spans match its calls (with sampled spans, none exceeds them); and the export
    holds the agents. Counts what the checks need: the fleet's calls (failed and sent again
    included), the agents still in flight at the last export, the `chat` spans, and the tokens the
    fleets counted (else the spans')."""
    from wfMiniAPI.telemetry.run import ComponentReport

    try:
        export = _read(files)
    except (OSError, ValueError) as exc:
        return ComponentReport(False, reasons=(f"export unreadable: {exc}",))
    problems = export.check(sampled=sampled)
    if not export.agents:
        problems.append("no flowgentic.agents data points")
    last = export.agents[-1][1] if export.agents else {}
    usage = export.fleet_usage if export.fleet_usage is not None else export.usage
    return ComponentReport(
        not problems,
        reasons=tuple(problems),
        counts={
            "processes": export.processes,
            "exports": export.exports,
            "fleet_calls": export.calls,
            "failed_calls": export.failed_calls,
            "requests": export.requests,
            "retries": export.retries,
            "outages": export.outages,
            "agents_in_flight_at_last_export": sum(v for k, v in last.items() if k != "done"),
            "chat_spans": export.chat_spans,
            "chat_errors": export.failed_chat_spans,
            "spans_sampled": sampled,
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
        },
    )


def verify_sampled_export(files):
    """`verify_export` for an export whose spans were sampled (`Telemetry.sampled`)."""
    return verify_export(files, sampled=True)

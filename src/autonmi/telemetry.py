"""The process's OpenTelemetry, configured into the run directory: what Flowgentic contributes.

Flowgentic records through the OpenTelemetry API only (agents by state, the fleet's calls, requests,
retries and tokens, tool durations, loop lag; `invoke_agent`, `execute_tool` and `chat` spans). The
application configures the SDK. `configure` configures it to write `<run>/otel/metrics.jsonl` and
`<run>/otel/spans.jsonl` (or, for a population in a process of its own, `<run>/otel/<population>/`),
with the run and the process as resource attributes. The campaign calls it: once in the mini-app's
process locally, in each population's process under Dragon.

`Telemetry` holds the settings; its defaults suit runs at scale. RHAPSODY's own telemetry keeps its
own providers and writes its checkpoints; nothing here touches it.

`verify_export` and `verify_sampled_export` are the export's verifiers for the run's wfMiniAPI
`MiniApp` (`app.component`), on Flowgentic's own reader, `flowgentic.telemetry.read_export`.
"""

from __future__ import annotations

import logging
import os
import socket
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flowgentic.telemetry import Export
    from wfMiniAPI.telemetry.run import ComponentReport

__all__ = ["Telemetry", "configure", "flush", "verify_export", "verify_sampled_export"]

log = logging.getLogger(__name__)

_providers: list = []  # the meter and tracer providers configure() installed, for flush()


@dataclass(frozen=True)
class Telemetry:
    """How a process's OpenTelemetry export is configured (`configure`).

    Attributes:
        span_ratio: The share of agents whose traces are kept, as
            `ParentBased(TraceIdRatioBased(span_ratio))`. 1.0: the SDK's default sampler, every
            span unless `OTEL_TRACES_SAMPLER` says otherwise; 0: no tracer provider, metrics only.
        interval_s: Seconds between metric exports.
        span_queue: Spans the span processor's queue holds; the SDK's default, 2,048, drops a
            burst of them.
        exemplars: Whether metrics keep exemplars of the values recorded in sampled spans.
    """

    span_ratio: float = 0.1
    interval_s: float = 10.0
    span_queue: int = 65_536
    exemplars: bool = False

    @classmethod
    def every_span(cls, interval_s: float = 1.0) -> Telemetry:
        """Return settings that keep every span, with metrics every `interval_s` seconds.

        For runs that compare spans with calls.
        """
        return cls(span_ratio=1.0, interval_s=interval_s)

    @property
    def sampled(self) -> bool:
        """Whether only some agents' spans are kept: `span_ratio` strictly between 0 and 1."""
        return 0 < self.span_ratio < 1


def flush() -> None:
    """Export what the providers `configure` installed hold now, e.g. once every agent has ended."""
    for provider in _providers:
        provider.force_flush()


def configure(
    run_dir: str | Path, run_id: str, settings: Telemetry | None = None, name: str | None = None
) -> Callable[[], None]:
    """Install OpenTelemetry's meter and tracer providers for this process, writing into the run directory.

    OpenTelemetry's providers are process-wide and set once per process. The first call installs
    them; while an SDK meter provider is installed, from this function or the application, a later
    call changes nothing: it logs a warning and returns a function that does nothing. So a second
    campaign in the same process exports nothing of its own, even after the first one's shutdown.
    Only the meter provider is checked: with a tracer provider set before, the spans go to that
    one and `spans.jsonl` stays empty.

    Args:
        run_dir: The run directory; the files go into `run_dir/otel/`, truncated if they exist.
        run_id: The `autonmi.run.id` resource attribute.
        settings: The export's settings; None: `Telemetry()`.
        name: A population's name: its files go into `run_dir/otel/<name>/`, and it is the
            `autonmi.population` resource attribute.

    Returns:
        A function that flushes the providers, shuts them down and closes the files.
    """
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
    providers: list[MeterProvider | TracerProvider] = [mp]
    files = [mfile]
    if s.span_ratio > 0:
        sfile = open(out / "spans.jsonl", "w", buffering=1)  # noqa: SIM115 - closed by shutdown()
        # no sampler: the SDK's default, every span unless OTEL_TRACES_SAMPLER says otherwise
        tp = TracerProvider(
            resource=resource, sampler=ParentBased(TraceIdRatioBased(s.span_ratio)) if s.sampled else None
        )
        tp.add_span_processor(
            BatchSpanProcessor(
                ConsoleSpanExporter(out=sfile, formatter=lambda span: span.to_json(indent=None) + "\n"),
                max_queue_size=s.span_queue,
            )
        )
        trace.set_tracer_provider(tp)
        providers.append(tp)
        files.append(sfile)
    _providers[:] = providers

    def shutdown() -> None:
        _providers.clear()
        for provider, file in zip(providers, files, strict=True):
            provider.force_flush()
            provider.shutdown()
            file.close()

    return shutdown


_last: dict = {}  # the last export read, by its files' sizes and times: the verifier's and the checks'


def _read(files: str | Path) -> Export:
    """Return `flowgentic.telemetry.read_export(files)`, read once while its files stay as they are."""
    from flowgentic.telemetry import read_export

    root = Path(files)
    stamp = tuple(
        (str(p), p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted([*root.rglob("metrics.jsonl"), *root.rglob("spans.jsonl")])
    )
    if _last.get("key") != (str(root), stamp):
        _last.update(key=(str(root), stamp), export=read_export(root))
    return _last["export"]


def verify_export(files: str | Path, *, sampled: bool = False) -> ComponentReport:
    """Verify Flowgentic's OpenTelemetry export, as the run's `MiniApp` component `flowgentic`.

    The export is complete when it counted agents and Flowgentic's own check passes
    (`read_export(files).check()`): every directory with export files has a `metrics.jsonl` that
    holds Flowgentic's metrics, no two processes wrote one series, no line was cut short, and each
    fleet's `chat` spans match its calls (with sampled spans, none exceeds them). A process that
    wrote no files is not noticed here. Run reports name this verifier by its import path, so its
    name and signature stay.

    Args:
        files: The export's directory, `<run>/otel`, read with every directory under it.
        sampled: Whether the spans were sampled (`Telemetry.sampled`).

    Returns:
        The component's report. Its counts: `processes`, `exports`, `fleet_calls` (failed and sent
        again included), `failed_calls`, `requests`, `retries`, `outages`,
        `agents_in_flight_at_last_export`, `chat_spans`, `chat_errors`, `spans_sampled`, and
        `input_tokens` and `output_tokens`, the fleets' counts, else the spans'. An export that cannot
        be read is incomplete, with the reason.
    """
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


def verify_sampled_export(files: str | Path) -> ComponentReport:
    """Return `verify_export(files, sampled=True)`, for an export whose spans were sampled."""
    return verify_export(files, sampled=True)

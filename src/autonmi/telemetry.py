"""The process's OpenTelemetry, configured into the run directory: what Flowgentic contributes.

Flowgentic records through the OpenTelemetry API only (agents by state, agent time, the fleet's
admission waits and requests, tool durations, loop lag, collector pauses; `invoke_agent`,
`execute_tool` and `chat` spans). The application configures the SDK. This configures it to write
`<run>/otel/metrics.jsonl` (one export every `interval_s`) and `<run>/otel/spans.jsonl`, with the
run and the process as resource attributes, so `autonmi.assemble` can join them with RHAPSODY's
checkpoints.

RHAPSODY's own telemetry keeps its own providers and writes its checkpoints; nothing here touches it.

`verify_export` is the export's verifier for the run's wfMiniAPI `MiniApp` (`app.component`). It
belongs with Flowgentic, which writes these metrics; it lives here until Flowgentic ships one.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

_providers: list = []  # the meter and tracer providers configure() installed, for flush()


def flush() -> None:
    """Export what the providers hold now, e.g. once every agent has ended."""
    for provider in _providers:
        provider.force_flush()


def configure(run_dir: Path, run_id: str, interval_s: float = 1.0, spans: bool = True):
    """Install a meter provider (and a tracer provider) that write into `run_dir/otel/`; return a
    function that flushes and shuts them down."""
    from opentelemetry import metrics, trace
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

    out = Path(run_dir) / "otel"
    out.mkdir(parents=True, exist_ok=True)
    resource = Resource.create(
        {
            "service.name": "autonmi",
            "service.instance.id": f"{socket.gethostname()}/{os.getpid()}",
            "autonmi.run.id": run_id,
        }
    )
    mfile = open(out / "metrics.jsonl", "a", buffering=1)  # noqa: SIM115 - closed by shutdown()
    reader = PeriodicExportingMetricReader(
        ConsoleMetricExporter(out=mfile, formatter=lambda data: data.to_json(indent=None) + "\n"),
        export_interval_millis=int(interval_s * 1000),
    )
    mp = MeterProvider(resource=resource, metric_readers=[reader])
    metrics.set_meter_provider(mp)
    tp = sfile = None
    if spans:
        sfile = open(out / "spans.jsonl", "a", buffering=1)  # noqa: SIM115 - closed by shutdown()
        tp = TracerProvider(resource=resource)
        tp.add_span_processor(
            BatchSpanProcessor(
                ConsoleSpanExporter(out=sfile, formatter=lambda s: json.dumps(json.loads(s.to_json())) + "\n")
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


def verify_export(files):
    """The OpenTelemetry export's verifier: the metrics file is there and holds Flowgentic's agents
    and fleet requests. Counts what checks need: the fleet's requests, the agents ended."""
    from wfMiniAPI.telemetry.run import ComponentReport

    from autonmi.assemble import metrics_of

    path = Path(files) / "metrics.jsonl"
    if not path.exists():
        return ComponentReport(False, reasons=(f"{path.name} missing",))
    try:
        met = metrics_of(path)
    except (OSError, ValueError, KeyError) as exc:
        return ComponentReport(False, reasons=(f"{path.name} unreadable: {exc}",))
    states, requests = met["agents_by_state"], met["requests"]["count"]
    if not states["t"]:
        return ComponentReport(False, reasons=("no flowgentic.agents data points",))
    if not requests:
        return ComponentReport(False, reasons=("no flowgentic.fleet.request.duration data points",))
    last = states["series"][-1]
    return ComponentReport(
        True,
        counts={
            "exports": len(states["t"]),
            "fleet_requests": requests[-1],
            "agents_in_flight_at_last_export": sum(v for k, v in last.items() if k != "done"),
        },
    )

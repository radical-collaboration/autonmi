"""AUTONMI's framework, piece by piece: the model servers' helpers, the merged telemetry, the checks
across components, and the queue close before a population's process exits.

Skipped where the framework's dependencies are missing (Flowgentic's loop, AsyncFlow, wfMiniAPI), as
in the `unit` CI job on Flowgentic 0.5.1; the `framework` job runs them.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import threading
import time
from types import SimpleNamespace

import pytest


def _missing(*modules: str) -> list[str]:
    out = []
    for m in modules:
        try:
            if importlib.util.find_spec(m) is None:
                out.append(m)
        except ModuleNotFoundError:
            out.append(m)
    return out


def _flowgentic_main() -> list[str]:
    """Flowgentic main (0.6.0's candidate): its fleet has `HTTPTransport`."""
    try:
        from flowgentic.fleet import HTTPTransport  # noqa: F401
    except ImportError:
        return ["flowgentic main (flowgentic.fleet.HTTPTransport)"]
    return []


NEEDS = _missing("flowgentic.loop", "wfMiniAPI.api", "radical.asyncflow") or _flowgentic_main()
pytestmark = pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}")


# --- the model servers ---------------------------------------------------------------------------


def test_read_endpoints(tmp_path):
    from autonmi.models import read_endpoints

    f = tmp_path / "endpoints"
    assert read_endpoints(f) == [] and read_endpoints("") == [] and read_endpoints(tmp_path) == []
    f.write_text("http://a:1\n\n  http://b:2  \n")
    assert read_endpoints(f) == ["http://a:1", "http://b:2"]


def test_model_transports_have_the_demos_settings(tmp_path):
    from autonmi.models import model_transports

    (tmp_path / "endpoints").write_text("http://a:1/\nhttp://b:2\n")
    (tmp_path / "api-key").write_text("secret\n")
    model = {
        "endpoints_file": str(tmp_path / "endpoints"),
        "api_key_file": str(tmp_path / "api-key"),
        "name": "Qwen3-8B",
        "max_tokens": 512,
    }
    a, b = model_transports(model)
    assert (a.base_url, b.base_url) == ("http://a:1/v1", "http://b:2/v1")
    assert a.model == "Qwen3-8B"
    assert a.params == {
        "temperature": 0,
        "max_tokens": 512,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert "secret" not in json.dumps(model)  # the key stays in its file
    with pytest.raises(ValueError):
        model_transports({"endpoints": []})


def test_wait_for_servers(tmp_path):
    from fake_vllm import FakeVllm

    from autonmi.apps.screening.stub import ScreeningStub
    from autonmi.models import wait_for_servers
    from rascal.config import Benchmark

    f = tmp_path / "endpoints"
    with pytest.raises(TimeoutError):  # no file yet
        asyncio.run(wait_for_servers(f, wait_s=0.2, poll_s=0.05))
    with FakeVllm(ScreeningStub(Benchmark(agents=1))) as server:
        f.write_text(server.url + "\n")
        model = asyncio.run(wait_for_servers(f, tmp_path / "api-key", wait_s=5, poll_s=0.05))
    assert model["endpoints"] == [server.url]
    assert model["api_key_file"] == str(tmp_path / "api-key") and "api_key" not in model
    assert model["thinking_off"] == {"enable_thinking": False} and model["max_tokens"] == 512


def test_server_recovery_follows_a_requeued_model_job(tmp_path):
    """A replica is back once its server answers; after a requeue (new ports, a new key) its
    transport is rebuilt from the model job's files."""
    from autonmi.models import ServerRecovery, model_recovery, model_transports

    endpoints, key = tmp_path / "endpoints", tmp_path / "api-key"
    endpoints.write_text("http://a:1\nhttp://b:2\n")
    key.write_text("k1\n")
    model = {"endpoints_file": str(endpoints), "api_key_file": str(key)}
    up: set[str] = set()
    transports = model_transports(model)
    rec = ServerRecovery(model, transports, health=lambda url: url in up)
    assert asyncio.run(rec.check(0)) is None  # not answering yet
    up.add("http://a:1")
    assert asyncio.run(rec.check(0)) is transports[0]  # back in place: the same transport
    endpoints.write_text("http://a:9\n")  # a requeued job, still writing its files
    assert asyncio.run(rec.check(0)) is None
    endpoints.write_text("http://a:9\nhttp://b:8\n")
    key.write_text("k2\n")
    up.add("http://a:9")
    new = asyncio.run(rec.check(0))
    assert new is not transports[0] and new.base_url == "http://a:9/v1"
    assert model_recovery({**model, "outage_s": 0}, transports) is None
    assert model_recovery(model, transports).outage_s == 1800.0  # the demo's


# --- telemetry from many processes ---------------------------------------------------------------


def _export(t: float, states: dict, requests: int) -> dict:
    """One export as OpenTelemetry's console exporter writes it: agents by state, the fleet's requests."""
    ns = int(t * 1e9)
    return {
        "resource_metrics": [
            {
                "scope_metrics": [
                    {
                        "metrics": [
                            {
                                "name": "flowgentic.agents",
                                "data": {
                                    "data_points": [
                                        {"attributes": {"flowgentic.agent.state": s}, "time_unix_nano": ns, "value": v}
                                        for s, v in states.items()
                                    ]
                                },
                            },
                            {
                                "name": "flowgentic.fleet.request.duration",
                                "data": {"data_points": [{"attributes": {}, "time_unix_nano": ns, "count": requests}]},
                            },
                        ]
                    }
                ]
            }
        ]
    }


def _write(path, exports) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in exports))


def test_metrics_of_dir_merges_the_processes(tmp_path):
    from autonmi.assemble import metrics_of_dir

    otel = tmp_path / "otel"
    _write(otel / "metrics.jsonl", [])  # the mini-app's own process: no agents
    _write(otel / "p000" / "metrics.jsonl", [_export(1, {"working": 2}, 3), _export(3, {"working": 0, "done": 2}, 5)])
    _write(otel / "p001" / "metrics.jsonl", [_export(2, {"working": 4}, 1), _export(4, {"done": 4}, 6)])
    m = metrics_of_dir(otel)
    assert m["agents_by_state"]["t"] == [1, 2, 3, 4]
    assert m["agents_by_state"]["series"] == [
        {"working": 2},
        {"working": 6},  # p000's 2 and p001's 4
        {"working": 4, "done": 2},  # p000 now done, p001 still at its last export
        {"working": 0, "done": 6},
    ]
    assert m["requests"]["count"] == [3, 4, 6, 11]
    assert m["exports"] == 4


def test_metrics_of_dir_with_one_process(tmp_path):
    from autonmi.assemble import metrics_of_dir

    _write(tmp_path / "metrics.jsonl", [_export(1, {"working": 1}, 2), _export(2, {"done": 1}, 4)])
    m = metrics_of_dir(tmp_path)
    assert m["requests"]["count"] == [2, 4] and m["exports"] == 2


def test_spans_of_dir_counts_chat_spans_and_tokens(tmp_path):
    from autonmi.assemble import spans_of_dir

    def span(op, tokens_in=0, tokens_out=0, error=False):
        attrs = {"gen_ai.operation.name": op, "gen_ai.usage.input_tokens": tokens_in}
        attrs["gen_ai.usage.output_tokens"] = tokens_out
        return {"attributes": attrs, "status": {"status_code": "ERROR" if error else "UNSET"}}

    _write(tmp_path / "p000" / "spans.jsonl", [span("chat", 100, 5), span("execute_tool"), span("chat", 50, 2)])
    _write(tmp_path / "p001" / "spans.jsonl", [span("chat", 10, 1, error=True), span("invoke_agent")])
    assert spans_of_dir(tmp_path) == {
        "chat_spans": 3,
        "chat_errors": 1,
        "input_tokens": 160,
        "output_tokens": 8,
        "cache_read_input_tokens": 0,
    }


def _vllm(tmp_path, series: dict) -> None:
    (tmp_path / "vllm.json").write_text(json.dumps({"interval_s": 1, "errors": 0, "series": series}))


def test_verify_vllm_sums_the_servers_over_the_run(tmp_path):
    from autonmi.assemble import verify_vllm

    one = {"t": [0, 1, 2], "prompt_tokens_total": [10, 60, 110], "generation_tokens_total": [1, 5, 11]}
    one["request_success_total"] = [2, 4, 6]
    two = {"t": [0, 2], "prompt_tokens_total": [0, 40], "generation_tokens_total": [0, 4]}
    two["request_success_total"] = [None, 3]  # a missed sample is skipped
    _vllm(tmp_path, {"http://a": one, "http://b": two})
    report = verify_vllm(tmp_path)
    assert report.complete
    assert report.counts["prompt_tokens"] == 140 and report.counts["generation_tokens"] == 14
    assert report.counts["requests"] == 4 and report.counts["servers"] == 2


def test_verify_vllm_fails_when_a_server_restarted(tmp_path):
    from autonmi.assemble import verify_vllm

    restarted = {"t": [0, 1], "prompt_tokens_total": [100, 5], "generation_tokens_total": [1, 2]}
    _vllm(tmp_path, {"http://a": restarted, "http://b": {"t": [0]}})
    report = verify_vllm(tmp_path)
    assert not report.complete
    assert any("went down" in r for r in report.reasons) and any("fewer than two" in r for r in report.reasons)
    assert not verify_vllm(tmp_path / "nowhere").complete


def test_checks_across_components():
    from autonmi.assemble import chat_spans_match_the_requests, tokens_match_the_servers

    fg = {"chat_spans": 10, "chat_errors": 0, "fleet_requests": 10.0, "input_tokens": 900, "output_tokens": 30}
    servers = {"prompt_tokens": 900, "generation_tokens": 30, "requests": 10}
    run = SimpleNamespace(components={"flowgentic": {"counts": fg}, "vllm": {"counts": servers}})
    assert chat_spans_match_the_requests(run)[0]
    ok, detail = tokens_match_the_servers(run)
    assert ok and detail["prompt_tokens"] == {"flowgentic": 900, "servers": 900}
    servers["generation_tokens"] = 31
    assert not tokens_match_the_servers(run)[0]
    fg["chat_spans"] = 9  # a span lost on the way to the run's files
    assert not chat_spans_match_the_requests(run)[0]


# --- a population's process ----------------------------------------------------------------------


def test_close_queues_closes_and_does_not_hang():
    from autonmi.population import _close_queues

    class Queue:
        def __init__(self, wait: float = 0.0) -> None:
            self.wait, self.closed = wait, threading.Event()

        def close(self) -> None:
            time.sleep(self.wait)
            self.closed.set()

    fine, stuck = Queue(), Queue(wait=30)
    t = time.monotonic()
    _close_queues((fine, stuck, object()), timeout=0.2)  # one without close() is skipped
    assert time.monotonic() - t < 5
    assert fine.closed.is_set() and not stuck.closed.is_set()

"""AUTONMI's framework, piece by piece: the model servers' helpers and counters, the export's set-up,
the store, the tool service, the MCP servers' helpers, the checks across components, what a campaign
refuses, a population that fails while it starts, and the nudge."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

# --- the model servers ---------------------------------------------------------------------------


def test_read_endpoints(tmp_path):
    from autonmi.models import read_endpoints

    f = tmp_path / "endpoints"
    assert read_endpoints(f) == [] and read_endpoints("") == [] and read_endpoints(tmp_path) == []
    f.write_text("http://a:1\n\n  http://b:2  \n")
    assert read_endpoints(f) == ["http://a:1", "http://b:2"]


def test_model_transports_have_the_settings_defaults(tmp_path):
    from dataclasses import asdict

    from autonmi.models import ModelSettings, _model_transports

    (tmp_path / "endpoints").write_text("http://a:1/\nhttp://b:2\n")
    (tmp_path / "api-key").write_text("secret\n")
    model = ModelSettings(endpoints_file=str(tmp_path / "endpoints"), api_key_file=str(tmp_path / "api-key"))
    a, b = _model_transports(model)
    assert (a.base_url, b.base_url) == ("http://a:1/v1", "http://b:2/v1")
    assert a.model == "Qwen3-8B"
    assert a.params == {
        "temperature": 0,
        "max_tokens": 512,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert "secret" not in json.dumps(asdict(model))  # the key stays in its file
    with pytest.raises(ValueError):
        _model_transports(ModelSettings())


def test_wait_for_servers(tmp_path):
    from fake_vllm import FakeVllm

    from autonmi.conformance.toy import ToolStub
    from autonmi.models import wait_for_servers

    f = tmp_path / "endpoints"
    with pytest.raises(TimeoutError):  # no file yet
        asyncio.run(wait_for_servers(f, wait_s=0.2, poll_s=0.05))
    with FakeVllm(ToolStub()) as server:
        f.write_text(server.url + "\n")
        model = asyncio.run(wait_for_servers(f, tmp_path / "api-key", wait_s=5, poll_s=0.05))
    assert model.endpoints == (server.url,) and model.poll_s == 0.05
    assert model.api_key_file == str(tmp_path / "api-key")
    assert model.thinking_off == {"enable_thinking": False} and model.max_tokens == 512
    with pytest.raises(TypeError):
        asyncio.run(wait_for_servers(f, wait_s=0, temperature=1))  # not a ModelSettings field


def test_settings_without_thinking_off_or_a_key_send_neither(tmp_path):
    from autonmi.models import ModelSettings, _model_transports, api_key

    model = ModelSettings(endpoints=("http://a:1",), thinking_off={})
    (transport,) = _model_transports(model)
    assert transport.params == {"temperature": 0, "max_tokens": 512} and api_key(model) is None
    (tmp_path / "api-key").write_text("\n")
    assert api_key(ModelSettings(api_key_file=str(tmp_path / "api-key"))) is None


def test_server_recovery_follows_a_requeued_model_job(tmp_path):
    """A replica is back once its server answers; after a requeue (new ports, a new key) its
    transport is rebuilt from the model job's files."""
    from dataclasses import replace

    from autonmi.models import ModelSettings, _model_recovery, _model_transports, _ServerRecovery

    endpoints, key = tmp_path / "endpoints", tmp_path / "api-key"
    endpoints.write_text("http://a:1\nhttp://b:2\n")
    key.write_text("k1\n")
    model = ModelSettings(endpoints_file=str(endpoints), api_key_file=str(key))
    up: set[str] = set()
    transports = _model_transports(model)
    rec = _ServerRecovery(model, transports, health=lambda url: url in up)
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
    assert _model_recovery(replace(model, outage_s=0), transports) is None
    assert _model_recovery(model, transports).outage_s == 1800.0


@contextmanager
def _refused_port() -> Iterator[int]:
    """A port on 127.0.0.1 held bound and never listening: connections to it are refused."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        yield s.getsockname()[1]


# --- the model servers' counters ------------------------------------------------------------------


def test_parse_sums_vllm_s_metrics_over_their_labels():
    from autonmi.vllm import parse

    text = "\n".join(
        [
            "# HELP vllm:prompt_tokens_total Prompt tokens.",
            'vllm:prompt_tokens_total{engine="0"} 10.0',
            'vllm:prompt_tokens_total{engine="1"} 5.0',
            'vllm:kv_cache_usage_perc{engine="0"} 0.25',
            'vllm:request_prefill_kv_computed_tokens_bucket{le="1"} 3.0',
            "vllm:request_prefill_kv_computed_tokens_sum 7.0",
            "vllm:request_success_created 1700000000.0",
            'vllm:cache_config_info{block_size="16",enable_prefix_caching="True"} 1.0',
            "vllm:num_requests_running not-a-number",
            "process_cpu_seconds_total 3.0",
        ]
    )
    values, info = parse(text)
    assert values == {
        "prompt_tokens_total": 15.0,
        "kv_cache_usage_perc": 0.25,
        "request_prefill_kv_computed_tokens_sum": 7.0,
    }
    assert info == {"block_size": "16", "enable_prefix_caching": "True"}


def test_the_sampler_keeps_a_series_per_server_and_counts_a_missed_sample():
    from fake_vllm import FakeVllm

    from autonmi.conformance.toy import ToolStub
    from autonmi.vllm import VllmSampler

    with _refused_port() as port, FakeVllm(ToolStub()) as server:
        gone = f"http://127.0.0.1:{port}"
        sampler = VllmSampler([server.url, gone], "EMPTY", interval=60)
        sampler.start()
        end = time.monotonic() + 10
        while not sampler.series[server.url]["t"] and time.monotonic() < end:
            time.sleep(0.01)
        sampler.stop()  # and its last sample
    raw = sampler.raw()
    assert set(raw) == {"interval_s", "errors", "cache_info", "series"} and raw["interval_s"] == 60
    up, down = raw["series"][server.url], raw["series"][gone]
    assert len(up["t"]) == 2 and all(len(v) == 2 for v in up.values())
    assert up["prompt_tokens_total"] == [0.0, 0.0] and up["request_prefill_kv_computed_tokens_sum"] == [None, None]
    assert down["t"] == [] and raw["errors"] == 2


# --- the export's set-up --------------------------------------------------------------------------

_CONFIGURE_TWICE = """
import sys
from pathlib import Path
from opentelemetry import metrics
from autonmi.telemetry import Telemetry, configure

run = Path(sys.argv[1])
shutdown = configure(run, "r1", Telemetry(span_ratio=0, interval_s=60), name="p000")
metrics.get_meter("units").create_counter("units.calls").add(1)
shutdown()
configure(run / "second", "r2")()
"""


def test_configure_sets_the_process_s_providers_once(tmp_path):
    """In a process of its own, as OpenTelemetry's providers are the process's: the second call,
    after the first one's shutdown, writes nothing and warns."""
    out = subprocess.run(
        [sys.executable, "-c", _CONFIGURE_TWICE, str(tmp_path)], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    otel = tmp_path / "otel" / "p000"
    assert [p.name for p in otel.iterdir()] == ["metrics.jsonl"]  # span_ratio 0: no spans
    metrics = (otel / "metrics.jsonl").read_text()
    assert (
        "units.calls" in metrics and '"autonmi.run.id": "r1"' in metrics and '"autonmi.population": "p000"' in metrics
    )
    assert not (tmp_path / "second").exists() and "already configured" in out.stderr


# --- the store -----------------------------------------------------------------------------------


def test_a_process_has_one_store_per_spec_until_it_forgets_it():
    from autonmi.store import forget_store, open_store

    spec = "memory:units"
    store = open_store(spec)
    try:
        assert open_store(spec) is store
        store.put("k", 1)
        store.delete("missing")  # not an error
        with pytest.raises(KeyError):
            store.get("missing")
    finally:
        forget_store(spec)
    assert not open_store(spec).contains("k")
    forget_store(spec)
    forget_store("memory:never-opened")
    with pytest.raises(ValueError, match="unknown store spec"):
        open_store("disk:/tmp/x")


def test_awaited_keeps_the_store_s_calls_off_the_event_loop_and_its_threads_close():
    from flowgentic.store import MemoryStore

    from autonmi.store import _close_threads, awaited

    class Slow:
        """A store whose calls wait, without async calls: they go to AUTONMI's own threads."""

        def __init__(self):
            self.d = {}

        def put(self, key, value):
            self.d[key] = value

        def get(self, key, default=None):
            threads.add(threading.current_thread().name)
            time.sleep(0.3)
            return self.d.get(key, default)

    class Async(MemoryStore):
        """A store with async calls, as Flowgentic's RadexStore has: they are awaited."""

        async def aput(self, key, value):
            awaited_calls.append(key)
            self.put(key, value)

    threads: set[str] = set()
    awaited_calls: list[str] = []

    async def main():
        slow, quick = Slow(), Async()
        slow.put("k", 1)
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.01)

        ticker = asyncio.create_task(tick())
        assert await awaited(slow, "get", "k") == 1  # the loop runs on meanwhile
        ticker.cancel()
        await awaited(quick, "put", "a", 2)
        assert quick.get("a") == 2 and awaited_calls == ["a"]
        memory = MemoryStore()
        await awaited(memory, "put", "m", 3)  # on the loop: a MemoryStore never waits
        assert await awaited(memory, "get", "m") == 3
        return ticks

    assert asyncio.run(main()) >= 10
    assert threads and all(name.startswith("autonmi-store") for name in threads)  # not the loop's executor
    _close_threads()  # as a campaign does when it closes: its threads end
    for t in threading.enumerate():
        if t.name.startswith("autonmi-store"):
            t.join(timeout=5)
    assert not [t for t in threading.enumerate() if t.name.startswith("autonmi-store")]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no os.fork on this platform")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
@pytest.mark.timeout(60)
def test_awaited_in_a_forked_child_makes_its_own_threads():
    """A child forked after the parent used the store threads, as by a `ProcessPoolExecutor` that
    forks, gets their pool without its threads: a call given to it would never run. The child's call
    completes; it gets 5 s, and the child 30 s, before it counts as hung."""
    from autonmi.store import _close_threads, awaited

    class Sync:
        """Neither a `MemoryStore` nor with async calls: `awaited` runs its calls on the threads."""

        def get(self, key, default=None):
            return 7

    store = Sync()
    assert asyncio.run(awaited(store, "get", "k")) == 7  # the parent's pool, with its threads
    pid = os.fork()
    if pid == 0:  # the child: exit at once, past pytest
        try:
            ok = asyncio.run(asyncio.wait_for(awaited(store, "get", "k"), 5)) == 7
            os._exit(0 if ok else 1)
        except BaseException:  # noqa: BLE001 - the child reports by its exit status, whatever happened
            os._exit(2)
    try:
        deadline = time.monotonic() + 30
        while (ended := os.waitpid(pid, os.WNOHANG))[0] == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        if ended[0] == 0:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
            pytest.fail("the forked child hung")
        assert os.waitstatus_to_exitcode(ended[1]) == 0, "the child's call did not complete within 5 s"
    finally:
        _close_threads()


# --- the tool service ----------------------------------------------------------------------------


@pytest.mark.parametrize("why", ["no mcp_urls", "no MCP server"])
def test_a_tool_service_that_cannot_start_says_so_on_the_control_queue(why):
    """Without `mcp_urls`, or with no MCP server to connect to; the second also tells the agent
    processes that it stopped."""
    import queue

    from flowgentic.tools.mcp import McpUnavailable

    from autonmi._toolservice import pack, service_main

    control, replies = queue.Queue(), queue.Queue()
    with _refused_port() as port:
        url = f"http://127.0.0.1:{port}/mcp"
        if why == "no mcp_urls":
            cfg, error = {"mcp_url": url}, KeyError
        else:
            cfg, error = {"mcp_urls": [url], "connect_timeout": 1}, McpUnavailable
        with pytest.raises(error):
            service_main(cfg, queue.Queue(), [replies], control)
    kind, text = control.get_nowait()
    assert kind == "service-failed" and "Traceback" in text and len(text) <= 4000
    assert control.empty()
    if why == "no MCP server":
        assert replies.get_nowait() == pack(None)


# --- the MCP servers' helpers --------------------------------------------------------------------

_IGNORES_TERM = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(flush=True); time.sleep(60)"


def test_stop_servers_kills_a_server_that_ignores_terminate():
    from autonmi.mcp import free_ports, stop_servers, wait_port

    assert len(set(free_ports(3))) == 3
    with _refused_port() as port, pytest.raises(TimeoutError):
        wait_port(port, 0.3)
    proc = subprocess.Popen([sys.executable, "-c", _IGNORES_TERM], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    proc.stdout.readline()  # its handler is set
    stop_servers([proc], timeout=0.5)
    assert proc.wait(10) == -9


# --- the checks across components ----------------------------------------------------------------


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


def test_verify_vllm_fails_when_a_server_was_not_sampled(tmp_path):
    from autonmi.assemble import verify_vllm

    one = {"t": [0, 1], "prompt_tokens_total": [0, 5], "generation_tokens_total": [0, 2]}
    _vllm(tmp_path, {"http://a": one, "http://b": {"t": [0]}})
    report = verify_vllm(tmp_path)
    assert not report.complete and any("fewer than two" in r for r in report.reasons)
    assert not verify_vllm(tmp_path / "nowhere").complete


@pytest.mark.parametrize("why", ["restarted", "moved"])
def test_counters_that_miss_part_of_the_run_are_not_compared(tmp_path, why):
    """A server restarted (its counters went down), or the model job requeued on new endpoints that
    the sampler did not follow: outages the fleet waits out, so the run does not fail on the tokens."""
    from autonmi.assemble import tokens_match_the_servers, verify_vllm

    a = {"t": [0, 1], "prompt_tokens_total": [100, 5 if why == "restarted" else 150], "generation_tokens_total": [1, 2]}
    raw = {"interval_s": 1, "errors": 0, "series": {"http://a": a}}
    if why == "moved":
        raw["endpoints_at_end"] = ["http://c"]
    (tmp_path / "vllm.json").write_text(json.dumps(raw))
    report = verify_vllm(tmp_path)
    assert report.complete and report.counts["comparable"] is False
    assert ("went down" if why == "restarted" else "moved to http://c") in report.counts["not_comparable"][0]
    run = SimpleNamespace(components={"vllm": {"counts": report.counts}})
    ok, detail = tokens_match_the_servers(run)
    assert ok and detail["compared"] is False


def test_fleet_calls_count_a_call_once_however_many_requests_it_took():
    from autonmi.assemble import fleet_calls_match

    fg = {"fleet_calls": 225, "failed_calls": 3, "requests": 228, "retries": 3}
    run = SimpleNamespace(components={"flowgentic": {"counts": fg}, "application": {"counts": {"model_calls": 222}}})
    ok, detail = fleet_calls_match(run)
    assert ok and detail["otel"] == 222  # the rows count successful calls
    fg["failed_calls"] = 0
    assert not fleet_calls_match(run)[0]


def test_simulations_count_every_task_a_population_completed():
    """A population's engine runs only its agents' task tools, whatever their functions' names."""
    from autonmi.assemble import simulations_match

    parts = {"p000": {"completed_by_executable": {"simulate_md": 4, "analyse": 2}}, "p001": {}}
    app = {"p000": 6, "p001": 0}
    run = SimpleNamespace(parts=parts, components={"application": {"counts": {"simulations": app}}})
    assert simulations_match(run)[0]
    app["p000"] = 4
    assert not simulations_match(run)[0]


# --- what a campaign refuses ---------------------------------------------------------------------


def _toy():
    from autonmi.conformance.toy import Toy

    return Toy(4)


def test_a_campaign_refuses_a_used_run_directory(tmp_path):
    from autonmi import Campaign, CampaignConfig

    (tmp_path / "b" / "populations").mkdir(parents=True)
    with pytest.raises(ValueError, match="already holds a run"):
        Campaign(None, _toy(), CampaignConfig(run_dir=str(tmp_path / "b"), runtime="dragon"))


class _App:
    """What the campaign registers with the run's MiniApp."""

    def __init__(self) -> None:
        self.components, self.checks = {}, []

    def parameters(self, values) -> None:
        pass

    def component(self, name, files, *, verify) -> None:
        self.components[name] = verify

    def check(self, name, *, verify=None, ok=None, detail=None) -> None:
        self.checks.append(name)


def test_a_run_without_flowgentic_s_export_does_not_check_one(tmp_path):
    """Under Dragon with `telemetry=None` the populations export nothing: the run registers neither
    the export nor the checks that read it. With an export, both."""
    from autonmi import Campaign, CampaignConfig
    from autonmi.telemetry import Telemetry

    app = _App()
    cfg = CampaignConfig(run_dir=str(tmp_path / "a"), runtime="dragon", telemetry=None)
    Campaign(None, _toy(), cfg, app=app)._register_with_the_run([])
    assert "flowgentic" not in app.components and "fleet_calls_match_the_rows" not in app.checks
    assert "application" in app.components and "simulation_tasks_match_the_application" in app.checks
    app = _App()
    cfg = CampaignConfig(run_dir=str(tmp_path / "b"), runtime="dragon", telemetry=Telemetry())
    Campaign(None, _toy(), cfg, app=app)._register_with_the_run([])
    assert app.components["flowgentic"] == "autonmi.telemetry:verify_sampled_export"
    assert "fleet_calls_match_the_rows" in app.checks


def test_under_dragon_a_campaign_sizes_its_store(tmp_path):
    """The store's managers per node and their memory; across nodes, see test_nodes.py."""
    from autonmi import Campaign, CampaignConfig

    cfg = CampaignConfig(run_dir=str(tmp_path), runtime="dragon", store_managers=8, store_manager_gib=1.5)
    campaign = Campaign(None, _toy(), cfg)
    assert (campaign.runtime.managers, campaign.runtime.manager_gib) == (8, 1.5)
    assert campaign.store_spec.startswith("memory:")  # until start_services starts RaDEX


def test_under_dragon_a_campaign_gives_its_store_the_timeout(tmp_path, monkeypatch):
    """`store_timeout_s` reaches RHAPSODY's `DragonDataBackend` as the DDict's `timeout`; its default is
    `STORE_TIMEOUT_S`, and None is no limit. Outside Dragon: the backend is a stand-in, and the
    runtime's nodes are given."""
    import rhapsody.backends.data.dragon as data

    from autonmi import Campaign, CampaignConfig
    from autonmi._runtime import STORE_TIMEOUT_S

    made: list[dict] = []

    class FakeData:
        endpoints = (SimpleNamespace(serialize=lambda: "descriptor"),)

        def __init__(self, **kwargs) -> None:
            made.append(kwargs)

        async def start(self) -> None:
            pass

    monkeypatch.setattr(data, "DragonDataBackend", FakeData)
    for i, timeout in enumerate([7.5, None]):
        cfg = CampaignConfig(run_dir=str(tmp_path / str(i)), runtime="dragon", store_timeout_s=timeout)
        campaign = Campaign(None, _toy(), cfg)
        campaign.runtime._nodes = ["n0", "n1"]
        assert asyncio.run(campaign.runtime.start_store()) == "radex:descriptor"
        assert made[-1]["timeout"] == timeout and made[-1]["managers_per_node"] == 4
    assert CampaignConfig(run_dir="x").store_timeout_s == STORE_TIMEOUT_S == 10.0
    campaign = Campaign(None, _toy(), CampaignConfig(run_dir=str(tmp_path / "d"), runtime="dragon"))
    assert campaign.runtime.timeout_s == STORE_TIMEOUT_S


@pytest.mark.parametrize("timeout", [0, -1.0, float("nan"), float("inf"), True, "10"])
def test_under_dragon_a_campaign_refuses_a_store_timeout_that_is_not_a_positive_number(tmp_path, timeout):
    from autonmi import Campaign, CampaignConfig

    cfg = CampaignConfig(run_dir=str(tmp_path), runtime="dragon", store_timeout_s=timeout)
    with pytest.raises(ValueError, match="store_timeout_s must be None or a positive number"):
        Campaign(None, _toy(), cfg)


def test_a_store_start_that_times_out_says_so(monkeypatch, caplog):
    """Dragon bounds the store's start with its timeout: a start that fails on a timeout, which DDict
    and RHAPSODY wrap, raises `TimeoutError` naming `store_timeout_s`; one that fails otherwise, even
    after the timeout, raises its own error; one that takes more than half of it is logged as a
    warning."""
    import rhapsody.backends.data.dragon as data
    from rhapsody.backends.data.base import DataBackendStartupError

    from autonmi._runtime import DragonRuntime

    class DragonFLITimeoutError(Exception):
        """Named as Dragon's, which the start's error has as its root."""

    class FakeData:
        endpoints = (SimpleNamespace(serialize=lambda: "descriptor"),)
        wait_s, root = 0.0, None

        def __init__(self, **kwargs) -> None:
            pass

        async def start(self) -> None:
            await asyncio.sleep(self.wait_s)
            if self.root is not None:  # as DDict and RHAPSODY wrap Dragon's error: a context, then a cause
                ddict = RuntimeError("There is an exception __setstate__ of ddict.")
                ddict.__context__ = self.root("Time out while receiving bytes.")
                raise DataBackendStartupError("DragonDataBackend failed to construct DDict: ...") from ddict

    monkeypatch.setattr(data, "DragonDataBackend", FakeData)

    def start(wait_s: float, root: type[Exception] | None) -> str:
        FakeData.wait_s, FakeData.root = wait_s, root
        rt = DragonRuntime(timeout_s=0.2)
        rt._nodes = ["n0"]
        return asyncio.run(rt.start_store())

    for root in (DragonFLITimeoutError, TimeoutError):
        with pytest.raises(TimeoutError, match=r"did not start within store_timeout_s \(0.2 s\)") as err:
            start(0.0, root)
        assert isinstance(err.value.__cause__, DataBackendStartupError)
    with pytest.raises(DataBackendStartupError):
        start(0.25, ValueError)  # past the timeout, but not a timeout
    with caplog.at_level("INFO", logger="autonmi._runtime"):
        assert start(0.0, None) == "radex:descriptor"
        assert start(0.15, None) == "radex:descriptor"
    levels = [(r.levelname, "more than half of store_timeout_s" in r.getMessage()) for r in caplog.records]
    assert levels == [("INFO", False), ("WARNING", True)]


# --- a population's process ----------------------------------------------------------------------


class _Queue:
    """A stand-in for a Dragon queue handed to a population's process: it records its close."""

    def __init__(self) -> None:
        import queue

        self.q, self.closed = queue.Queue(), False

    def get(self, *args, **kwargs):
        return self.q.get(*args, **kwargs)

    def put(self, *args, **kwargs):
        return self.q.put(*args, **kwargs)

    def close(self) -> None:
        self.closed = True


def test_a_population_that_fails_while_it_starts_still_closes_its_queues(tmp_path):
    """Its process must be able to exit: whatever fails in its setup, the queues it was handed close."""
    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import forget_store, open_store

    requests, replies = _Queue(), _Queue()
    spec = "memory:fails-while-it-starts"
    try:
        with pytest.raises(ValueError, match="unknown population backend"):
            asyncio.run(
                run_population(
                    _toy(),
                    0,
                    list(_toy().agents()),
                    tmp_path,
                    PopulationConfig(backend="nowhere"),
                    open_store(spec),
                    spec,
                    service=(requests, replies, 0),
                )
            )
    finally:
        forget_store(spec)
    assert requests.closed and replies.closed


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


# --- the nudge -----------------------------------------------------------------------------------


class _Forgetful:
    """A model that ends some agents without calling `report`: even agents the first time (they
    report once nudged), and a2 always (it ignores the nudge too)."""

    model = "forgetful"

    async def complete(self, messages, tools=None, **kwargs):
        from flowgentic.fleet import Reply, ToolCall, Usage
        from flowgentic.host import current_agent

        agent = current_agent()
        usage = Usage(prompt_tokens=10, completion_tokens=2)
        if any(m.get("role") == "tool" for m in messages):
            return Reply(content="DONE", usage=usage)
        nudged = messages[-1].get("role") == "user" and messages[-1].get("content") == "Report now."
        if agent == "a2" or (int(agent[1:]) % 2 == 0 and not nudged):
            return Reply(content="I think I am done.", usage=usage)  # no tool call: the agent ends
        return Reply(content="", tool_calls=(ToolCall(id="c1", name="report", args={}),), usage=usage)


class _Reports:
    """A tool-calling application whose agents only report, and are nudged once if they don't."""

    name = "reports"

    def __init__(self, nudge: bool = True) -> None:
        self.nudge, self.reported, self.nudges = nudge, set(), {}
        self.knobs: dict = {}

    def agents(self):
        from autonmi.agent import AgentSpec

        return [AgentSpec(f"a{i}", "Report.") for i in range(4)]

    def services(self, run_dir, servers=1):
        return [], []

    def stub(self, replica):
        return _Forgetful()

    def build(self, pop):
        from flowgentic.host import current_agent

        from autonmi.agent import ToolAgent

        async def report() -> str:
            """Report the result."""
            self.reported.add(current_agent())
            return "saved"

        def nudge(agent_id: str):
            if agent_id in self.reported:
                return None
            self.nudges[agent_id] = self.nudges.get(agent_id, 0) + 1
            return "Report now."

        return ToolAgent(system_prompt="Report.", tools=[report], nudge=nudge if self.nudge else None)

    def rows(self, pop):
        return [
            {"agent_id": a, "finished": a in self.reported, "simulations": 0, "nudges": self.nudges.get(a, 0)}
            for a in pop.agent_ids
        ]

    def verify(self, rows, store):
        return []


def _rows(result) -> dict:
    return {r["agent_id"]: r for r in result.rows}


def test_an_agent_that_ends_without_its_result_is_nudged_once(population):
    rows = _rows(population(_Reports(nudge=True), workers=2))
    assert {a: r["finished"] for a, r in rows.items()} == {"a0": True, "a1": True, "a2": False, "a3": True}
    assert {a: r["nudges"] for a, r in rows.items()} == {"a0": 1, "a1": 0, "a2": 1, "a3": 0}  # once at most
    assert {a: r["model_calls"] for a, r in rows.items()} == {"a0": 3, "a1": 2, "a2": 2, "a3": 2}
    assert all(r["status"] == "done" for r in rows.values())


def test_a_nudge_awaits_a_slow_store_off_the_event_loop(tmp_path):
    """The nudge puts the agent's state, and the put waits as for a slow node's manager
    (`loop_watch`): the population's event loop runs on meanwhile. Flowgentic 0.7.0's `LoopRunner`
    then reads the state back on the loop itself, so only the puts wait here."""
    from loop_watch import Ticks, WaitingStore, run_watched

    ticks = Ticks()
    store = WaitingStore(ticks, waits=("put",))
    rows = _rows(run_watched(_Reports(nudge=True), store, ticks, tmp_path, workers=2))
    assert {a: r["nudges"] for a, r in rows.items()} == {"a0": 1, "a1": 0, "a2": 1, "a3": 0}
    assert {a: r["finished"] for a, r in rows.items()} == {"a0": True, "a1": True, "a2": False, "a3": True}
    assert [name for name, _ in store.seen] == ["put", "put"]
    assert all(seen >= 3 for _, seen in store.seen), store.seen  # the loop ticked while each put waited


def test_without_a_nudge_such_an_agent_ends_as_it_did(population):
    rows = _rows(population(_Reports(nudge=False), workers=2))
    assert {a: r["finished"] for a, r in rows.items()} == {"a0": False, "a1": True, "a2": False, "a3": True}
    assert all(r["model_calls"] == 1 for a, r in rows.items() if a in ("a0", "a2"))


def _double(x: float) -> dict:
    return {"x": x, "y": 2 * x}


class _SameIds:
    """A model that numbers its tool calls per reply, `c1` every time: it doubles 1, ends without
    reporting, and once nudged doubles 5 under the same id, then reports."""

    model = "same-ids"

    def __init__(self) -> None:
        self.read: list[str] = []  # the tool results it read after the nudge

    async def complete(self, messages, tools=None, **kwargs):
        from flowgentic.fleet import Reply, ToolCall, Usage

        usage = Usage(prompt_tokens=10, completion_tokens=2)
        at = next(
            (i for i, m in enumerate(messages) if m.get("role") == "user" and m["content"] == "Report now."), None
        )
        after = [m for m in messages[(at or 0) + 1 :] if m.get("role") == "tool"] if at is not None else None
        if at is None:
            if not any(m.get("role") == "tool" for m in messages):
                return Reply(content="", tool_calls=(ToolCall(id="c1", name="double", args={"x": 1}),), usage=usage)
            return Reply(content="I am done.", usage=usage)  # ends without reporting
        if not after:
            return Reply(content="", tool_calls=(ToolCall(id="c1", name="double", args={"x": 5}),), usage=usage)
        if len(after) == 1:
            self.read.append(after[0]["content"])
            return Reply(content="", tool_calls=(ToolCall(id="c1", name="report", args={}),), usage=usage)
        return Reply(content="DONE", usage=usage)


class _Doubles(_Reports):
    def __init__(self, max_model_calls: int) -> None:
        super().__init__(nudge=True)
        self.max_model_calls, self.model = max_model_calls, _SameIds()

    def agents(self):
        from autonmi.agent import AgentSpec

        return [AgentSpec("a0", "Double, then report.")]

    def stub(self, replica):
        return self.model

    def build(self, pop):
        from flowgentic.tools import task_tool
        from pydantic import BaseModel

        class Args(BaseModel):
            x: float

        agent = super().build(pop)
        agent.tools = [task_tool(_double, name="double", args_schema=Args, suspend=False), *agent.tools]
        agent.max_model_calls = self.max_model_calls
        return agent


def _doubles(tmp_path, max_model_calls: int, **settings):
    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import forget_store, open_store

    app = _Doubles(max_model_calls)
    spec = f"memory:doubles-{max_model_calls}"
    store = open_store(spec)
    try:
        result = asyncio.run(
            run_population(
                app,
                0,
                app.agents(),
                tmp_path,
                PopulationConfig(workers=2, stagger_interval_s=0.0, **settings),
                store,
                spec,
            )
        )
        result.stats["left"] = store.get("loop/p000/a0", None)  # the agent's saved state, if any
    finally:
        forget_store(spec)
    return app, result


def test_a_nudged_agent_goes_on_where_it_ended(tmp_path):
    """Its tool calls after the nudge are new calls, though the model gives the same ids at the same
    turn of the conversation; and nothing of it is left in the store."""
    app, result = _doubles(tmp_path, max_model_calls=10)
    row = result.rows[0]
    assert row["status"] == "done" and row["finished"] and row["model_calls"] == 5, row
    assert json.loads(app.model.read[0]) == {"x": 5.0, "y": 10.0}  # not the first call's {"x": 1, "y": 2}
    assert result.stats["tasks"]["submitted"] == 2 and result.stats["tasks"]["repeats"] == 0
    assert result.stats["left"] is None


def test_a_nudged_agent_keeps_its_model_call_limit(tmp_path):
    """The limit counts over the agent's whole run, the calls before its nudge included."""
    _, result = _doubles(tmp_path, max_model_calls=3)
    row = result.rows[0]
    assert row["status"] == "failed" and "ModelCallLimitExceeded" in row["error"] and row["model_calls"] == 3, row


def _conversations(run_dir) -> dict:
    lines = (run_dir / "app" / "conversations-p000.jsonl").read_text().splitlines()
    return {r["agent_id"]: r for r in map(json.loads, lines)}


def test_the_conversation_of_an_agent_that_fails_is_written(tmp_path):
    """The agent reaches its limit of model calls: its record holds its messages up to the last
    model's reply, the nudge among them."""
    _doubles(tmp_path, max_model_calls=3, conversations=True)
    record = _conversations(tmp_path)["a0"]
    assert record["status"] == "failed" and "ModelCallLimitExceeded" in record["error"] and not record["finished"]
    roles = [m["role"] for m in record["messages"]]
    assert roles[:5] == ["user", "assistant", "tool", "assistant", "user"], roles
    assert record["messages"][3]["content"] == "I am done." and record["messages"][4]["content"] == "Report now."
    assert record["messages"][5]["tool_calls"][0]["function"]["name"] == "double"


def test_the_conversation_of_an_agent_that_ends_without_its_result_is_written(population, tmp_path):
    """Of the four agents, `a2` ends done and unfinished, nudged once: only it has a record."""
    rows = _rows(population(_Reports(nudge=True), workers=2, conversations=True))
    records = _conversations(tmp_path)
    assert list(records) == [a for a, r in rows.items() if not r["finished"]] == ["a2"]
    record = records["a2"]
    assert record["status"] == "done" and record["error"] is None
    assert [m["role"] for m in record["messages"]] == ["user", "assistant", "user", "assistant"]
    assert record["messages"][2]["content"] == "Report now."


def test_no_conversation_is_written_unless_asked(tmp_path):
    _doubles(tmp_path, max_model_calls=3)
    assert not (tmp_path / "app" / "conversations-p000.jsonl").exists()


def test_runs_served_for_calls_keep_no_conversation():
    """The runs a population serves for calls share its runner, under ids `<agent>@<uuid>`: only the
    population's own agents have their messages kept (the calls tests run it in a campaign)."""
    from autonmi.population import _Conversations

    conversations = _Conversations(lambda agent_id, messages: {"seed": len(messages)}, ["a0"])
    ours, served = [{"role": "user", "content": "go"}], [{"role": "user", "content": "a call"}] * 2
    assert conversations.model_kwargs("a0", ours) == {"seed": 1}
    assert conversations.model_kwargs("a0@" + "0" * 32, served) == {"seed": 2}  # its own model_kwargs still
    assert conversations.messages == {"a0": ours}


def test_a_remote_side_population_refuses_conversations():
    """The engine holds remote-side agents' conversations, and no runner of the population records them.
    The campaign's settings hold a `PopulationConfig`, so none can have both. It runs without the
    remote side's commits (requirements-remote.txt)."""
    import dataclasses

    from autonmi.population import PopulationConfig
    from autonmi.remote import RemoteAgents

    remote = RemoteAgents(engine="rhapsody.testing.echo_agent:EchoAgentBackend")
    with pytest.raises(ValueError, match="conversations=False"):
        PopulationConfig(remote=remote, conversations=True)
    with pytest.raises(ValueError, match="conversations=False"):
        dataclasses.replace(PopulationConfig(remote=remote), conversations=True)
    assert not PopulationConfig(remote=remote).conversations and PopulationConfig(conversations=True).conversations

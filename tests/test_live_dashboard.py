"""The live dashboard, which is optional: the demo runs without it and without the OpenTelemetry SDK;
its queries name metrics that the demo's processes and model servers send; and the stack keeps them to
its user.

Each Flowgentic and RHAPSODY instrument's name, unit and kind give the name Prometheus's OTLP receiver
stores it under (its default translation, `UnderscoreEscapingWithSuffixes`), as in Flowgentic's own
dashboard test. Every metric the dashboard queries must be one of them, and must arrive from a real
campaign streamed with `--otlp`: a renamed instrument fails here, not as an empty panel. The model
servers' metrics are vLLM's, under the names `autonmi.demo.telemetry.vllm` reads, which the stub servers
serve too.
"""

import gzip
import json
import os
import re
import socket
import stat
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from autonmi.demo.telemetry import vllm
from autonmi.demo.telemetry.live import LiveConfig

try:
    from autonmi.demo.telemetry.live import require

    require()
    HAVE_SDK = True
except ModuleNotFoundError:
    HAVE_SDK = False
needs_sdk = pytest.mark.skipif(not HAVE_SDK, reason="the optional OpenTelemetry SDK (requirements-live.txt)")

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "live"
DASHBOARD = LIVE / "dashboards" / "AUTONMI" / "autonmi.json"

# Every instrument Flowgentic and RHAPSODY create, as (scope, kind, name, unit): the SDK's meters are
# wrapped to record their create_* calls, then Flowgentic's telemetry module is imported and a RHAPSODY
# session starts its telemetry, as an agent process with --otlp does.
INSTRUMENTS = textwrap.dedent(
    """
    import asyncio, json
    from opentelemetry import metrics
    from opentelemetry.sdk.metrics import MeterProvider

    seen = []

    class Recording:
        def __init__(self, meter, scope):
            self._meter, self._scope = meter, scope

        def __getattr__(self, attr):
            create = getattr(self._meter, attr)
            if not attr.startswith("create_"):
                return create

            def record(name, *args, **kwargs):
                seen.append([self._scope, attr[len("create_"):], name, kwargs.get("unit", "")])
                return create(name, *args, **kwargs)

            return record

    get_meter = MeterProvider.get_meter
    MeterProvider.get_meter = lambda self, name, *a, **k: Recording(get_meter(self, name, *a, **k), name)
    metrics.set_meter_provider(MeterProvider())
    import flowgentic._telemetry  # noqa: F401  # creates Flowgentic's instruments

    async def rhapsody():  # as an agent process's session for simulations, locally
        from concurrent.futures import ThreadPoolExecutor
        from rhapsody import Session
        from rhapsody.backends import ConcurrentExecutionBackend

        session = Session(backends=[await ConcurrentExecutionBackend(ThreadPoolExecutor(1))])
        await session.start_telemetry()
        await session.close()

    asyncio.run(rhapsody())
    print(json.dumps(seen))
    """
)

UNITS = {"s": "seconds"}
COUNTERS = {"counter", "observable_counter"}
HISTOGRAMS = {"histogram"}


def prometheus_name(kind: str, name: str, unit: str) -> str:
    """The name Prometheus's OTLP receiver gives an instrument by default: dots become underscores,
    the unit is a suffix unless the name ends with it (an annotation in braces is dropped), and a
    counter ends in _total."""
    out = re.sub(r"[^a-zA-Z0-9_:]", "_", name)
    unit = re.sub(r"\{[^}]*\}", "", unit)
    if unit:
        word = UNITS[unit]  # a new unit: say what Prometheus calls it
        if not out.endswith(f"_{word}"):
            out += f"_{word}"
    if kind in COUNTERS:
        out += "_total"
    return out


def series_names(kind: str, name: str, unit: str) -> set[str]:
    base = prometheus_name(kind, name, unit)
    return {f"{base}_{s}" for s in ("bucket", "sum", "count")} if kind in HISTOGRAMS else {base}


def queried(board: dict) -> set[str]:
    """Every metric the dashboard's panels and variables select."""
    exprs = [t["expr"] for p in board["panels"] for t in p.get("targets", [])]
    exprs += [v["definition"] for v in board["templating"]["list"] if v.get("definition")]
    names = set()
    for expr in exprs:
        names.update(re.findall(r"([a-zA-Z_:][a-zA-Z0-9_:]*)\s*[{\[]", expr))
        names.update(re.findall(r"label_values\(\s*([a-zA-Z_:][a-zA-Z0-9_:]*)", expr))
    return names


@pytest.fixture(scope="module")
def board() -> dict:
    return json.loads(DASHBOARD.read_text())


@pytest.fixture(scope="module")
def components() -> set[str]:
    if not HAVE_SDK:
        pytest.skip("the optional OpenTelemetry SDK (requirements-live.txt)")
    """Flowgentic's and RHAPSODY's series names in Prometheus, a histogram's three included."""
    done = subprocess.run([sys.executable, "-c", INSTRUMENTS], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    out: set[str] = set()
    for scope, kind, name, unit in json.loads(done.stdout.strip().splitlines()[-1]):
        if scope in ("flowgentic", "rhapsody"):
            out |= series_names(kind, name, unit)
    return out


def test_the_translation_matches_what_prometheus_stored():
    """Names read back from Prometheus 3.16's OTLP receiver, fed by a local campaign with --otlp."""
    assert prometheus_name("observable_gauge", "flowgentic.agents", "{agent}") == "flowgentic_agents"
    assert prometheus_name("observable_counter", "flowgentic.agent.time", "s") == "flowgentic_agent_time_seconds_total"
    assert prometheus_name("histogram", "flowgentic.fleet.request.duration", "s") == (
        "flowgentic_fleet_request_duration_seconds"
    )
    assert prometheus_name("counter", "tasks_completed", "") == "tasks_completed_total"
    assert prometheus_name("up_down_counter", "tasks_running", "") == "tasks_running"


def test_every_metric_the_dashboard_queries_is_a_component_s_or_vllm_s(board, components):
    names = queried(board)
    ours = {n for n in names if not n.startswith("vllm:")}
    assert len(ours) >= 8
    assert ours <= components, ours - components
    served = {f"vllm:{n}" for n in vllm.GAUGES + vllm.COUNTERS}
    assert {n for n in names if n.startswith("vllm:")} <= served


def test_the_stub_servers_serve_the_names_the_dashboard_and_the_sampler_read(board):
    from autonmi.demo.config import Benchmark
    from autonmi.demo.workflow.stub_server import StubServer

    text = StubServer("Qwen3-8B", None, 0.0, 4, 1000, Benchmark()).metrics_text()
    values, cache = vllm.parse(text)
    assert set(vllm.GAUGES + vllm.COUNTERS) <= set(values)
    assert vllm.kv_capacity(cache) == 1000 // 16 * 16
    lines = {line.split("{")[0] for line in text.splitlines() if line.startswith("vllm:")}
    assert {n for n in queried(board) if n.startswith("vllm:")} <= lines


def test_the_stub_servers_take_the_campaign_s_workflow():
    from autonmi.demo.launch.cli import parse
    from autonmi.demo.workflow.stub_server import campaign_bench

    args = ["--plan-calls", "2", "--lookup-calls", "0", "--max-sims", "6", "--seed", "3"]
    assert campaign_bench(" ".join(args)) == parse(args).bench
    assert campaign_bench("") == parse([]).bench


@pytest.mark.live
def test_a_campaign_verifies_against_stub_servers_given_its_workflow(tmp_path):
    """The stub servers answer as the in-process stub would for the campaign's own workflow: with notes
    at each decision point (--plan-calls), every decision call gives a tool call and every agent
    verifies. Without the campaign's options they would answer for the default workflow."""
    fleet = tmp_path / "fleet"
    workflow = ["--plan-calls", "1", "--seed", "3"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("OTEL_")}
    server = subprocess.Popen(
        [sys.executable, "-m", "autonmi.demo.workflow.stub_server", "--fleet", str(fleet), "--latency", "0.01",
         "--campaign-args", " ".join(workflow)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=tmp_path,
    )  # fmt: skip
    try:
        for _ in range(600):
            if (fleet / "endpoints").exists() or server.poll() is not None:
                break
            time.sleep(0.1)
        assert (fleet / "endpoints").exists(), server.communicate(timeout=5)[0] if server.poll() is not None else ""
        done = subprocess.run(
            [sys.executable, "-m", "autonmi.demo.launch", "--runtime", "local", "--agents", "20", "--processes", "1",
             "--sim-median", "0.05", "--no-burn", "--mcp-servers", "1", "--toolservices", "1",
             "--runs-dir", str(tmp_path), "--run-id", "openai", "--model", "openai", "--timeout", "120",
             "--endpoints-file", str(fleet / "endpoints"), "--api-key-file", str(fleet / "api-key"),
             "--stop-file", str(fleet / "stop"), *workflow],
            capture_output=True, text=True, timeout=300, env=env, cwd=tmp_path, check=False,
        )  # fmt: skip
    finally:
        (fleet / "stop").touch()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    summary = json.loads((tmp_path / "openai" / "summary.json").read_text())
    assert summary["ok"] and summary["checks"]["decision_calls_give_tool_calls"], summary["checks"]
    assert summary["verification"]["verified"] == 20
    assert server.returncode == 0


def test_no_query_hides_a_missing_series(board):
    """`or vector(0)` would show 0 for a metric renamed away; an empty panel shows "–" instead."""
    assert "vector(0)" not in DASHBOARD.read_text()


def test_every_panel_reads_the_chosen_run_and_the_dashboard_s_data_source(board):
    """Panels on the agents' metrics keep to the run and processes chosen at the top; the model
    servers serve whatever runs, so theirs keep to the servers chosen."""
    for p in board["panels"]:
        for t in p.get("targets", []):
            assert t["datasource"] == {"type": "prometheus", "uid": "${datasource}"}, p["title"]
            for name in re.findall(r"([a-zA-Z_:][a-zA-Z0-9_:]*)\s*\{([^}]*)\}", t["expr"]):
                metric, selector = name
                want = 'instance=~"$server"' if metric.startswith("vllm:") else 'service_namespace=~"$run"'
                assert want in selector, (p["title"], t["expr"])
    assert "application" in board["tags"]  # Flowgentic's dashboards link to it by this tag
    assert {v["name"] for v in board["templating"]["list"]} == {"datasource", "run", "process", "server"}


# --- a real campaign, streamed ----------------------------------------------------------------------


class Receiver(BaseHTTPRequestHandler):
    """An OTLP/HTTP endpoint that keeps each metrics export and the headers it came with."""

    exports: ClassVar[list] = []
    headers: ClassVar[list] = []

    def do_POST(self):
        from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest

        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        if self.path == "/v1/metrics":
            Receiver.exports.append(ExportMetricsServiceRequest.FromString(body))
            Receiver.headers.append(self.headers.get("Authorization"))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.end_headers()

    def log_message(self, *args):
        pass


def received(exports) -> tuple[set[str], list[dict]]:
    """The Prometheus names of every metric in the exports, and each resource's attributes."""
    names, resources = set(), []
    for request in exports:
        for rm in request.resource_metrics:
            resources.append({a.key: a.value.string_value for a in rm.resource.attributes})
            for sm in rm.scope_metrics:
                for m in sm.metrics:
                    data = m.WhichOneof("data")
                    if data == "sum":
                        kind = "counter" if m.sum.is_monotonic else "up_down_counter"
                    else:
                        kind = data
                    names |= series_names(kind, m.name, m.unit)
    return names, resources


@needs_sdk
@pytest.mark.live
def test_a_campaign_streamed_with_otlp_sends_every_metric_the_dashboard_queries(board, tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {**os.environ, "OTEL_EXPORTER_OTLP_HEADERS": "Authorization=Bearer%20test-token"}
    env.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)
    env.pop("OTEL_TRACES_EXPORTER", None)
    try:
        done = subprocess.run(
            [
                sys.executable, "-m", "autonmi.demo.launch", "--runtime", "local", "--agents", "60", "--processes", "2",
                "--sim-median", "0.2", "--no-burn", "--stub-latency", "0.05", "--mcp-servers", "1",
                "--toolservices", "1", "--runs-dir", str(tmp_path), "--run-id", "streamed",
                "--otlp", f"http://127.0.0.1:{server.server_port}", "--otlp-run", "campaign-7",
                "--otlp-interval", "0.5", "--otlp-no-spans",
            ],
            capture_output=True, text=True, timeout=300, env=env, cwd=tmp_path, check=False,
        )  # fmt: skip
    finally:
        server.shutdown()
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    names, resources = received(Receiver.exports)
    ours = {n for n in queried(board) if not n.startswith("vllm:")}
    # tasks_failed_total comes only with a failed simulation; the rest come from every campaign
    assert ours - {"tasks_failed_total"} <= names, (ours - names, sorted(names))
    assert {(r["service.namespace"], r["service.name"], r["service.instance.id"]) for r in resources} == {
        ("campaign-7", "agents", "local")  # a local run's agent hosts are threads of one process
    }
    assert set(Receiver.headers) == {"Bearer test-token"}
    summary = json.loads((tmp_path / "streamed" / "summary.json").read_text())
    assert summary["ok"]
    assert summary["params"]["live"]["headers"] == "<set>"  # the token is not recorded
    assert "test-token" not in (tmp_path / "streamed" / "summary.json").read_text()


# --- optional: the demo without the SDK ---------------------------------------------------------------

# The demo's launcher in a process where the SDK, its exporters and OTLP's protobuf cannot be imported,
# as in the demo's own environment, whether or not this one has them.
WITHOUT_SDK = textwrap.dedent(
    """
    import importlib.abc, sys

    HIDDEN = ("opentelemetry.sdk", "opentelemetry.exporter", "opentelemetry.proto")

    class NoSDK(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.startswith(HIDDEN):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, NoSDK())
    from autonmi.demo.launch.cli import main

    code = main(sys.argv[1:])
    assert not [m for m in sys.modules if m.startswith(HIDDEN)]
    sys.exit(code)
    """
)
SMALL = ["--runtime", "local", "--agents", "40", "--processes", "2", "--sim-median", "0.05", "--no-burn",
         "--mcp-servers", "1", "--toolservices", "1"]  # fmt: skip


def without_sdk(tmp_path, *args: str):
    env = {k: v for k, v in os.environ.items() if not k.startswith("OTEL_")}
    return subprocess.run(
        [sys.executable, "-c", WITHOUT_SDK, *SMALL, "--runs-dir", str(tmp_path), *args],
        capture_output=True, text=True, timeout=300, env=env, cwd=tmp_path, check=False,
    )  # fmt: skip


@pytest.mark.live
def test_the_demo_runs_without_the_opentelemetry_sdk(tmp_path):
    done = without_sdk(tmp_path, "--run-id", "plain")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    summary = json.loads((tmp_path / "plain" / "summary.json").read_text())
    assert summary["ok"]
    assert "live" not in summary["params"]  # the summary of a run without it has the same keys as before


def test_streaming_without_the_sdk_says_what_to_install_before_it_starts(tmp_path):
    done = without_sdk(tmp_path, "--run-id", "streamed", "--otlp", "http://127.0.0.1:9")
    assert done.returncode == 2, done.stdout[-2000:] + done.stderr[-2000:]
    assert "requirements-live.txt" in done.stderr
    assert not (tmp_path / "streamed").exists()  # nothing started


def test_streaming_without_a_collector_s_address_stops_before_it_starts(tmp_path):
    """Not OpenTelemetry's default, localhost:4318: on a shared node that port can be anyone's."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("OTEL_")}
    done = subprocess.run(
        [sys.executable, "-m", "autonmi.demo.launch", *SMALL, "--runs-dir", str(tmp_path), "--run-id", "streamed", "--otlp"],
        capture_output=True, text=True, timeout=300, env=env, cwd=tmp_path, check=False,
    )  # fmt: skip
    assert done.returncode == 2, done.stdout[-2000:] + done.stderr[-2000:]
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" in done.stderr
    assert not (tmp_path / "streamed").exists()  # nothing started


def test_the_demo_s_settings_do_not_load_the_live_module():
    """`autonmi.demo.config` imports what it did before the dashboard; a run's settings still carry it."""
    import pickle

    from autonmi.demo.config import Benchmark, HostConfig, ModelConfig

    code = "import sys, autonmi.demo.config; print(sorted(m for m in sys.modules if m.startswith('autonmi.demo')))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "autonmi.demo.telemetry" not in done.stdout, done.stdout
    cfg = HostConfig(0, 0, 1, Benchmark(), ModelConfig(), "memory:x", live=LiveConfig(run="r1"))
    assert pickle.loads(pickle.dumps(cfg)).live == LiveConfig(run="r1")  # as a Dragon process gets it


def test_the_collector_s_token_is_in_no_repr(monkeypatch):
    from autonmi.demo.launch.cli import parse

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer%20s3cret")
    cfg = parse(["--otlp", "http://c:1"])
    assert cfg.live.headers  # it is there, for the exporters
    assert "s3cret" not in repr(cfg) and "s3cret" not in repr(cfg.live)


@needs_sdk
def test_a_process_streams_one_run(tmp_path):
    """OpenTelemetry's providers are set once per process: once the last user releases the stream, a
    second one fails at once, saying so, rather than streaming nothing."""
    code = textwrap.dedent(
        """
        from autonmi.demo.telemetry import live

        cfg = live.LiveConfig(endpoint="http://127.0.0.1:9", run="r1", spans=False, timeout_s=0.5)
        first = live.configure(cfg, "local")
        assert live.configure(cfg, "local") is first  # a second host of the same run shares it
        live.release()
        live.release()
        try:
            live.configure(cfg, "local")
        except RuntimeError as exc:
            print("refused:", exc)
        """
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "refused:" in done.stdout, done.stdout + done.stderr[-2000:]


# --- the run's settings -------------------------------------------------------------------------------


def test_the_settings_come_from_the_environment_stack_sh_prints(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://node-3:20016")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer%20secret")
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "none")
    cfg = LiveConfig.from_env(run="r1")
    assert (cfg.endpoint, cfg.headers, cfg.spans, cfg.run) == ("http://node-3:20016", cfg.headers, False, "r1")
    assert cfg.asdict()["headers"] == "<set>"
    assert LiveConfig.from_env("http://other:1", spans=True).endpoint == "http://other:1"
    with pytest.raises(ValueError):
        LiveConfig(sample=2)


def test_the_launcher_streams_only_when_asked(monkeypatch):
    from autonmi.demo.launch.cli import parse

    monkeypatch.delenv("OTEL_TRACES_EXPORTER", raising=False)
    assert parse([]).live is None
    cfg = parse(["--otlp", "--run-id", "r7"])
    assert (cfg.live.run, cfg.live.spans, cfg.live.rhapsody) == ("r7", True, True)
    cfg = parse(["--otlp", "http://c:1", "--otlp-run", "demo", "--otlp-no-spans", "--otlp-no-rhapsody"])
    assert (cfg.live.endpoint, cfg.live.run, cfg.live.spans, cfg.live.rhapsody) == ("http://c:1", "demo", False, False)


def test_a_wrong_stream_setting_is_a_usage_error(capsys):
    from autonmi.demo.launch.cli import parse

    with pytest.raises(SystemExit) as exc:
        parse(["--otlp", "http://c:1", "--otlp-sample", "2"])
    assert exc.value.code == 2
    assert "sample must be between 0 and 1" in capsys.readouterr().err


# --- the stack ----------------------------------------------------------------------------------------


def test_only_grafana_and_the_collector_publish_ports_on_their_bind_address():
    yaml = pytest.importorskip("yaml")
    services = yaml.safe_load((LIVE / "compose.yaml").read_text())["services"]
    published = {name: s.get("ports", []) for name, s in services.items()}
    assert {name for name, ports in published.items() if ports} == {"grafana", "collector"}
    assert published["grafana"][0].startswith("${GRAFANA_BIND:-127.0.0.1}:")
    assert published["collector"][0].startswith("${BIND_ADDRESS:-127.0.0.1}:")


def test_grafana_needs_a_login_the_collector_a_token_and_prometheus_a_password():
    yaml = pytest.importorskip("yaml")
    services = yaml.safe_load((LIVE / "compose.yaml").read_text())["services"]
    grafana = services["grafana"]["environment"]
    assert grafana["GF_SECURITY_ADMIN_PASSWORD"].startswith("${GRAFANA_ADMIN_PASSWORD:?")
    assert grafana["GF_AUTH_ANONYMOUS_ENABLED"] == "${GRAFANA_ANONYMOUS:-false}"
    assert "--web.config.file=/autonmi-live/web.yaml" in services["prometheus"]["command"]
    script = (LIVE / "stack.sh").read_text()
    assert "--web.config.file=/autonmi-live/web.yaml" in script  # under Apptainer too
    assert "GRAFANA_ANONYMOUS=${GRAFANA_ANONYMOUS:-false}" in script
    collector = yaml.safe_load((LIVE / "collector.yaml").read_text())
    protocols = collector["receivers"]["otlp"]["protocols"]
    assert {p["auth"]["authenticator"] for p in protocols.values()} == {"bearertokenauth"}
    assert collector["exporters"]["otlp_http/prometheus"]["auth"]["authenticator"] == "basicauth/prometheus"
    assert collector["service"]["telemetry"]["metrics"]["level"] == "none"  # no port of its own
    datasource = yaml.safe_load((LIVE / "grafana/provisioning/datasources/prometheus.yaml").read_text())
    assert datasource["datasources"][0]["basicAuth"] is True


def test_secrets_reach_apptainer_through_the_environment_not_the_command_line():
    """Other users of a node read every process's command line, not its environment."""
    script = (LIVE / "stack.sh").read_text()
    starts = re.findall(r"start \w+ .*?(?=\n\t[)}]|\n\trunning)", script, re.DOTALL)
    assert starts
    for start in starts:
        assert "PASSWORD" not in start and "TOKEN" not in start, start


def test_the_stack_scripts_parse():
    for script in ("stack.sh", "job.sh"):
        done = subprocess.run(["bash", "-n", str(LIVE / script)], capture_output=True, text=True, check=False)
        assert done.returncode == 0, (script, done.stderr)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("taken", ["GRAFANA_PORT", "OTLP_HTTP_PORT", "PROMETHEUS_PORT"])
def test_the_stack_will_not_start_on_a_port_another_process_listens_on(tmp_path, taken):
    """Under Apptainer the services share the node's network. A port another user's process holds would
    leave the stack's own service dead while that process answers in its place, given the collector's
    token or Grafana's password. So `up` stops first, before it starts anything or makes a secret."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "apptainer"
    fake.write_text('#!/bin/sh\ntouch "$0.called"\nexit 1\n')
    fake.chmod(0o755)
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen()
        ports = {name: str(free_port()) for name in ("GRAFANA_PORT", "OTLP_HTTP_PORT", "PROMETHEUS_PORT")}
        ports[taken] = str(held.getsockname()[1])
        env = {**os.environ, **ports, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
               "LIVE_RUNTIME": "apptainer", "AUTONMI_LIVE_STATE": str(tmp_path / "state")}  # fmt: skip
        done = subprocess.run(
            ["bash", str(LIVE / "stack.sh"), "up"], capture_output=True, text=True, env=env, timeout=60, check=False
        )
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"port {ports[taken]}" in done.stderr and taken in done.stderr, done.stderr
    assert not (bin_dir / "apptainer.called").exists()  # nothing started
    assert not (tmp_path / "state" / "otlp-token").exists()  # no secret made


def test_the_stack_stops_at_once_when_a_service_exits(tmp_path):
    """A service that exits at its start (a bad image, a port) ends `up` with its log's name, not after
    two minutes of waiting for an answer."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "apptainer"  # pulls an image; every service exits at once
    fake.write_text('#!/bin/sh\nif [ "$1" = pull ]; then echo sif > "$3"; exit 0; fi\nexit 1\n')
    fake.chmod(0o755)
    state = tmp_path / "state"
    (state / "prometheus").mkdir(parents=True)
    (state / "prometheus" / "web.yaml").write_text("basic_auth_users: {}\n")  # no bcrypt needed here
    ports = {name: str(free_port()) for name in ("GRAFANA_PORT", "OTLP_HTTP_PORT", "PROMETHEUS_PORT")}
    env = {**os.environ, **ports, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "LIVE_RUNTIME": "apptainer",
           "AUTONMI_LIVE_STATE": str(state), "LIVE_IMAGES": str(tmp_path / "images")}  # fmt: skip
    t0 = time.monotonic()
    done = subprocess.run(
        ["bash", str(LIVE / "stack.sh"), "up"], capture_output=True, text=True, env=env, timeout=90, check=False
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert "exited" in done.stderr and str(state / "run") in done.stderr, done.stderr
    assert time.monotonic() - t0 < 30


@pytest.mark.parametrize(
    "runtime, want",
    [("apptainer", ["node-1:4001", "node-2:4002"]), ("docker", ["host.docker.internal:4001", "node-2:4002"])],
)
def test_scrape_points_prometheus_at_the_fleet_s_servers(tmp_path, runtime, want):
    fleet = tmp_path / "fleet-7"
    fleet.mkdir()
    first = "127.0.0.1" if runtime == "docker" else "node-1"  # with Docker, a server on this machine
    (fleet / "endpoints").write_text(f"http://{first}:4001\nhttp://node-2:4002\n")
    (fleet / "api-key").write_text("key\n")
    state = tmp_path / "state"
    env = {**os.environ, "LIVE_RUNTIME": runtime, "AUTONMI_LIVE_STATE": str(state)}
    done = subprocess.run(
        ["bash", str(LIVE / "stack.sh"), "scrape", str(fleet)], capture_output=True, text=True, env=env, check=False
    )
    assert done.returncode == 0, done.stderr
    targets = json.loads((state / "prometheus" / "vllm-targets.json").read_text())
    assert targets == [{"targets": want, "labels": {"fleet": "fleet-7"}}]
    key = state / "prometheus" / "vllm-api-key"
    assert key.read_text() == "key\n"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    assert stat.S_IMODE(state.stat().st_mode) == 0o700

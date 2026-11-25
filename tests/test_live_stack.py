"""The live dashboard's stack and panels (`live/`): the stack keeps its services and secrets to its
user, and every panel reads the run and the servers chosen at the top.

The test that ties each query to Flowgentic's, RHAPSODY's and vLLM's metric names streams a demo
campaign, so it lives with the demo, in the autonmi-demo repository.
"""

import json
import os
import re
import socket
import stat
import subprocess
import time
from pathlib import Path

import pytest
import yaml

LIVE = Path(__file__).resolve().parents[1] / "live"
DASHBOARD = LIVE / "dashboards" / "AUTONMI" / "autonmi.json"


@pytest.fixture(scope="module")
def board() -> dict:
    return json.loads(DASHBOARD.read_text())


def test_no_query_hides_a_missing_series():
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


# --- the stack ----------------------------------------------------------------------------------------


def test_only_grafana_and_the_collector_publish_ports_on_their_bind_address():
    services = yaml.safe_load((LIVE / "compose.yaml").read_text())["services"]
    published = {name: s.get("ports", []) for name, s in services.items()}
    assert {name for name, ports in published.items() if ports} == {"grafana", "collector"}
    assert published["grafana"][0].startswith("${GRAFANA_BIND:-127.0.0.1}:")
    assert published["collector"][0].startswith("${BIND_ADDRESS:-127.0.0.1}:")


def test_grafana_needs_a_login_the_collector_a_token_and_prometheus_a_password():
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

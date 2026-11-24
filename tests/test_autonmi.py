"""AUTONMI's framework: the screening mini-app end to end, locally, with stub models.

They need Flowgentic 0.6.0 (its loop, task tools on an AsyncFlow engine, and its telemetry reader),
AsyncFlow with the joinable shutdown, and workflow-mini-apps' MiniApp; they are skipped where those
are missing, as in the `unit` CI job on Flowgentic 0.5.1.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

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


NEEDS = _missing("flowgentic.loop", "flowgentic.telemetry", "wfMiniAPI.api", "radical.asyncflow")
pytestmark = pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}")

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _run(example: str, *args: str) -> int:
    """One mini-app run in a process of its own, as in production: OpenTelemetry's providers are set
    once per process."""
    return subprocess.run(
        [sys.executable, str(EXAMPLES / example / "miniapp.py"), *args], check=False, timeout=600
    ).returncode


def test_screening_two_populations_verify_and_assemble(tmp_path):
    rc = _run(
        "screening", "--agents", "30", "--populations", "2", "--workers", "4", "--lookup-calls", "0",
        "--sim-median", "0.01", "--no-burn", "--stagger-interval", "0.01", "--run-dir", str(tmp_path),
    )  # fmt: skip
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert rc == 0, summary["checks"]
    assert summary["agents"] == 30 and summary["populations"] == 2
    assert summary["exit_hint"] == 0 and all(c["ok"] for c in summary["checks"]), summary["checks"]
    assert {c["name"] for c in summary["checks"]} >= {
        "telemetry_complete",  # the run's engine, both populations' parts, the export and the rows
        "simulation_tasks_match_the_application",
        "fleet_calls_match_the_rows",
        "every_agent_has_a_row",
    }
    # the run's MiniApp collected both populations as parts of the run
    (report,) = (tmp_path / "launcher").glob("*.wfminiapi.report.json")
    report = json.loads(report.read_text())
    assert sorted(report["parts"]) == ["p000", "p001"]
    assert set(report["components"]) == {"flowgentic", "application"}
    # where each population ran (locally, here), from its population.json, and the run's nodes
    here = socket.gethostname()
    assert summary["nodes"] == [here]
    assert [(p["population"], p["node"]) for p in summary["per_population"]] == [("p000", here), ("p001", here)]
    assert all("backend_nodes" in p for p in summary["per_population"])
    # and workflow-mini-apps' offline verifier finds the same, from the files alone
    again = subprocess.run(
        [sys.executable, "-m", "wfMiniAPI.verify", str(tmp_path / "launcher")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-2000:]


def test_screening_without_rhapsody_telemetry_passes_its_checks(tmp_path):
    """`PopulationConfig.rhapsody_telemetry=False`: the populations start no RHAPSODY telemetry and
    no MiniApp part, and the run's checks leave their checkpoints out instead of failing."""
    rc = _run(
        "screening", "--agents", "30", "--populations", "2", "--workers", "4", "--lookup-calls", "0",
        "--sim-median", "0.01", "--no-burn", "--stagger-interval", "0.01", "--no-rhapsody-telemetry",
        "--run-dir", str(tmp_path),
    )  # fmt: skip
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert rc == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert all(c["ok"] for c in summary["checks"]), summary["checks"]
    checks = _checks(summary)
    assert checks["simulation_tasks_match_the_application"]["detail"]["left_out"] == ["p000", "p001"]
    assert not list(tmp_path.glob("populations/p*/rhapsody"))  # no checkpoint
    (report,) = (tmp_path / "launcher").glob("*.wfminiapi.report.json")
    assert json.loads(report.read_text())["parts"] == {}  # no part: the run expects none
    assert summary["agents"] == 30 and summary["simulations"] == sum(
        p["tasks_recorded"]["tasks_ok"] for p in summary["per_population"]
    )
    assert {p["node"] for p in summary["per_population"]} == {socket.gethostname()}  # from the rows' counts too
    for p in tmp_path.glob("populations/p*/population.json"):
        assert json.loads(p.read_text())["telemetry"] == {"checked": False, "rhapsody_telemetry": False}


def _summary(run_dir) -> dict:
    return json.loads((run_dir / "summary.json").read_text())


def _checks(summary: dict) -> dict:
    return {c["name"]: c for c in summary["checks"]}


@pytest.mark.live
def test_screening_with_lookups_through_the_demos_services(tmp_path):
    """The demo's tool path: 4 MCP servers on 127.0.0.1 and one tool service per population; every
    span kept, as in a parity run, so the export's check compares each fleet's spans with its calls."""
    rc = _run(
        "screening", "--agents", "30", "--populations", "2", "--workers", "4", "--sim-median", "0.01",
        "--no-burn", "--stagger-interval", "0.01", "--span-ratio", "1", "--metrics-interval", "1",
        "--run-dir", str(tmp_path),
    )  # fmt: skip
    summary = _summary(tmp_path)
    assert rc == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert len(list((tmp_path / "services").glob("mcp-server-*.log"))) == 4
    done = sorted((tmp_path / "services").glob("toolservice-?.json"))
    assert [p.name for p in done] == ["toolservice-0.json", "toolservice-1.json"]
    assert sum(json.loads(p.read_text())["received"] for p in done) == 30  # one lookup per agent
    export = summary["flowgentic_export"]
    assert export["chat_spans"] == export["fleet_calls"] == summary["model_calls"] and not export["spans_sampled"]


def _fleet(tmp_path, servers) -> tuple:
    """The files the demo's model job writes for its servers: `endpoints` and `api-key`."""
    (tmp_path / "fleet").mkdir()
    endpoints, key = tmp_path / "fleet" / "endpoints", tmp_path / "fleet" / "api-key"
    endpoints.write_text("".join(s.url + "\n" for s in servers))
    key.write_text("secret\n")
    return endpoints, key


@pytest.mark.live
def test_screening_against_model_servers(tmp_path):
    """The vLLM path, with two fake servers: Flowgentic's transports with the demo's settings, the
    servers' counters sampled over the campaign, and the tokens checked against them."""
    from fake_vllm import FakeVllm

    from autonmi.apps.screening.stub import ScreeningStub
    from autonmi.demo.config import Benchmark

    bench = Benchmark(agents=30, lookup_calls=0)
    with FakeVllm(ScreeningStub(bench), key="secret") as a, FakeVllm(ScreeningStub(bench), key="secret") as b:
        endpoints, key = _fleet(tmp_path, (a, b))
        rc = _run(
            "screening", "--agents", "30", "--populations", "2", "--workers", "4", "--lookup-calls", "0",
            "--sim-median", "0.01", "--no-burn", "--stagger-interval", "0.01", "--model", "openai",
            "--endpoints-file", str(endpoints), "--api-key-file", str(key), "--vllm-interval", "0.2",
            "--run-dir", str(tmp_path / "run"),
        )  # fmt: skip
        served = a.counts["request_success_total"] + b.counts["request_success_total"]
        sent = a.requests[0] if a.requests else {}
        both = bool(a.requests) and bool(b.requests)
    summary = _summary(tmp_path / "run")
    checks = _checks(summary)
    assert rc == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert checks["tokens_match_the_servers"]["ok"], checks["tokens_match_the_servers"]
    assert summary["model_servers"]["requests"] == served == summary["model_calls"]
    assert both  # both replicas served
    assert sent["temperature"] == 0 and sent["max_tokens"] == 512
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert "secret" not in (tmp_path / "run" / "campaign.json").read_text()


@pytest.mark.live
def test_a_model_outage_the_fleet_waits_out_passes(tmp_path):
    """A server refuses its first 3 requests (503, not ready); the fleet waits it out and sends them
    again. Every call is counted once: the rows, the export's calls and the servers' requests agree,
    and the run passes."""
    from fake_vllm import FakeVllm

    from autonmi.apps.screening.stub import ScreeningStub
    from autonmi.demo.config import Benchmark

    bench = Benchmark(agents=30, lookup_calls=0)
    with (
        FakeVllm(ScreeningStub(bench), key="secret", refuse=3) as a,
        FakeVllm(ScreeningStub(bench), key="secret") as b,
    ):
        endpoints, key = _fleet(tmp_path, (a, b))
        rc = _run(
            "screening", "--agents", "30", "--populations", "2", "--workers", "4", "--lookup-calls", "0",
            "--sim-median", "0.01", "--no-burn", "--stagger-interval", "0.01", "--model", "openai",
            "--endpoints-file", str(endpoints), "--api-key-file", str(key), "--vllm-interval", "0.2",
            "--span-ratio", "1", "--run-dir", str(tmp_path / "run"),
        )  # fmt: skip
        served = a.counts["request_success_total"] + b.counts["request_success_total"]
        refused = a.refused
    summary = _summary(tmp_path / "run")
    checks = _checks(summary)
    assert refused == 3
    assert rc == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert checks["fleet_calls_match_the_rows"]["ok"] and checks["tokens_match_the_servers"]["ok"]
    export = summary["flowgentic_export"]
    assert export["retries"] == 3 and export["requests"] == export["fleet_calls"] + 3
    assert export["fleet_calls"] - export["failed_calls"] == summary["model_calls"] == served
    assert export["chat_spans"] == export["fleet_calls"]  # one span per call, not per try


@pytest.mark.dragon
@pytest.mark.skipif(
    not os.environ.get("AUTONMI_DRAGON_TEST"),
    reason="needs Dragon on a node: set AUTONMI_DRAGON_TEST=1 (outside `dragon`: the test starts its own runtime)",
)
def test_screening_under_dragon(tmp_path):
    """Under Dragon, as the demo runs: RaDEX, the tool services as Dragon processes, and each
    population a Dragon process of its own, started by AsyncFlow on RHAPSODY's native backend; the
    model calls to two fake servers, from the populations' processes."""
    from fake_vllm import FakeVllm

    from autonmi.apps.screening.stub import ScreeningStub
    from autonmi.demo.config import Benchmark

    agents = int(os.environ.get("AUTONMI_DRAGON_AGENTS", "100"))
    bench = Benchmark(agents=agents)
    with FakeVllm(ScreeningStub(bench), key="secret") as a, FakeVllm(ScreeningStub(bench), key="secret") as b:
        endpoints, key = _fleet(tmp_path, (a, b))
        run = tmp_path / "run"
        cmd = [
            sys.executable, "-m", "dragon", "-s", str(EXAMPLES / "screening" / "miniapp.py"),
            "--runtime", "dragon", "--agents", str(agents), "--populations", "2", "--workers", "4",
            "--sim-median", "0.05", "--no-burn", "--stagger-interval", "0.01", "--model", "openai",
            "--endpoints-file", str(endpoints), "--api-key-file", str(key), "--vllm-interval", "0.5",
            "--run-dir", str(run),
        ]  # fmt: skip
        proc = subprocess.run(cmd, check=False, timeout=900)
    summary = _summary(run)  # `dragon` can exit 0 when its head process failed: the summary decides
    checks = _checks(summary)
    assert proc.returncode == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert checks["tokens_match_the_servers"]["ok"] and checks["fleet_calls_match_the_rows"]["ok"]
    assert sorted(p.parent.name for p in (run / "otel").glob("p*/metrics.jsonl")) == ["p000", "p001"]
    assert len({json.loads(p.read_text())["index"] for p in run.glob("populations/p*/population.json")}) == 2


def _contract_check():
    """workflow-mini-apps' own contract check, from the clone wfMiniAPI is installed from."""
    spec = importlib.util.find_spec("wfMiniAPI")
    script = Path(spec.origin).resolve().parents[2] / "tests" / "equivalence" / "contract_check.py"
    if not script.exists():
        pytest.skip(f"needs workflow-mini-apps' tests: {script}")
    sys.path.insert(0, str(script.parent))
    try:
        mod_spec = importlib.util.spec_from_file_location("contract_check", script)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(script.parent))
    return module


def test_the_example_has_the_mini_app_shape():
    """The example passes the script-shape check that workflow-mini-apps applies to its own."""
    assert _contract_check().check_example(EXAMPLES / "screening" / "miniapp.py") == []


def _rhapsody_reuses_event_loops() -> bool:
    """Whether this RHAPSODY's Concurrent backend has rhapsody#163's reuse_event_loop."""
    import inspect

    try:
        from rhapsody.backends import ConcurrentExecutionBackend
    except ImportError:
        return False
    return "reuse_event_loop" in inspect.signature(ConcurrentExecutionBackend.__init__).parameters


@pytest.mark.skipif(not _rhapsody_reuses_event_loops(), reason="needs RHAPSODY with reuse_event_loop (rhapsody#163)")
def test_screening_with_one_event_loop_per_worker_thread(tmp_path):
    rc = _run(
        "screening", "--agents", "30", "--populations", "2", "--workers", "4", "--lookup-calls", "0",
        "--sim-median", "0.01", "--no-burn", "--stagger-interval", "0.01", "--reuse-event-loop",
        "--run-dir", str(tmp_path),
    )  # fmt: skip
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert rc == 0, summary["checks"]
    assert summary["exit_hint"] == 0

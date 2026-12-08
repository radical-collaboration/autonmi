"""AUTONMI's framework end to end: the example mini-app (`examples/miniapp.py`) with the tool-calling
toy, locally with its stub model or fake model servers, and under Dragon."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "miniapp.py"
TOY = "autonmi.conformance.toy:tool_definition"
WITHOUT_LOOKUPS = "autonmi.conformance.toy:tool_definition_without_lookups"
SMALL = ("--agents", "30", "--populations", "2", "--workers", "4", "--stagger-interval", "0.01")


def _run(run_dir: Path, definition: str, *args: str) -> dict:
    """One mini-app run in a process of its own, as in production (OpenTelemetry's providers are set
    once per process): its exit status and summary."""
    command = [sys.executable, str(EXAMPLE), "--definition", definition, *SMALL, "--run-dir", str(run_dir), *args]
    rc = subprocess.run(command, check=False, timeout=600).returncode
    return {"rc": rc, **json.loads((run_dir / "summary.json").read_text())}


def _checks(summary: dict) -> dict:
    return {c["name"]: c for c in summary["checks"]}


def test_two_populations_verify_and_assemble(tmp_path):
    summary = _run(tmp_path, WITHOUT_LOOKUPS)
    assert summary["rc"] == 0, summary["checks"]
    assert summary["agents"] == 30 and summary["populations"] == 2
    assert summary["exit_hint"] == 0 and all(c["ok"] for c in summary["checks"]), summary["checks"]
    assert set(_checks(summary)) >= {
        "telemetry_complete",  # the run's engine, both populations' parts, the export and the rows
        "simulation_tasks_match_the_application",
        "fleet_calls_match_the_rows",
        "every_agent_has_a_row",
        "every_sum_is_right",  # the application's own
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
    # AsyncFlow's session directory is in the run directory
    assert list(tmp_path.glob("asyncflow.session.*"))
    # and workflow-mini-apps' offline verifier finds the same, from the files alone
    again = subprocess.run(
        [sys.executable, "-m", "wfMiniAPI.verify", str(tmp_path / "launcher")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-2000:]


def test_without_rhapsody_telemetry_a_run_passes_its_checks(tmp_path):
    """`PopulationConfig.rhapsody_telemetry=False`: the populations start no RHAPSODY telemetry and
    no MiniApp part, and the run's checks leave their checkpoints out instead of failing."""
    summary = _run(tmp_path, WITHOUT_LOOKUPS, "--no-rhapsody-telemetry")
    assert summary["rc"] == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert all(c["ok"] for c in summary["checks"]), summary["checks"]
    assert _checks(summary)["simulation_tasks_match_the_application"]["detail"]["left_out"] == ["p000", "p001"]
    assert not list(tmp_path.glob("populations/p*/rhapsody"))  # no checkpoint
    (report,) = (tmp_path / "launcher").glob("*.wfminiapi.report.json")
    assert json.loads(report.read_text())["parts"] == {}  # no part: the run expects none
    assert summary["agents"] == 30 and summary["simulations"] == sum(
        p["tasks_recorded"]["tasks_ok"] for p in summary["per_population"]
    )
    assert {p["node"] for p in summary["per_population"]} == {socket.gethostname()}  # from the rows' counts too
    for p in tmp_path.glob("populations/p*/population.json"):
        assert json.loads(p.read_text())["telemetry"] == {"checked": False, "rhapsody_telemetry": False}


@pytest.mark.live
def test_lookups_go_through_the_mcp_servers_and_the_tool_services(tmp_path):
    """4 MCP servers on 127.0.0.1 and one tool service per population; every span kept, so the
    export's check compares each fleet's spans with its calls."""
    summary = _run(tmp_path, TOY, "--span-ratio", "1", "--metrics-interval", "1")
    assert summary["rc"] == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert len(list((tmp_path / "services").glob("mcp-server-*.log"))) == 4
    done = sorted((tmp_path / "services").glob("toolservice-?.json"))
    assert [p.name for p in done] == ["toolservice-0.json", "toolservice-1.json"]
    assert sum(json.loads(p.read_text())["received"] for p in done) == 30  # one lookup per agent
    export = summary["flowgentic_export"]
    assert export["chat_spans"] == export["fleet_calls"] == summary["model_calls"] and not export["spans_sampled"]


def _fleet(tmp_path, servers) -> tuple:
    """The files a model job writes for its servers: `endpoints` and `api-key`."""
    (tmp_path / "fleet").mkdir()
    endpoints, key = tmp_path / "fleet" / "endpoints", tmp_path / "fleet" / "api-key"
    endpoints.write_text("".join(s.url + "\n" for s in servers))
    key.write_text("secret\n")
    return endpoints, key


def _against(endpoints: Path, key: Path, *args: str) -> tuple[str, ...]:
    return ("--model", "openai", "--endpoints-file", str(endpoints), "--api-key-file", str(key), *args)


@pytest.mark.live
def test_against_model_servers(tmp_path):
    """The vLLM path, with two fake servers: Flowgentic's transports with AUTONMI's settings, the
    servers' counters sampled over the campaign, and the tokens checked against them."""
    from fake_vllm import FakeVllm

    from autonmi.conformance.toy import ToolStub

    with FakeVllm(ToolStub(), key="secret") as a, FakeVllm(ToolStub(), key="secret") as b:
        endpoints, key = _fleet(tmp_path, (a, b))
        options = ("--vllm-interval", "0.2", "--chat-template-args", '{"reasoning_strength": "low"}')
        summary = _run(tmp_path / "run", WITHOUT_LOOKUPS, *_against(endpoints, key, *options))
        served = a.counts["request_success_total"] + b.counts["request_success_total"]
        sent = a.requests[0] if a.requests else {}
        both = bool(a.requests) and bool(b.requests)
    checks = _checks(summary)
    assert summary["rc"] == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert checks["tokens_match_the_servers"]["ok"], checks["tokens_match_the_servers"]
    assert summary["model_servers"]["requests"] == served == summary["model_calls"]
    assert both  # both replicas served
    assert sent["temperature"] == 0 and sent["max_tokens"] == 4096  # the mini-app's default
    assert sent["chat_template_kwargs"] == {"reasoning_strength": "low"}  # in place of the settings' default
    assert "secret" not in (tmp_path / "run" / "campaign.json").read_text()


@pytest.mark.live
def test_a_model_outage_the_fleet_waits_out_passes(tmp_path):
    """A server refuses its first 3 requests (503, not ready); the fleet waits it out and sends them
    again. Every call is counted once: the rows, the export's calls and the servers' requests agree,
    and the run passes."""
    from fake_vllm import FakeVllm

    from autonmi.conformance.toy import ToolStub

    with FakeVllm(ToolStub(), key="secret", refuse=3) as a, FakeVllm(ToolStub(), key="secret") as b:
        endpoints, key = _fleet(tmp_path, (a, b))
        args = _against(endpoints, key, "--vllm-interval", "0.2", "--span-ratio", "1")
        summary = _run(tmp_path / "run", WITHOUT_LOOKUPS, *args)
        served = a.counts["request_success_total"] + b.counts["request_success_total"]
        refused = a.refused
    checks = _checks(summary)
    assert refused == 3
    assert summary["rc"] == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert checks["fleet_calls_match_the_rows"]["ok"] and checks["tokens_match_the_servers"]["ok"]
    export = summary["flowgentic_export"]
    assert export["retries"] == 3 and export["requests"] == export["fleet_calls"] + 3
    assert export["fleet_calls"] - export["failed_calls"] == summary["model_calls"] == served
    assert export["chat_spans"] == export["fleet_calls"]  # one span per call, not per try


@pytest.mark.dragon
def test_under_dragon(tmp_path):
    """RaDEX, the tool services as Dragon processes, and each population a Dragon process of its
    own, started by AsyncFlow on RHAPSODY's native backend; the lookups through the tool services,
    and the model calls to two fake servers, from the populations' processes."""
    from fake_vllm import FakeVllm

    from autonmi.conformance.toy import ToolStub

    agents = os.environ.get("AUTONMI_DRAGON_AGENTS", "100")
    with FakeVllm(ToolStub(), key="secret") as a, FakeVllm(ToolStub(), key="secret") as b:
        endpoints, key = _fleet(tmp_path, (a, b))
        run = tmp_path / "run"
        command = [
            sys.executable, "-m", "dragon", "-s", str(EXAMPLE), "--definition", TOY, "--runtime", "dragon",
            "--agents", agents, "--populations", "2", "--workers", "4", "--stagger-interval", "0.01",
            "--run-dir", str(run), *_against(endpoints, key, "--vllm-interval", "0.5"),
        ]  # fmt: skip
        proc = subprocess.run(command, check=False, timeout=900)
    summary = json.loads((run / "summary.json").read_text())  # `dragon` can exit 0 when its head failed
    checks = _checks(summary)
    assert proc.returncode == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert summary["agents"] == int(agents)
    assert checks["tokens_match_the_servers"]["ok"] and checks["fleet_calls_match_the_rows"]["ok"]
    assert sorted(p.parent.name for p in (run / "otel").glob("p*/metrics.jsonl")) == ["p000", "p001"]
    assert len({json.loads(p.read_text())["index"] for p in run.glob("populations/p*/population.json")}) == 2
    assert sum(json.loads(p.read_text())["received"] for p in (run / "services").glob("toolservice-?.json")) == int(
        agents
    )


def test_the_example_has_the_mini_app_shape():
    """The example passes the script-shape check that workflow-mini-apps applies to its own."""
    from autonmi.conformance import _shape

    finding = _shape(EXAMPLE)
    if finding.skipped:
        pytest.skip(finding.detail)
    assert finding.ok, finding.detail


def _example():
    """The example mini-app as a module, to call its parser."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("miniapp", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chat_template_args_take_only_a_json_object(capsys):
    """`--chat-template-args` takes a JSON object, `{}` included (no arguments sent). The parser
    refuses any other JSON value and bad JSON, before anything starts."""
    miniapp = _example()
    assert miniapp.parse([]).chat_template_args is None  # the settings' default
    assert miniapp.parse(["--chat-template-args", "{}"]).chat_template_args == {}
    low = miniapp.parse(["--chat-template-args", '{"reasoning_strength": "low"}'])
    assert low.chat_template_args == {"reasoning_strength": "low"}
    refused = dict.fromkeys(("[1, 2]", '"x"', "5", "false", "[]", "0", "null"), "a JSON object is needed")
    for value, why in {**refused, "{oops": "not JSON"}.items():
        with pytest.raises(SystemExit) as exited:
            miniapp.parse(["--chat-template-args", value])
        assert exited.value.code == 2
        err = capsys.readouterr().err
        assert "--chat-template-args" in err and why in err, err


def test_agents_may_miss_takes_only_a_share(capsys):
    """`--agents-may-miss` takes a share from 0 to 1; the parser refuses any other value, before
    anything starts."""
    miniapp = _example()
    assert miniapp.parse([]).agents_may_miss == 0.0
    assert [miniapp.parse(["--agents-may-miss", v]).agents_may_miss for v in ("0", "0.1", "1")] == [0.0, 0.1, 1.0]
    refused = dict.fromkeys(("1.5", "-0.1", "nan", "inf"), "a share is from 0 to 1")
    for value, why in {**refused, "a tenth": "not a number"}.items():
        with pytest.raises(SystemExit) as exited:
            miniapp.parse(["--agents-may-miss", value])
        assert exited.value.code == 2
        err = capsys.readouterr().err
        assert "--agents-may-miss" in err and why in err, err


def _rhapsody_reuses_event_loops() -> bool:
    """Whether this RHAPSODY's Concurrent backend has rhapsody#163's reuse_event_loop."""
    import inspect

    try:
        from rhapsody.backends import ConcurrentExecutionBackend
    except ImportError:
        return False
    return "reuse_event_loop" in inspect.signature(ConcurrentExecutionBackend.__init__).parameters


@pytest.mark.skipif(not _rhapsody_reuses_event_loops(), reason="needs RHAPSODY with reuse_event_loop (rhapsody#163)")
def test_one_event_loop_per_worker_thread(tmp_path):
    summary = _run(tmp_path, WITHOUT_LOOKUPS, "--reuse-event-loop")
    assert summary["rc"] == 0 and summary["exit_hint"] == 0, summary["checks"]

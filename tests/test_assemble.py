"""`autonmi.assemble` on a recorded run: the summary it writes is the one the run wrote.

`data/recorded-run/` is a run of `test_under_dragon` (`test_autonmi.py`), recorded under Dragon: two
populations of the tool-calling toy, 100 agents, two fake model servers. It holds the files
`assemble` reads and the `summary.json` the run wrote, cut down: the RHAPSODY checkpoints keep only
their events, each with its section, type and time; Flowgentic's spans are left out; the node's name
and the run's parent directory are replaced.
"""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from autonmi.assemble import assemble, main

RECORDED = Path(__file__).resolve().parent / "data" / "recorded-run"


def test_a_recorded_run_assembles_to_the_summary_it_wrote(tmp_path):
    run = shutil.copytree(RECORDED, tmp_path / "run")
    written = json.loads((RECORDED / "summary.json").read_text())
    assert assemble(run) == written
    assert json.loads((run / "summary.json").read_text()) == written


def test_the_agents_states_over_time_are_summed_into_three_categories(tmp_path, monkeypatch):
    # A run as short as the recorded one exports Flowgentic's gauges only as it ends, with no agent left
    run = shutil.copytree(RECORDED, tmp_path / "run")
    points = {"working": 1, "tool_call": 2, "model_queued": 3, "tool_wait": 4, "model_request": 5, "pending": 6}
    export = SimpleNamespace(agents=[(100.0, points), (102.5, {"done": 7})], agent_seconds={"working": 1.0})
    monkeypatch.setattr("autonmi.telemetry._read", lambda files: export)
    summary = assemble(run)
    assert summary["agent_states_over_time"] == {
        "t_s": [0.0, 2.5],
        "working": [3, 0],
        "waiting": [7, 0],
        "model_request": [5, 0],
        "done": [0, 7],
    }
    assert summary["agent_seconds_by_state"] == {"working": 1.0}


def test_a_run_without_its_report_is_summarized_as_incomplete(tmp_path, capsys):
    run = shutil.copytree(RECORDED, tmp_path / "run")
    (report,) = (run / "launcher").glob("*.wfminiapi.report.json")
    report.unlink()
    assert main(["assemble", str(run)]) == 1
    assert "FAIL telemetry_complete" in capsys.readouterr().out
    summary = json.loads((run / "summary.json").read_text())
    assert summary["checks"] == [
        {"name": "telemetry_complete", "ok": False, "detail": ["no MiniApp report in launcher/"]}
    ]
    assert (summary["ok"], summary["exit_hint"], summary["per_population"]) == (False, 3, [])

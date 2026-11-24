"""`scripts/parity_screening.py`: agent by agent, between two runs (the demo's or the mini-app's)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "parity_screening.py"


def _parity():
    spec = importlib.util.spec_from_file_location("parity_screening", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _agent(cid: str, score: float = 1.0) -> dict:
    return {
        "cid": cid,
        "sims": [[310.0, 0.01, "ok"], [320.0, 0.02, "ok"]],
        "model_calls": 3,
        "report": {"temperature": 320.0, "doping": 0.02, "score": score},
        "finished": True,
    }


def _run(root: Path, where: str, populations: dict[str, list[dict]]) -> Path:
    """A run directory holding each population's rows under `where` (`app`: the mini-app; `raw`: the demo)."""
    (root / where).mkdir(parents=True)
    for name, rows in populations.items():
        (root / where / f"agents-{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def test_two_runs_of_the_mini_app_match_agent_by_agent_however_they_split_into_populations(tmp_path, capsys):
    parity = _parity()
    first = _run(tmp_path / "first", "app", {"p000": [_agent("c0"), _agent("c1", 2.0)]})
    second = _run(tmp_path / "second", "app", {"p000": [_agent("c0")], "p001": [_agent("c1", 2.0)]})
    assert parity.main(["parity", str(first), str(second)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["identical"] and out["agents_first"] == out["agents_second"] == 2 and out["differ"] == 0
    assert out["simulations"] == [4, 4] and out["model_calls"] == [6, 6]


def test_an_agent_that_differs_or_is_missing_fails_parity(tmp_path, capsys):
    parity = _parity()
    first = _run(tmp_path / "first", "app", {"p000": [_agent("c0"), _agent("c1", 2.0)]})
    other = _run(tmp_path / "other", "app", {"p000": [_agent("c0"), _agent("c1", 2.5)]})
    assert parity.main(["parity", str(first), str(other)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert not out["identical"] and out["differ"] == 1 and list(out["examples"]) == ["c1"]
    fewer = _run(tmp_path / "fewer", "app", {"p000": [_agent("c0")]})
    assert parity.main(["parity", str(first), str(fewer)]) == 1
    assert json.loads(capsys.readouterr().out)["examples"]["c1"]["second"] is None


def test_the_demo_s_rows_compare_with_the_mini_app_s_and_no_agents_is_no_parity(tmp_path, capsys):
    parity = _parity()
    demo = _run(tmp_path / "demo", "raw", {"0": [_agent("c0")]})
    app = _run(tmp_path / "app", "app", {"p000": [_agent("c0")]})
    assert parity.main(["parity", str(demo), str(app)]) == 0
    capsys.readouterr()
    (tmp_path / "empty-a").mkdir()
    (tmp_path / "empty-b").mkdir()
    assert parity.main(["parity", str(tmp_path / "empty-a"), str(tmp_path / "empty-b")]) == 1
    assert not json.loads(capsys.readouterr().out)["identical"]

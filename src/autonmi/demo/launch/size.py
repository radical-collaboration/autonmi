"""Size a campaign: the GPUs and cores that A agents need to finish in time T, from measured rates.

    python -m autonmi.demo.launch.size sizing.json [--agents 100000] [--times 3600,1800] [--out table.md]

For a campaign that should finish in time T:

- GPUs = model calls ÷ (T × the calls/s one replica sustains for that work) × GPUs per replica;
- cores = simulation core-seconds ÷ T.

The number of concurrent agents enters only through the total work. A setting gives the work per
agent (model calls, simulations and their mean duration); a rate gives the calls/s of one model
replica for that setting's calls, on one machine. New machines' rates drop in as new entries.

`sizing.json`:

    {"settings": {
        "<setting>": {"summary": "RUN/summary.json"},             # per-agent work, measured by a campaign
        "<setting>": {"calls_per_agent": 8.57, "sims_per_agent": 2.78, "sim_mean_s": 11.33, "source": "..."},
        ...},                                                       # either may set "sim_mean_s" to rescale
     "rates": [
        {"setting": "<setting>", "model": "Qwen3-8B", "gpu": "RTX PRO 6000 Blackwell 96 GB",
         "gpus_per_replica": 1, "calls_per_s": 9.4, "contexts": "evicted", "source": "..."},
        {"setting": "<setting>", "model": ..., "gpu": ..., "probe": "rate.json", "n": 128, "mode": "evicted",
         "think_budget": 0},                                        # a point of `autonmi.demo.launch.rate`'s output
        {..., "probe": "rate.json", "n": 128, "mode": "evicted", "rate": "after_warmup"},  # its rate after the warm-up
        {"setting": "<setting>", "model": ..., "gpu": ..., "campaign": "RUN/summary.json"},  # calls/s per replica
        ...]}

Paths are relative to the file. A setting's thinking (a budget) is part of its name: its calls cost
what its rates say.

A probe point gives G2's rate, over its window, unless its window never opened or `max_s` cut it off
(`window_opened`, `window_complete`): then its rate counts the ramp, or too few calls, and sizing
refuses it. For such slow points an entry chooses the rate after the warm-up (`"rate":
"after_warmup"`), which the record then shows. Refusing, not warning: a warning in a table that is
read later is lost, and the choice belongs in the sizing file.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from autonmi.demo.config import Benchmark


def setting_from_summary(path: Path) -> dict:
    """The work per agent a campaign measured: model calls, simulations and their mean duration."""
    s = json.loads(path.read_text())
    bench = Benchmark.from_dict(s["params"]["benchmark"])
    r = s["results"]
    agents = bench.agents
    sims = r["simulations"] / agents
    return {
        "calls_per_agent": r["model_calls"] / agents,
        "sims_per_agent": sims,
        "sim_mean_s": r["simulation_core_s"] / r["simulations"] if r["simulations"] else bench.sim_mean_s,
        "prompt_tokens_per_call": r["prompt_tokens"] / r["model_calls"] if r["model_calls"] else None,
        "completion_tokens_per_call": r["completion_tokens"] / r["model_calls"] if r["model_calls"] else None,
        "source": f"{s.get('run_id', path.parent.name)} ({agents} agents)",
    }


def rate_of(entry: dict, base: Path) -> tuple[float, str]:
    """A rate's calls/s per replica, and where it comes from."""
    if "calls_per_s" in entry:
        return float(entry["calls_per_s"]), entry.get("source", "")
    if "probe" in entry:
        d = json.loads((base / entry["probe"]).read_text())
        want = {k: entry[k] for k in ("n", "mode", "think_budget") if k in entry}
        found = [p for p in d["points"] if all(p.get(k) == v for k, v in want.items())]
        if len(found) != 1:
            raise ValueError(f"{entry['probe']}: {len(found)} points match {want}")
        p = found[0]
        source = entry.get("source") or f"{d.get('label') or entry['probe']}, {p['mode']}, N={p['n']}"
        where = f"{entry['probe']}, {p['mode']} N={p['n']}"
        if entry.get("rate") == "after_warmup":
            if p.get("calls_per_s_after_warmup") is None:
                raise ValueError(f"{where}: no rate after the warm-up (its span was shorter than the window's minimum)")
            return p["calls_per_s_after_warmup"], source if "source" in entry else source + ", after warm-up"
        if not p.get("window_opened", True) or not p.get("window_complete", True):
            why = "never opened" if not p.get("window_opened", True) else "was cut off at max_s"
            raise ValueError(
                f'{where}: its window {why}; give "rate": "after_warmup" to size from the rate after the warm-up'
            )
        return p["calls_per_s"], source
    if "campaign" in entry:
        s = json.loads((base / entry["campaign"]).read_text())
        replicas = s["hosts"][0]["fleet"]["replicas"]
        return s["results"]["model_calls_per_s"] / replicas, entry.get("source") or s.get("run_id", entry["campaign"])
    raise ValueError(f"a rate needs calls_per_s, probe or campaign: {entry}")


def size(spec: dict, base: Path, agents: int, times: list[float]) -> list[dict]:
    """One row per rate: the setting's work, the rate, and GPUs and cores per target time."""
    settings = {}
    for name, s in spec["settings"].items():
        d = setting_from_summary(base / s["summary"]) if "summary" in s else {}
        d.update({k: v for k, v in s.items() if k != "summary"})
        settings[name] = d
    rows = []
    for e in spec["rates"]:
        st = settings[e["setting"]]
        rate, source = rate_of(e, base)
        per_replica = int(e.get("gpus_per_replica", 1))
        calls = agents * st["calls_per_agent"]
        core_s = agents * st["sims_per_agent"] * st["sim_mean_s"]
        row = {
            "setting": e["setting"],
            "model": e["model"],
            "gpu": e.get("gpu", ""),
            "contexts": e.get("contexts", ""),
            "gpus_per_replica": per_replica,
            "calls_per_agent": round(st["calls_per_agent"], 2),
            "model_calls": round(calls),
            "calls_per_s_per_replica": round(rate, 2),
            "gpu_hours": round(calls / rate * per_replica / 3600, 1),
            "simulation_core_hours": round(core_s / 3600, 1),
            "rate_source": source,
            "setting_source": st.get("source", ""),
        }
        for t in times:
            row[f"gpus_{int(t)}s"] = math.ceil(calls / (t * rate)) * per_replica
            row[f"cores_{int(t)}s"] = math.ceil(core_s / t)
        rows.append(row)
    return rows


def label(t: float) -> str:
    return f"{t / 3600:g} h" if t >= 3600 else f"{t / 60:g} min"


def markdown(rows: list[dict], agents: int, times: list[float]) -> str:
    cols = " | ".join(f"GPUs in {label(t)} | cores in {label(t)}" for t in times)
    head = (
        "| Setting | Model | Contexts | GPUs per replica | Model calls per agent | Calls/s per replica | GPU-hours |"
        f" {cols} | Rate from |"
    )
    out = [f"For {agents:,} agents.", "", head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        per_t = " | ".join(f"{r[f'gpus_{int(t)}s']} | {r[f'cores_{int(t)}s']}" for t in times)
        out.append(
            f"| {r['setting']} | {r['model']} | {r['contexts']} | {r['gpus_per_replica']} | {r['calls_per_agent']} |"
            f" {r['calls_per_s_per_replica']} | {r['gpu_hours']} | {per_t} | {r['rate_source']} |"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", help="the sizing file (JSON)")
    p.add_argument("--agents", type=int, default=100_000)
    p.add_argument("--times", type=lambda s: [float(x) for x in s.split(",")], default=[3600.0, 1800.0])
    p.add_argument("--out", default=None, help="write the table here (Markdown), and the rows beside it (JSON)")
    a = p.parse_args(argv)
    path = Path(a.spec)
    rows = size(json.loads(path.read_text()), path.parent, a.agents, a.times)
    text = markdown(rows, a.agents, a.times)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

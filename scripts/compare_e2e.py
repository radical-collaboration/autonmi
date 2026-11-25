"""The demo and the framework side by side, end to end (Dragon, vLLM), from the runs' own files.

    python scripts/compare_e2e.py DEMO_RUN FRAMEWORK_RUN [DEMO_FLEET FRAMEWORK_FLEET]   # Markdown, then JSON

Each side's numbers come from its own records: the demo's `summary.json` (its launcher's measurements,
its `vllm.json`), the framework's `summary.json`, `MiniApp` report, populations, rows, `vllm/vllm.json`.
GPU use comes from each fleet's `gpu.csv` (nvidia-smi every second), over the run's own window.
"""

from __future__ import annotations

import csv
import datetime as dt
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return xs[k]


def time_v(path: Path) -> dict:
    out = {}
    try:
        text = path.read_text()
    except OSError:
        return out
    for key, pat in (
        ("rss_kb", r"Maximum resident set size \(kbytes\): (\d+)"),
        ("user_s", r"User time \(seconds\): ([\d.]+)"),
        ("sys_s", r"System time \(seconds\): ([\d.]+)"),
    ):
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    return out


def vllm_series(path: Path) -> dict:
    """KV cache use and requests running, over the run, from the sampler's series (all servers)."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    kv, running, waiting = [], [], []
    for s in raw.get("series", {}).values():
        kv += [v for v in s.get("kv_cache_usage_perc", []) if v is not None]
        running += [v for v in s.get("num_requests_running", []) if v is not None]
        waiting += [v for v in s.get("num_requests_waiting", []) if v is not None]
    return {
        "kv_cache_mean_percent": round(100 * st.mean(kv), 1) if kv else None,
        "kv_cache_max_percent": round(100 * max(kv), 1) if kv else None,
        "running_mean": round(st.mean(running), 1) if running else None,
        "waiting_max": max(waiting) if waiting else None,
    }


def gpu_busy(fleet: Path | None, t0: float, t1: float) -> dict:
    if fleet is None or not (fleet / "gpu.csv").exists():
        return {}
    util: dict[str, list] = {}
    with open(fleet / "gpu.csv") as f:
        for row in csv.reader(f):
            try:
                t = dt.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            except (ValueError, IndexError):
                continue
            if t0 <= t <= t1:
                util.setdefault(row[1].strip(), []).append(float(row[2]))
    return {g: round(st.mean(v), 1) for g, v in sorted(util.items()) if v}


def demo(run: Path, fleet: Path | None) -> dict:
    s = json.loads((run / "summary.json").read_text())
    r, v = s["results"], s.get("vllm_counters_delta") or {}

    def vsum(name):
        return int(sum(d.get(f"vllm:{name}", 0) for d in v.values()))

    hosts = s.get("hosts") or []
    t0 = min(h["t0"] for h in hosts) if hosts else None
    tts = (s.get("characterization") or {}).get("time_to_solution_s") or r["wall_s"]
    queries, hits = vsum("prefix_cache_queries_total"), vsum("prefix_cache_hits_total")
    waits = r.get("model_admission_wait_s") or {}
    raw = sorted(glob.glob(str(run / "**" / "vllm.json"), recursive=True))
    return {
        "verified": f"{s['verification']['verified']:,} of {s['verification']['agents']:,}",
        "checks_failed": [k for k, ok in (s.get("checks") or {}).items() if not ok]
        if isinstance(s.get("checks"), dict)
        else [c["name"] for c in s.get("checks", []) if not c.get("ok")],
        "time_to_solution_s": round(tts, 1),
        "model_calls": r["model_calls"],
        "model_calls_per_agent": round(r["model_calls"] / s["verification"]["agents"], 2),
        "simulations": r["simulations"],
        "calls_per_s": round(r["model_calls"] / tts, 2),
        "sims_per_s": round(r["simulations"] / tts, 2),
        "prompt_tokens": r.get("prompt_tokens"),
        "completion_tokens": r.get("completion_tokens"),
        "server_requests": vsum("request_success_total"),
        "server_prompt_tokens": vsum("prompt_tokens_total"),
        "server_generated_tokens": vsum("generation_tokens_total"),
        "prefix_cache_hit_percent": round(100 * hits / queries, 1) if queries else None,
        "preemptions": vsum("num_preemptions_total"),
        "admission_wait_p50_p90_s": [waits.get("p50"), waits.get("p90")],
        **(vllm_series(Path(raw[0])) if raw else {}),
        "gpu_util_mean_percent": gpu_busy(fleet, t0, t0 + tts) if t0 else s.get("gpu"),
        **{k: v for k, v in time_v(run.parent / f"{run.name}.time").items()},
    }


def framework(run: Path, fleet: Path | None) -> dict:
    s = json.loads((run / "summary.json").read_text())
    pops = [json.loads(p.read_text()) for p in sorted(run.glob("populations/p*/population.json"))]
    rows = [json.loads(line) for p in sorted(run.glob("app/agents-p*.jsonl")) for line in p.read_text().splitlines()]
    tts = max(p["wall_s"] for p in pops)
    t0 = min(r["t_start"] for r in rows if r.get("t_start")) if rows else None
    fg, sv = s.get("flowgentic_export") or {}, s.get("model_servers") or {}
    queries, hits = sv.get("prefix_cache_queries"), sv.get("prefix_cache_hits")
    waits = [r.get("model_wait_s", 0) / max(1, r.get("model_calls", 1)) for r in rows]
    verified = next((c["detail"] for c in s["checks"] if c["name"] == "every_agent_finishes_and_verifies"), {})
    return {
        "verified": f"{verified.get('verified', '?'):,} of {s['agents']:,}" if isinstance(verified, dict) else "?",
        "checks_failed": [c["name"] for c in s["checks"] if not c["ok"]],
        "time_to_solution_s": round(tts, 1),
        "model_calls": s["model_calls"],
        "model_calls_per_agent": round(s["model_calls"] / s["agents"], 2),
        "simulations": s["simulations"],
        "calls_per_s": round(s["model_calls"] / tts, 2),
        "sims_per_s": round(s["simulations"] / tts, 2),
        "prompt_tokens": fg.get("input_tokens"),
        "completion_tokens": fg.get("output_tokens"),
        "server_requests": sv.get("requests"),
        "server_prompt_tokens": sv.get("prompt_tokens"),
        "server_generated_tokens": sv.get("generation_tokens"),
        "prefix_cache_hit_percent": round(100 * hits / queries, 1) if queries else None,
        "preemptions": sv.get("preemptions"),
        "admission_wait_p50_p90_s": [round(pct(waits, 50), 3), round(pct(waits, 90), 3)] if waits else None,
        **vllm_series(run / "vllm" / "vllm.json"),
        "gpu_util_mean_percent": gpu_busy(fleet, t0, t0 + tts) if t0 else None,
        **{k: v for k, v in time_v(run.parent / f"{run.name}.time").items()},
    }


def main(argv):
    d_run, f_run = Path(argv[1]), Path(argv[2])
    d_fleet = Path(argv[3]) if len(argv) > 3 else None
    f_fleet = Path(argv[4]) if len(argv) > 4 else None
    d, f = demo(d_run, d_fleet), framework(f_run, f_fleet)
    print("| | demo | framework |\n|---|---|---|")
    for k in list(d) + [k for k in f if k not in d]:
        print(f"| {k} | {d.get(k)} | {f.get(k)} |")
    print(json.dumps({"demo": d, "framework": f}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv)

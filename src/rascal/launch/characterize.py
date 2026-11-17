"""The characterization harness: where a run's time went, from its raw records.

Pure functions over what the agent processes and the samplers wrote, so they can be tested without
a run and rerun on old runs:

- `lower_bounds`: time to solution's lower bounds (simulation core-seconds over workers, model
  calls over the fleet's rate, the longest agent's own chain of simulations);
- `throughput_over_time`: agents finished, model calls and simulations per second, in bins;
- `merged_probe`: a probe of the agent processes (the admission gates), summed over processes;
- `vllm_summary`, `vllm_over_time`: the model servers' own counters, per replica;
- `prefix_cache`: per call, whether the agent's context was still in its replica's prefix cache,
  after a simulation and after a quick tool, and what an evicted context cost;
- `working_set`: how many agents' contexts a replica keeps, against how many are routed to it;
- `bottleneck`: what ran out first.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

from rascal.telemetry import percentiles

BLOCK = 16  # vLLM's KV block, in tokens: the prefix cache keeps whole blocks
GAP_EDGES = (0, 5, 15, 30, 60, 120, 300, math.inf)


def _bin(t: float, t0: float, step: float) -> int:
    return int((t - t0) // step)


def counts_per_bin(times, t0: float, step: float, nbins: int) -> list[int]:
    out = [0] * nbins
    for t in times:
        b = _bin(t, t0, step)
        if 0 <= b < nbins:
            out[b] += 1
        elif b >= nbins and nbins:
            out[-1] += 1
    return out


def throughput_over_time(t0: float, t1: float, step: float, agents_end, calls_end, sims_end) -> dict:
    """Agents finished, model calls and simulations completed per second, in bins of `step` seconds."""
    nbins = max(1, math.ceil((t1 - t0) / step))

    def per_s(xs) -> list[float]:
        return [round(c / step, 3) for c in counts_per_bin(xs, t0, step, nbins)]

    return {
        "step_s": step,
        "t_s": [round(b * step, 1) for b in range(nbins)],
        "agents_done_per_s": per_s(agents_end),
        "model_calls_per_s": per_s(calls_end),
        "simulations_per_s": per_s(sims_end),
    }


def merged_probe(raw_dir: Path, processes: int, t0: float, step: float, name: str) -> dict | None:
    """A probe's samples summed over the agent processes: the last sample of each process in each bin."""
    rows: dict[int, list[float]] = {}
    width = None
    for i in range(processes):
        f = Path(raw_dir) / f"states-{i}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        values = (s.get("probes") or {}).get(name)
        if not values:
            continue
        last: dict[int, list] = {}
        for t, v in zip(s["t"], values):
            if v is not None:
                last[_bin(t, t0, step)] = v
        for b, v in last.items():
            width = len(v)
            acc = rows.setdefault(b, [0] * width)
            for j, x in enumerate(v):
                acc[j] += x
    if not rows:
        return None
    bins = sorted(b for b in rows if b >= 0)
    return {"t_s": [b * step for b in bins], "values": [rows[b] for b in bins]}


def gates_over_time(probe: dict | None, replicas: int) -> dict | None:
    """The gates probe (`Fleet.gate_snapshot`) as tokens, requests in flight and requests waiting per replica."""
    if not probe:
        return None
    vals = probe["values"]
    return {
        "t_s": probe["t_s"],
        "tokens_in_flight": [[v[r] for v in vals] for r in range(replicas)],
        "requests_in_flight": [[v[replicas + r] for v in vals] for r in range(replicas)],
        "requests_waiting": [[v[2 * replicas + r] for v in vals] for r in range(replicas)],
    }


# --- the model servers' counters --------------------------------------------------------------------

GAUGE_KEYS = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
RATE_KEYS = (
    "prompt_tokens_total",
    "request_prefill_kv_computed_tokens_sum",
    "generation_tokens_total",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
)


def _window(series: dict, t0: float, t1: float) -> list[int]:
    return [k for k, t in enumerate(series["t"]) if t0 <= t <= t1]


def _gauge(series: dict, name: str, ks: list[int]) -> list[float]:
    return [series[name][k] for k in ks if series[name][k] is not None]


def _delta(series: dict, name: str, k0: int, k1: int) -> float | None:
    a, b = series[name][k0], series[name][k1]
    if a is None or b is None:
        return None
    return b - a


def vllm_summary(raw: dict | None, t0: float, t1: float) -> dict | None:
    """Per replica, over the run: requests running and waiting, KV cache use, token rates, prefix hits."""
    if not raw:
        return None
    out = {}
    for url, s in raw["series"].items():
        ks = _window(s, t0, t1)
        if len(ks) < 2:
            out[url] = {"samples": len(ks)}
            continue
        # the counters from the last sample before the run to the first after it
        k0 = max([k for k, t in enumerate(s["t"]) if t <= t0], default=ks[0])
        k1 = min([k for k, t in enumerate(s["t"]) if t >= t1], default=ks[-1])
        span = s["t"][k1] - s["t"][k0] or 1.0
        running, waiting, kv = (_gauge(s, g, ks) for g in GAUGE_KEYS)
        d = {c: _delta(s, c, k0, k1) for c in s if c != "t" and c.endswith(("_total", "_sum"))}
        queries, hits = d.get("prefix_cache_queries_total"), d.get("prefix_cache_hits_total")
        out[url] = {
            "samples": len(ks),
            "running": percentiles(running, ps=(50, 90)),
            "waiting": percentiles(waiting, ps=(50, 90)),
            "busy_share": round(sum(1 for x in running if x > 0) / len(running), 4) if running else None,
            "waiting_share": round(sum(1 for x in waiting if x > 0) / len(waiting), 4) if waiting else None,
            "kv_cache_usage": percentiles(kv, ps=(50, 90)),
            "prompt_tokens": d.get("prompt_tokens_total"),
            "prompt_tokens_computed": d.get("request_prefill_kv_computed_tokens_sum"),
            "generation_tokens": d.get("generation_tokens_total"),
            "requests": d.get("request_success_total"),
            "preemptions": d.get("num_preemptions_total"),
            "prefix_hit_rate": round(hits / queries, 4) if queries else None,
            "prompt_tokens_per_s": round((d.get("prompt_tokens_total") or 0) / span, 1),
            "computed_prompt_tokens_per_s": round((d.get("request_prefill_kv_computed_tokens_sum") or 0) / span, 1),
            "generation_tokens_per_s": round((d.get("generation_tokens_total") or 0) / span, 1),
        }
    return out


def vllm_over_time(raw: dict | None, t0: float, t1: float, step: float) -> dict | None:
    """Per replica, in bins: requests running and waiting and KV use (means), token rates and prefix hits."""
    if not raw:
        return None
    nbins = max(1, math.ceil((t1 - t0) / step))
    out = {"step_s": step, "t_s": [round(b * step, 1) for b in range(nbins)], "replicas": {}}
    for url, s in raw["series"].items():
        acc = {k: [[] for _ in range(nbins)] for k in GAUGE_KEYS}
        rate = {k: [0.0] * nbins for k in RATE_KEYS}
        for k in range(len(s["t"])):
            b = _bin(s["t"][k], t0, step)
            if 0 <= b < nbins:
                for g in GAUGE_KEYS:
                    if s[g][k] is not None:
                        acc[g][b].append(s[g][k])
            # a counter's increase between two samples goes to the bin of their midpoint
            m = _bin((s["t"][k - 1] + s["t"][k]) / 2, t0, step) if k else -1
            if 0 <= m < nbins:
                for c in RATE_KEYS:
                    a, z = s[c][k - 1], s[c][k]
                    if a is not None and z is not None:
                        rate[c][m] += z - a
        r = {g: [round(sum(v) / len(v), 3) if v else None for v in acc[g]] for g in GAUGE_KEYS}
        for c in RATE_KEYS:
            r[c + "_per_s"] = [round(x / step, 1) for x in rate[c]]
        q, h = rate["prefix_cache_queries_total"], rate["prefix_cache_hits_total"]
        r["prefix_hit_rate"] = [round(hh / qq, 3) if qq else None for qq, hh in zip(q, h)]
        out["replicas"][url] = r
    return out


# --- the prefix cache, per call ------------------------------------------------------------------------


def _p50(xs):
    xs = sorted(xs)
    return round(xs[len(xs) // 2], 4) if xs else None


def _group(c: dict, idx: list[int], slack: int) -> dict | None:
    if not idx:
        return None
    prompt, cached, prev, service = c["prompt"], c["cached"], c["prev_prompt"], c["service"]
    p = sum(prompt[i] for i in idx)
    out = {
        "calls": len(idx),
        "prompt_tokens_mean": round(p / len(idx), 1),
        "cached_share": round(sum(cached[i] for i in idx) / p, 4) if p else None,
        "service_s_p50": _p50([service[i] for i in idx]),
    }
    with_prev = [i for i in idx if prev[i] >= 0]
    if with_prev:
        kept = [i for i in with_prev if cached[i] >= prev[i] - slack]
        evicted = [i for i in with_prev if cached[i] < prev[i] - slack]
        recomputed = [prompt[i] - cached[i] for i in evicted]
        out |= {
            "gap_s_p50": _p50([c["gap"][i] for i in with_prev]),
            "context_kept_share": round(len(kept) / len(with_prev), 4),
            "evicted": len(evicted),
            "recomputed_tokens_evicted_mean": round(sum(recomputed) / len(recomputed), 1) if recomputed else None,
            "recomputed_tokens_kept_mean": round(sum(prompt[i] - cached[i] for i in kept) / len(kept), 1)
            if kept
            else None,
            "service_s_p50_kept": _p50([service[i] for i in kept]),
            "service_s_p50_evicted": _p50([service[i] for i in evicted]),
        }
    return out


def prefix_cache(calls: dict, cache_reported: int, slack: int = 2 * BLOCK) -> dict:
    """Whether each call found its agent's context in the replica's prefix cache.

    A call kept its context when the server found at least the agent's previous prompt in its
    prefix cache (less `slack` tokens: the cache keeps whole blocks, and the last token is always
    computed). Calls are grouped by what came before them: a simulation (the agent waited, maybe
    suspended), another tool (a quick one), or nothing (a first call, which shares only the system
    prompt and tools with other agents). After a simulation, the share kept is given by the gap
    since the agent's previous call.
    """
    n = len(calls.get("prompt", ()))
    if not n or not cache_reported:
        return {"reported": False, "calls": n}
    prev, after_sim, gap = calls["prev_prompt"], calls["after_sim"], calls["gap"]
    first = [i for i in range(n) if prev[i] < 0]
    sim = [i for i in range(n) if prev[i] >= 0 and after_sim[i]]
    other = [i for i in range(n) if prev[i] >= 0 and not after_sim[i]]
    p = sum(calls["prompt"])
    by_gap = []
    for lo, hi in pairwise(GAP_EDGES):
        idx = [i for i in sim if lo <= gap[i] < hi]
        if idx:
            kept = sum(1 for i in idx if calls["cached"][i] >= prev[i] - slack)
            by_gap.append(
                {
                    "gap_s": [lo, None if hi == math.inf else hi],
                    "calls": len(idx),
                    "context_kept_share": round(kept / len(idx), 4),
                }
            )
    out = {
        "reported": True,
        "calls": n,
        "cached_share": round(sum(calls["cached"]) / p, 4) if p else None,
        "first_calls": _group(calls, first, slack),
        "after_simulation": _group(calls, sim, slack),
        "after_other_tool": _group(calls, other, slack),
        "after_simulation_by_gap": by_gap,
    }
    if len(calls.get("resident", ())) == n:  # the cache admission: residents' calls and newcomers'
        res = [i for i in range(n) if calls["resident"][i]]
        new = [i for i in range(n) if not calls["resident"][i]]
        out["by_admission"] = {
            name: (_group(calls, idx, slack) or {}) | {"wait_s_p50": _p50([calls["wait"][i] for i in idx])}
            for name, idx in (("resident", res), ("newcomer", new))
            if idx
        }
    return out


def working_set(agents: int, replicas: int, calls: dict, kv_tokens: int | None, vllm: dict | None, wall: float) -> dict:
    """How many agents' contexts a replica can keep, against the agents routed to it.

    An agent's context while it waits is the prompt and reply of its last call. A replica's KV cache
    of `kv_tokens` holds about `kv_tokens / context` such contexts. Its turnover time is how long the
    cache takes to write that many new tokens (computed prompt tokens and generated ones): under
    least-recently-used eviction, a context idle for longer than that is likely gone.
    """
    ctx = [
        p + c
        for p, c, s, q in zip(calls["prompt"], calls["completion"], calls["after_sim"], calls["prev_prompt"])
        if s and q >= 0
    ]
    if not ctx:
        ctx = [p + c for p, c in zip(calls.get("prompt", ()), calls.get("completion", ()))]
    mean = sum(ctx) / len(ctx) if ctx else None
    out = {
        "agents_per_replica": round(agents / replicas, 1),
        "kv_cache_tokens_per_replica": kv_tokens,
        "context_tokens_mean": round(mean, 1) if mean else None,
        "context_tokens_p90": percentiles(ctx, ps=(90,))["p90"] if ctx else None,
        "agents_whose_context_fits": int(kv_tokens / mean) if kv_tokens and mean else None,
    }
    if vllm and kv_tokens and wall:
        rates = [
            ((v.get("prompt_tokens_computed") or 0) + (v.get("generation_tokens") or 0)) / wall for v in vllm.values()
        ]
        rate = sum(rates) / len(rates) if rates else 0
        if rate:
            out["kv_write_tokens_per_s"] = round(rate, 1)
            out["kv_turnover_s"] = round(kv_tokens / rate, 1)
    return out


# --- bounds and what ran out first ----------------------------------------------------------------------


def lower_bounds(wall: float, sim_core_s: float, workers: int, model_calls: int, replicas: int,
                 replica_rate: float | None, chains: list[float]) -> dict:  # fmt: skip
    """Time to solution's lower bounds, and which binds.

    The model's bound takes the fleet's rate as given (`replica_rate`, measured apart); a bound above
    the wall time means that rate underestimates what the replicas served in this run, so it is
    listed in `over_wall` and does not bind.
    """
    bounds = {
        "simulations_s": round(sim_core_s / workers, 1) if workers else None,
        "model_s": round(model_calls / (replicas * replica_rate), 1) if replica_rate and replicas else None,
        "longest_agent_chain_s": round(max(chains), 1) if chains else None,
    }
    known = {k: v for k, v in bounds.items() if v}
    valid = {k: v for k, v in known.items() if v <= wall}
    binding = max(valid, key=valid.get) if valid else None
    return {
        **bounds,
        "replica_rate_calls_per_s": replica_rate,
        "binding": binding,
        "wall_over_bound": round(wall / valid[binding], 3) if binding else None,
        "over_wall": sorted(k for k in known if k not in valid),
    }


def bottleneck(wall: float, compute: list[dict], hosts: list[dict], vllm: dict | None, bounds: dict) -> dict:
    """What ran out first: each resource's pressure (0 to 1), and the most pressed.

    - workers: their busy share of the wall time;
    - model servers: the most of the share of time requests waited at a server and the KV cache's
      use by running requests (p90), as the servers report them; the model bound over the wall time
      is evidence only, since it rests on a rate measured apart;
    - admission: the share of time a replica's admission queue held a request (the busiest);
    - agent processes: their CPU, in cores (the busiest), with the loop lag as evidence.
    """
    workers = sum(c.get("workers") or 0 for c in compute)
    busy = sum(c.get("worker_busy_s") or 0 for c in compute)
    sim_queue = [c["queue_s"]["p50"] for c in compute if c.get("queue_s")]
    pressure: dict[str, dict] = {
        "simulation_workers": {
            "pressure": round(busy / (workers * wall), 3) if workers and wall else None,
            "simulation_queue_s_p50": max(sim_queue) if sim_queue else None,
        }
    }
    if vllm:
        waiting = [v.get("waiting_share") or 0 for v in vllm.values()]
        kv = [(v.get("kv_cache_usage") or {}).get("p90") or 0 for v in vllm.values()]
        model_bound = (bounds.get("model_s") or 0) / wall if wall else 0
        pressure["model_servers"] = {
            "pressure": round(max(max(waiting, default=0), max(kv, default=0)), 3),
            "waiting_share_max": max(waiting, default=None),
            "kv_cache_usage_p90_max": max(kv, default=None),
            "model_bound_over_wall": round(model_bound, 3),
            "busy_share_min": min((v.get("busy_share") or 0 for v in vllm.values()), default=None),
        }
    blocked = [g.get("blocked_share") or 0 for h in hosts for g in h["fleet"].get("gates", [])]
    pressure["admission_cap"] = {"pressure": round(max(blocked, default=0), 3)}
    cpu = [(h["process"].get("cpu_share_of_wall") or 0) for h in hosts]
    lag = [(h.get("loop_lag") or {}).get("time_weighted_p99_ms") for h in hosts]
    pressure["agent_processes"] = {
        "pressure": round(min(max(cpu, default=0), 1.0), 3),
        "cpu_cores_max": max(cpu, default=None),
        "loop_lag_p99_ms_max": max((x for x in lag if x is not None), default=None),
    }
    ranked = sorted(pressure, key=lambda k: pressure[k]["pressure"] or 0, reverse=True)
    return {"first": ranked[0], "ranked": ranked, "resources": pressure}

"""The campaign: start the components in order, run the agents, verify, rank, report, tear down.

Order: the store (RaDEX on a Dragon dictionary), the MCP reference-data servers, the tool services,
the model fleet (checked, not started: vLLM runs as a separate GPU job reached over HTTP), then the
agent processes. Each component reports ready before the next starts. The agents start together on
one signal; the campaign's wall time runs from that signal to the last agent process's report.

Placement, when the runtime spans several nodes: the MCP servers, the tool services and the shared
queues stay on the launcher's node (the services reach the servers on 127.0.0.1); the agent
processes are spread over the nodes in contiguous blocks (`assign_hosts`), each with its reply queue
on its node, and each runs its simulations on its own node's workers.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import socket
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from autonmi.demo.config import Benchmark, HostConfig, ModelConfig
from autonmi.demo.host.agent_host import host_main
from autonmi.demo.launch import characterize as ch
from autonmi.demo.launch.runtime import DragonRuntime, LocalRuntime, assign_hosts
from autonmi.demo.launch.verify import differing_reports, rank, read_reports, reports_from_rows, verify
from autonmi.demo.store import forget_store, open_store
from autonmi.demo.telemetry import CATEGORY, STATE_NAMES, percentiles
from autonmi.demo.telemetry.live import LiveConfig
from autonmi.demo.telemetry.vllm import VllmSampler, kv_capacity
from autonmi.demo.toolservice.mcp_server import cpu_s, start_servers, stop_servers
from autonmi.demo.toolservice.service import pack, service_main


@dataclass
class LaunchConfig:
    run_id: str
    run_dir: str
    runtime: str = "local"  # local or dragon
    bench: Benchmark = field(default_factory=Benchmark)
    model: ModelConfig = field(default_factory=ModelConfig)
    processes: int = 2
    workers: int | None = None  # per agent process
    managers: int = 4
    manager_gib: float = 2.0
    # The 100K start (MTU-120): on a node with 80 busy workers, a service got through about 650 lookups/s
    # and a server about 1,350/s; 4 servers and 8 services answered 100,000 lookups in 21 s, and one
    # service alone timed out.
    mcp_servers: int = 4  # MCP server processes; each service's clients take them in turn
    toolservices: int = 8  # tool-service processes, at most one per agent process; process i uses service i mod S
    mcp_clients: int = 8  # per service, at least one per server
    mcp_per_client: int = 16
    start_batch: int = 100
    start_interval_s: float = 0.5
    endpoints_file: str | None = None  # written by the GPU job: one base URL per line
    api_key_file: str | None = None
    stop_file: str | None = None  # touched at the end, so the GPU job ends
    gpu_log: str | None = None  # nvidia-smi samples written by the GPU job
    model_wait_s: float = 1800.0
    timeout_s: float = 7200.0
    label: str = ""
    replica_rate: float | None = None  # model calls/s one replica serves (G2), for the model's lower bound
    vllm_interval_s: float = 2.0  # how often the model servers' counters are read
    step_s: float = 5.0  # bins of the time series in the summary
    keep_conversations: int = 0  # agents 0..k-1 write their conversations to raw/ (for `autonmi.demo.launch.rate`)
    live: LiveConfig | None = None  # stream each agent process's telemetry to the live dashboard


class ComponentFailed(RuntimeError):
    pass


class Control:
    """Reads the control queue: `(kind, ...)` messages from the tool service and the agent processes."""

    def __init__(self, q) -> None:
        self.q = q
        self.log: list[tuple] = []

    async def expect(self, kind: str, count: int, timeout: float) -> list[tuple]:
        import queue as _queue

        got: list[tuple] = []
        end = time.monotonic() + timeout
        while len(got) < count:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"waited {timeout:.0f} s for {count} {kind!r}, got {len(got)}")
            try:
                msg = await asyncio.to_thread(self.q.get, True, min(left, 5.0))
            except _queue.Empty:
                continue
            except Exception as exc:
                if "Empty" in type(exc).__name__:
                    continue
                raise
            self.log.append((msg[0], time.time()))
            if msg[0].endswith("-failed"):
                raise ComponentFailed(f"{msg[0]} {msg[1:]}"[:5000])
            if msg[0] == kind:
                got.append(msg)
            else:
                print(f"control: unexpected {msg[0]} while waiting for {kind}", flush=True)
        return got


def http_get(url: str, timeout: float = 10.0, key: str | None = None) -> str:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def vllm_counters(url: str, key: str | None) -> dict:
    """vLLM's Prometheus counters and gauges, summed over labels."""
    try:
        text = http_get(url.rstrip("/") + "/metrics", key=key)
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:200]}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name, _, value = line.rpartition(" ")
        name = name.split("{", 1)[0]
        if name.endswith(("_bucket", "_created")):
            continue
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            pass
    return out


def _healthy(url: str) -> bool:
    try:
        http_get(url.rstrip("/") + "/health", timeout=5)
        return True
    except Exception:  # noqa: BLE001
        return False


async def wait_models(cfg: LaunchConfig) -> dict:
    """The fleet's endpoints, ready: read from the GPU job's file, then each `/health` answers 200.

    The file is read again until all its servers answer, so a file left by an earlier model job, or
    one rewritten by a job that was requeued while it started, does not hold the campaign up.
    """
    model = cfg.model
    if model.kind != "openai":
        return {"kind": model.kind}
    end = time.monotonic() + cfg.model_wait_s
    if not model.endpoints:
        if not cfg.endpoints_file:
            raise ValueError("an openai fleet needs endpoints or an endpoints file")
        path = Path(cfg.endpoints_file)
        while True:
            urls = [line.strip() for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
            if urls and all([await asyncio.to_thread(_healthy, u) for u in urls]):
                model.endpoints = urls
                break
            if time.monotonic() > end:
                raise TimeoutError(f"no healthy servers in {path} after {cfg.model_wait_s} s (last read: {urls})")
            await asyncio.sleep(5)
    if cfg.api_key_file:
        model.api_key = Path(cfg.api_key_file).read_text().strip()
    info = {}
    for url in model.endpoints:
        t = time.monotonic()
        while True:
            try:
                http_get(url.rstrip("/") + "/health", timeout=5)
                break
            except Exception:  # noqa: BLE001
                if time.monotonic() > end:
                    raise TimeoutError(f"{url} not healthy after {cfg.model_wait_s} s") from None
                await asyncio.sleep(5)
        try:
            version = json.loads(http_get(url.rstrip("/") + "/version")).get("version")
        except Exception:  # noqa: BLE001
            version = None
        info[url] = {"waited_s": round(time.monotonic() - t, 1), "vllm": version}
    return info


def gpu_summary(path: str | None, t0: float, t1: float) -> dict | None:
    """From `nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1`."""
    if not path or not Path(path).exists():
        return None
    from datetime import datetime

    util: dict[str, list[float]] = {}
    mem: dict[str, list[float]] = {}
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            gpu, u, m = parts[1], float(parts[2]), float(parts[3])
        except ValueError:
            continue
        if t0 <= ts <= t1:
            util.setdefault(gpu, []).append(u)
            mem.setdefault(gpu, []).append(m)
    return {
        gpu: {
            "samples": len(us),
            "utilization_mean_percent": round(sum(us) / len(us), 1),
            "utilization_p50_percent": sorted(us)[len(us) // 2],
            "busy_share": round(sum(1 for u in us if u > 0) / len(us), 3),
            "memory_used_max_mib": max(mem[gpu]),
        }
        for gpu, us in util.items()
        if us
    }


def merged_states(raw_dir: Path, processes: int, t0: float, step: float = 5.0) -> dict:
    """Agents in each state over time, summed over the agent processes, every `step` seconds."""
    rows: dict[int, list[int]] = {}
    for i in range(processes):
        f = raw_dir / f"states-{i}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        last: dict[int, list[int]] = {}
        for k, t in enumerate(s["t"]):
            last[int((t - t0) // step)] = [s[n][k] for n in STATE_NAMES]
        for b, counts in last.items():
            acc = rows.setdefault(b, [0] * len(STATE_NAMES))
            for j, c in enumerate(counts):
                acc[j] += c
    out = {"t_s": [], **{n: [] for n in STATE_NAMES}}
    for b in sorted(rows):
        out["t_s"].append(b * step)
        for j, n in enumerate(STATE_NAMES):
            out[n].append(rows[b][j])
    for cat in ("working", "waiting", "model_request"):
        names = [n for n, c in CATEGORY.items() if c == cat]
        out[cat] = [sum(out[n][k] for n in names) for k in range(len(out["t_s"]))]
    return out


def versions() -> dict:
    from importlib import metadata

    out = {"python": platform.python_version()}
    dists = (
        "flowgentic",
        "langgraph",
        "langchain-core",
        "langchain-openai",
        "mcp",
        "rhapsody-py",
        "dragonhpc",
        "numpy",
    )
    for dist in dists:
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    try:
        import rhapsody

        out["rhapsody_path"] = os.path.dirname(rhapsody.__file__)
    except ImportError:
        pass
    try:
        import radex

        out["radex_path"] = os.path.dirname(radex.__file__)
    except ImportError:
        pass
    out["autonmi_commit"] = os.environ.get("AUTONMI_COMMIT")
    out["rascal_commit"] = out["autonmi_commit"]  # the old key, for readers of earlier runs
    return out


def _sum(dicts: list[dict], key: str) -> float:
    return sum(d.get(key) or 0 for d in dicts)


def with_deadline(fn, timeout_s: float):
    """`fn()` in a daemon thread: its result, or TimeoutError after `timeout_s`. A call stuck in Dragon
    is left behind in its thread, and can't keep the process from exiting."""
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - handed to the caller
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise TimeoutError(f"no answer after {timeout_s:.0f} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def read_back_timeout(n: int) -> float:
    """At least 5 times a measured rate (10K reports in about 18 s on 2 nodes)."""
    return max(300.0, n / 200)


def read_back(spec: str, store, n: int, timeout_s: float) -> tuple[dict | None, str, list[str]]:
    """Every report, read back from the store: first with a fresh client (on RaDEX), then with the
    launcher's own. Launchers have timed out on their first read with the client attached at start-up.
    Returns (reports or None, where they came from, the errors seen)."""
    errors: list[str] = []

    def fresh():
        forget_store(spec)
        return read_reports(open_store(spec), n)

    tries = [("store_original_client", lambda: read_reports(store, n))]
    if spec.startswith("radex:"):  # a memory store lives in this process: a fresh one would be empty
        tries.insert(0, ("store_fresh_client", fresh))
    for source, fn in tries:
        try:
            return with_deadline(fn, timeout_s), source, errors
        except Exception as exc:  # noqa: BLE001 - recorded, then the next way
            errors.append(f"{source}: {type(exc).__name__}: {exc}"[:300])
    return None, "agents_records", errors


async def run(cfg: LaunchConfig) -> dict:
    bench, model = cfg.bench, cfg.model
    n, p = bench.agents, cfg.processes
    if -(-n // p) > bench.agents_per_process:
        raise ValueError(f"{n} agents over {p} processes is more than {bench.agents_per_process} per process")
    run_dir = Path(cfg.run_dir)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    runtime = DragonRuntime(cfg.managers, cfg.manager_gib) if cfg.runtime == "dragon" else LocalRuntime()
    timeline: dict[str, float] = {"launch": time.time()}
    mcp_procs: list = []
    sampler = None
    summary: dict = {}
    t_go = t_done = None
    try:
        # 1. the store
        store_spec = await runtime.start_store()
        store = open_store(store_spec)
        timeline["store_ready"] = time.time()
        print(f"[launch] store ready: {runtime.describe()}", flush=True)

        # 2. the MCP servers
        mcp_procs, mcp_urls = await asyncio.to_thread(start_servers, cfg.mcp_servers, bench, raw_dir)
        timeline["mcp_ready"] = time.time()
        print(f"[launch] {len(mcp_urls)} MCP server(s) ready: {', '.join(mcp_urls)}", flush=True)

        # 3. the tool services, each for a share of the agent processes, each with clients on every server
        services = max(1, min(cfg.toolservices, p))
        head = runtime.head
        placed = assign_hosts(p, runtime.nodes)  # each agent process's node
        req_qs = [runtime.queue(8192, host=head) for _ in range(services)]
        reply_qs = [runtime.queue(4096, host=placed[i]) for i in range(p)]
        ctrl_q = runtime.queue(256, host=head)
        go_q = runtime.queue(p + 1, host=head)
        control = Control(ctrl_q)
        for k in range(services):
            turn = k % len(mcp_urls)
            svc_cfg = {
                "index": k,
                "mcp_urls": mcp_urls[turn:] + mcp_urls[:turn],  # so that the services' first clients differ
                "clients": max(cfg.mcp_clients, len(mcp_urls)),
                "per_client": cfg.mcp_per_client,
                "times_path": str(raw_dir / f"toolservice-{k}-times.npy"),
            }
            runtime.start(service_main, (svc_cfg, req_qs[k], reply_qs, ctrl_q), f"toolservice-{k}", host=head)
        await control.expect("service-ready", services, 120.0)
        timeline["service_ready"] = time.time()
        print(f"[launch] {services} tool service(s) ready", flush=True)

        # 4. the model fleet
        fleet_info = await wait_models(cfg)
        timeline["models_ready"] = time.time()
        print(f"[launch] model fleet ready: {fleet_info}", flush=True)
        vllm_before = {u: vllm_counters(u, model.api_key) for u in model.endpoints} if model.kind == "openai" else {}

        # 5. the agent processes
        share, extra = divmod(n, p)
        first = 0
        hosts = []
        for i in range(p):
            count = share + (i < extra)
            hosts.append(
                HostConfig(
                    index=i, first=first, count=count, bench=bench, model=model, store_spec=store_spec,
                    compute=runtime.compute, workers=cfg.workers, start_batch=cfg.start_batch,
                    start_interval_s=cfg.start_interval_s, raw_dir=str(raw_dir), cap_share=1.0 / p,
                    keep_conversations=cfg.keep_conversations, live=cfg.live,
                )
            )  # fmt: skip
            first += count
        for h in hosts:
            req_q = req_qs[h.index % services]
            runtime.start(
                host_main, (h, req_q, reply_qs[h.index], ctrl_q, go_q), f"agent-host-{h.index}", host=placed[h.index]
            )
        ready = await control.expect("host-ready", p, 900.0)
        timeline["hosts_ready"] = time.time()
        per_node = {node: placed.count(node) for node in runtime.nodes}
        print(f"[launch] {p} agent processes ready on {len(runtime.nodes)} node(s) {per_node}: "
              f"{[m[2] for m in ready]}", flush=True)  # fmt: skip

        # 6. the campaign, with the model servers' counters sampled throughout
        if model.kind == "openai":
            sampler = VllmSampler(model.endpoints, model.api_key, cfg.vllm_interval_s)
            sampler.start()
        t_go = time.time()
        for _ in range(p):
            go_q.put("go")
        print(f"[launch] go: {n} agents", flush=True)
        done = await control.expect("host-done", p, cfg.timeout_s)
        t_done = time.time()
        host_metrics = sorted((m[2] for m in done), key=lambda m: m["index"])
        for m in host_metrics:
            m["node"] = placed[m["index"]]
        print(f"[launch] all agents done in {t_done - t_go:.1f} s", flush=True)

        # 7. stop the tool service, read the counters, verify and rank
        vllm_raw = None
        if sampler is not None:
            await asyncio.to_thread(sampler.stop)
            vllm_raw = sampler.raw()
            (raw_dir / "vllm.json").write_text(json.dumps(vllm_raw))
        mcp_cpu = [cpu_s(proc.pid) for proc in mcp_procs]
        for q in req_qs:
            q.put(pack(None))
        done_msgs = await control.expect("service-done", services, 120.0)
        service_metrics = merge_services([m[1] for m in done_msgs])
        service_metrics["mcp_servers_cpu_s"] = [None if c is None else round(c, 1) for c in mcp_cpu]
        service_metrics["lookups"] = lookup_record(raw_dir, services, t_go, cfg.step_s)
        vllm_after = {u: vllm_counters(u, model.api_key) for u in model.endpoints} if model.kind == "openai" else {}
        rows = []
        for i in range(p):
            with open(raw_dir / f"agents-{i}.jsonl") as f:
                rows += [json.loads(line) for line in f]
        t_read = time.time()
        reports, source, read_errors = await asyncio.to_thread(read_back, store_spec, store, n, read_back_timeout(n))
        read_s = round(time.time() - t_read, 1)
        if reports is None:
            reports = reports_from_rows(rows, n)
        print(f"[launch] reports from {source} in {read_s} s" + (f"; {read_errors}" if read_errors else ""), flush=True)
        verification = verify(bench, reports, rows)
        ranking = rank(reports)
        timeline["verified"] = time.time()
        dict_stats = None
        if isinstance(runtime, DragonRuntime):
            try:
                dict_stats = await asyncio.to_thread(with_deadline, runtime.dictionary_stats, 120)
            except Exception as exc:  # noqa: BLE001 - recorded as missing
                print(f"[launch] dictionary stats: {type(exc).__name__}: {exc}", flush=True)
        summary = summarize(
            cfg, runtime, timeline, t_go, t_done, host_metrics, service_metrics, verification, ranking, rows,
            fleet_info, vllm_before, vllm_after, dict_stats, merged_states(raw_dir, p, t_go, cfg.step_s), vllm_raw,
        )  # fmt: skip
        from_store = source != "agents_records"
        summary["read_back"] = {
            "reports_source": source,
            "read_s": read_s,
            "errors": read_errors,
            "reports_differing_from_agents_records": differing_reports(reports, rows) if from_store else None,
        }
        summary["checks"]["reports_read_back_from_store"] = from_store
        summary["ok"] = all(summary["checks"].values())
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"[launch] summary: {run_dir / 'summary.json'}; ok={summary['ok']}", flush=True)
        return summary
    finally:
        if sampler is not None and sampler.is_alive():
            sampler.stop()
        if cfg.stop_file:
            Path(cfg.stop_file).touch()
        stop_servers(mcp_procs)
        try:
            await asyncio.wait_for(runtime.stop(), 180)
        except Exception as exc:  # noqa: BLE001 - the summary is already written
            print(f"[launch] teardown: {type(exc).__name__}: {exc}", flush=True)


def merge_services(ms: list[dict]) -> dict:
    """The tool services' metrics: counts summed, and each service's own under `per_service`."""
    ms = sorted(ms, key=lambda m: m.get("index", 0))
    out: dict = {"services": len(ms)}
    for k in ("received", "unique", "repeats_running", "repeats_done", "reply_messages", "reader_passes"):
        out[k] = sum(m.get(k) or 0 for m in ms)
    for k in ("ok", "failed"):
        total: dict[str, int] = {}
        for m in ms:
            for tool, n in m[k].items():
                total[tool] = total.get(tool, 0) + n
        out[k] = total
    out["failures"] = [f for m in ms for f in m["failures"]][:10]
    served: dict[str, int] = {}
    for m in ms:
        for url, n in (m.get("pool") or {}).get("served_per_server", {}).items():
            served[url] = served.get(url, 0) + n
    out["served_per_server"] = served
    keep = ("index", "received", "queue_s", "call_s", "cpu_s", "up_s", "pool")
    out["per_service"] = [{k: m[k] for k in keep if k in m} for m in ms]
    return out


def lookup_record(raw_dir: Path, services: int, t_go: float, step: float) -> dict:
    """The MCP calls through the tool services, from each call's times (`toolservice-<k>-times.npy`):
    when the first was asked and the last answered, from the go signal; each call's time at the
    service and its wait there for a free client; the peak rate; and per bin of `step` seconds, the
    calls asked and answered per second and the calls at the services at the bin's end."""
    import numpy as np

    parts = [raw_dir / f"toolservice-{k}-times.npy" for k in range(services)]
    parts = [np.load(f) for f in parts if f.exists()]
    t = np.concatenate(parts) if parts else np.zeros((0, 4))
    if not len(t):
        return {"calls": 0}
    recv, call, done, ok = (t[:, i] - (t_go if i < 3 else 0.0) for i in range(4))
    end = float(done.max())
    edges = np.arange(0.0, end + step, step)
    asked = np.histogram(recv, edges)[0]
    answered = np.histogram(done, edges)[0]
    per_s = np.histogram(done, np.arange(0.0, end + 1.0, 1.0))[0]
    return {
        "calls": len(t),
        "failed": int((ok == 0).sum()),
        "first_asked_s": round(float(recv.min()), 2),
        "last_answered_s": round(end, 2),
        "at_service_s": percentiles((done - recv).tolist()),
        "waiting_for_a_client_s": percentiles((call - recv).tolist()),
        "peak_answered_per_s": int(per_s.max()) if len(per_s) else 0,
        "over_time": {
            "t_s": [round(float(x), 1) for x in edges[:-1]],
            "asked_per_s": [round(float(x) / step, 1) for x in asked],
            "answered_per_s": [round(float(x) / step, 1) for x in answered],
            "at_service": (np.cumsum(asked) - np.cumsum(answered)).tolist(),
        },
    }


def load_calls(raw_dir: Path, processes: int) -> dict:
    """Every model call's record (`autonmi.demo.fleet.CALL_FIELDS`, and `THINK_FIELDS` with the reasoning
    knob), over the agent processes."""
    from autonmi.demo.fleet import CALL_FIELDS, THINK_FIELDS

    calls: dict[str, list] = {f: [] for f in CALL_FIELDS}
    for i in range(processes):
        f = raw_dir / f"fleet-{i}.json"
        if f.exists():
            d = json.loads(f.read_text())
            for k in CALL_FIELDS:
                calls[k] += d.get(k, [])
            for k in THINK_FIELDS:
                if k in d:
                    calls.setdefault(k, []).extend(d[k])
    return calls


def thinking_summary(bench: Benchmark, fleets: list[dict], calls: dict, rows: list[dict]) -> dict | None:
    """The reasoning knob: its setting, the thinking tokens of the calls with a budget, and whether the
    budget held. None without the knob. The decision calls are in `results.decision_calls`."""
    ts = [f["thinking"] for f in fleets if f.get("thinking")]
    if not ts:
        return None
    budgets, thinking = calls.get("budget", []), calls.get("thinking", [])
    decisions = [t for b, t in zip(budgets, thinking) if b > 0]
    total = sum(t["thinking_tokens"] for t in ts)
    completion = sum(f["completion_tokens"] for f in fleets)
    agent_budgets = [r["think_budget"] for r in rows if "think_budget" in r]
    return {
        "budget": bench.think_budget,
        "policy": bench.think_policy,
        "gain": bench.think_gain,
        "sim_cost_sigma": bench.sim_cost_sigma,
        "agent_budget": percentiles(agent_budgets, ps=(10, 50, 90)),
        "thinking_tokens": total,
        "thinking_tokens_per_agent": round(total / bench.agents, 1),
        "thinking_share_of_completion_tokens": round(total / completion, 4) if completion else None,
        "calls_with_thinking": sum(t["calls_with_thinking"] for t in ts),
        "thinking_per_decision_call": percentiles(decisions, ps=(10, 50, 90, 99)),
        "over_budget_calls": sum(t["over_budget_calls"] for t in ts),
        "over_budget_max_tokens": max(t["over_budget_max_tokens"] for t in ts),
        "counted_by": ts[0]["counted_by"],
    }


def notes_summary(bench: Benchmark, rows: list[dict]) -> dict | None:
    """Notes (`plan_calls`): each agent's notes per decision point against the N asked for. None
    without notes."""
    n = bench.plan_calls
    if not n:
        return None
    points = exact_points = agents_exact = 0
    extra = missing = 0
    for r in rows:
        runs = r.get("note_runs") or []
        want = bench.decisions(len(r["sims"]))
        points += want
        exact_points += sum(1 for k in runs if k == n)
        extra += sum(max(0, k - n) for k in runs) + r.get("notes_misplaced", 0)
        missing += sum(max(0, n - k) for k in runs) + n * max(0, want - len(runs))
        agents_exact += len(runs) == want and all(k == n for k in runs) and not r.get("notes_misplaced")
    notes = sum(r.get("notes", 0) for r in rows)
    return {
        "plan_calls": n,
        "notes": notes,
        "notes_per_agent": round(notes / max(len(rows), 1), 2),
        "decision_points": points,
        "decision_points_exact": exact_points,
        "agents_exact": agents_exact,
        "notes_extra": extra,
        "notes_missing": missing,
        "note_chars_per_note": round(sum(r.get("note_chars", 0) for r in rows) / notes, 1) if notes else None,
    }


def characterization(
    cfg, t_go, t_done, hosts, rows, calls, vllm_raw, states, sims, model_calls, sim_core_s, workers
) -> dict:
    """M2's harness: bounds, throughput and the model servers over time, the prefix cache, what ran out first."""
    bench, model = cfg.bench, cfg.model
    raw_dir = Path(cfg.run_dir) / "raw"
    wall = t_done - t_go
    replicas = hosts[0]["fleet"]["replicas"]
    sims_end: list[float] = []
    for i in range(cfg.processes):
        f = raw_dir / f"compute-{i}.json"
        if f.exists():
            sims_end += json.loads(f.read_text())["t_done"]
    bounds = ch.lower_bounds(
        wall, sim_core_s, workers, model_calls, replicas, cfg.replica_rate, [r.get("sim_drawn_s", 0.0) for r in rows]
    )
    split = {k: round(sum(h["time_split"][k] for h in hosts), 1) for k in hosts[0]["time_split"]}
    total = split.pop("total") or 1.0
    detail = {k: round(sum(h["time_split_detail"][k] for h in hosts), 1) for k in hosts[0]["time_split_detail"]}
    vsum = ch.vllm_summary(vllm_raw, t_go, t_done)
    kv = None
    if vllm_raw:
        caps = [kv_capacity(i) for i in vllm_raw.get("cache_info", {}).values()]
        kv = min((c for c in caps if c), default=None)
    gates = [g for h in hosts for g in h["fleet"]["gates"]]
    return {
        "time_to_solution_s": round(wall, 1),
        "lower_bounds": bounds,
        "agent_time_split": split,
        "agent_time_shares": {k: round(v / total, 4) for k, v in split.items()},
        "agent_time_detail": detail,
        "collector_pause_s": round(sum(h["gc"]["total_s"] for h in hosts), 2),
        "throughput_over_time": ch.throughput_over_time(
            t_go, t_done, cfg.step_s, [r["t_end"] for r in rows if r.get("t_end")], calls["t_end"], sims_end
        ),
        "admission": {
            "cap_tokens_per_replica": model.cap_tokens_per_replica or None,
            "cap_requests_per_replica": model.cap_per_replica,
            "per_process_share": round(1.0 / cfg.processes, 4),
            "queued_share": round(sum(g["queued"] for g in gates) / max(sum(g["admitted"] for g in gates), 1), 4),
            "blocked_share_max": max((g["blocked_share"] or 0 for g in gates), default=None),
            "gates_over_time": ch.gates_over_time(
                ch.merged_probe(raw_dir, cfg.processes, t_go, cfg.step_s, "gates"), replicas
            ),
        },
        "vllm": vsum,
        "vllm_over_time": ch.vllm_over_time(vllm_raw, t_go, t_done, cfg.step_s),
        "prefix_cache": ch.prefix_cache(calls, int(_sum([h["fleet"] for h in hosts], "calls_with_cache_count"))),
        "working_set": ch.working_set(bench.agents, replicas, calls, kv, vsum, wall) if calls["prompt"] else None,
        "bottleneck": ch.bottleneck(wall, [h["compute"] for h in hosts], hosts, vsum, bounds),
        "agent_processes": [
            {
                "index": h["index"],
                "agents": h["agents"],
                "cpu_cores": h["process"]["cpu_share_of_wall"],
                "rss_peak_bytes": h["process"]["rss_peak_bytes"],
                "loop_lag_p99_ms": (h.get("loop_lag") or {}).get("time_weighted_p99_ms"),
                "collector_pause_s": h["gc"]["total_s"],
                "store_calls": h["store"].get("count"),
                "store_s": h["store"].get("total_s"),
            }
            for h in hosts
        ],
    }


def summarize(cfg, runtime, timeline, t_go, t_done, hosts, service, verification, ranking, rows, fleet_info,
              vllm_before, vllm_after, dict_stats, states, vllm_raw=None) -> dict:  # fmt: skip
    bench = cfg.bench
    wall = t_done - t_go
    fleets = [h["fleet"] for h in hosts]
    computes = [h["compute"] for h in hosts]
    clients = [h["toolservice_client"] for h in hosts]
    model_calls = int(_sum(fleets, "calls"))
    sims = int(_sum(computes, "completed"))
    split = {k: round(sum(h["time_split_agent_s"][k] for h in hosts), 1) for k in hosts[0]["time_split_agent_s"]}
    total = split.pop("total") or 1.0
    shares = {k: round(v / total, 4) for k, v in split.items()}
    cats = {"working": 0.0, "waiting": 0.0, "model_request": 0.0}
    for h in hosts:
        for k, v in h["states"]["agent_seconds_by_category"].items():
            cats[k] += v
    cat_total = sum(cats.values()) or 1.0
    deviations: dict[str, int] = {}
    for f in fleets:
        for k, v in f["deviations"].items():
            deviations[k] = deviations.get(k, 0) + v
    nudges = int(_sum(hosts, "nudges"))
    if nudges:
        deviations["ended_without_report"] = nudges
    wrong_keys = int(_sum(hosts, "analyze_wrong_keys"))
    if wrong_keys:
        deviations["analyze_wrong_key"] = wrong_keys
    lookups_again = sum(max(0, r["lookups"] - bench.lookup_calls) for r in rows)
    if lookups_again:
        deviations["lookup_asked_again"] = lookups_again  # after a failed lookup, or by the model's choice
    from autonmi.demo.fleet import outage_percentiles

    calls = load_calls(Path(cfg.run_dir) / "raw", cfg.processes)
    waits, services = calls["wait"], calls["service"]
    suspensions, resumes, from_store = (int(_sum(hosts, k)) for k in ("suspensions", "resumes", "resumes_from_store"))
    agents_with_sims = sum(1 for r in rows if r["sims"])
    checks = {
        "every_agent_finishes_and_verifies": verification["verified"] == bench.agents,
        "tool_calls_parse": deviations.get("invalid_tool_call", 0) == 0
        and deviations.get("unparsed_tool_call_text", 0) == 0,
        "suspensions_resume_from_store": (suspensions == resumes == from_store)
        and (suspensions > 0 or bench.suspend_fraction == 0),
        "mcp_calls_return_through_service": (
            _sum(clients, "sent") == _sum(clients, "answered")
            and _sum(clients, "errors") == 0
            and sum(service["ok"].values()) == service["unique"]
            and all(r["lookups"] >= bench.lookup_calls for r in rows)
        ),
        "tensors_to_store_and_back": (
            sims == int(_sum(computes, "submitted"))
            and int(_sum(hosts, "store_misses")) == 0
            and all(r["analyses"] >= 1 for r in rows if r["sims"])
        ),
    }
    notes = notes_summary(bench, rows)
    decisions = int(_sum(fleets, "decision_calls"))
    decisions_no_tool = int(_sum(fleets, "decision_calls_without_tool_call"))
    if bench.plan_calls or bench.tool_result_tokens:  # the GPU-heavy setting's own check
        checks["decision_calls_give_tool_calls"] = decisions > 0 and decisions_no_tool == 0
    # Notes away from their decision point are the model's choice, like an analysis asked with a
    # wrong key: a real model writes a few in any large run. So they are counted (`results.notes`),
    # not checked, and a run whose every agent verifies stays ok.
    gpu = gpu_summary(cfg.gpu_log, t_go, t_done)
    vllm = {}
    for u, after in vllm_after.items():
        before = vllm_before.get(u, {})
        vllm[u] = {k: round(v - before.get(k, 0.0), 3) for k, v in after.items() if not isinstance(v, str)}
    sim_core_s = sum(c["drawn_seconds"] for c in computes)
    workers = sum(c["workers"] or 0 for c in computes)
    return {
        "run_id": cfg.run_id,
        "label": cfg.label,
        "ok": all(checks.values()),
        "checks": checks,
        "verification": verification,
        "ranking_top10": ranking,
        "params": {
            "benchmark": bench.asdict(),
            "model": cfg.model.asdict(),
            "runtime": runtime.describe(),
            "processes": cfg.processes,
            "workers_per_process": cfg.workers,
            "mcp_servers": cfg.mcp_servers,
            "toolservices": cfg.toolservices,
            "mcp_clients": cfg.mcp_clients,
            "mcp_per_client": cfg.mcp_per_client,
            "start_batch": cfg.start_batch,
            "start_interval_s": cfg.start_interval_s,
            "replica_rate": cfg.replica_rate,
            # only when it streams: a run without the live dashboard records what it did before
            **({"live": cfg.live.asdict()} if cfg.live is not None else {}),
        },
        "results": {
            "wall_s": round(wall, 1),
            "agents_per_s": round(bench.agents / wall, 2),
            "model_calls": model_calls,
            "model_calls_per_agent": round(model_calls / bench.agents, 2),
            "model_calls_per_s": round(model_calls / wall, 2),
            "simulations": sims,
            "simulations_per_s": round(sims / wall, 3),
            "simulation_core_s": round(sim_core_s, 1),
            "lower_bound_simulations_s": round(sim_core_s / workers, 1) if workers else None,
            "workers": workers,
            "agent_time_split": split,
            "agent_time_shares": shares,
            "agent_seconds_by_category": {k: round(v, 1) for k, v in cats.items()},
            "agent_share_by_category": {k: round(v / cat_total, 4) for k, v in cats.items()},
            "deviations": deviations,
            "suspensions": suspensions,
            "resumes_from_store": from_store,
            "agents_with_simulations": agents_with_sims,
            # what an agent that follows the workflow would ask for, given the simulations it ran
            "model_calls_scripted": sum(bench.model_calls_per_agent(len(r["sims"])) for r in rows),
            "model_admission_wait_s": percentiles(waits),
            "model_service_s": percentiles(services),
            # the failed tries and the wait for a replica to come back, of the calls that met an outage
            # and then succeeded; since Flowgentic 0.5.1 model_admission_wait_s leaves this out
            "model_recovery_s": outage_percentiles(calls["recovery"]),
            "prompt_tokens": int(_sum(fleets, "prompt_tokens")),
            "prompt_tokens_per_call": percentiles(calls["prompt"], ps=(10, 50, 90, 99)) if calls["prompt"] else None,
            "completion_tokens_per_call": percentiles(calls["completion"], ps=(10, 50, 90, 99))
            if calls["completion"]
            else None,
            "decision_calls": decisions,
            "decision_calls_without_tool_call": decisions_no_tool,
            "notes": notes,
            "completion_tokens": int(_sum(fleets, "completion_tokens")),
            "thinking": thinking_summary(bench, fleets, calls, rows),
            # model servers that went away and came back: calls sent again, and the longest time an
            # agent process saw replicas down (each process watches for itself). After a requeued
            # model job, `vllm_counters_delta` and `characterization.vllm` are not valid.
            "model_retried_calls": int(_sum(fleets, "retried_calls")),
            "model_down_s_max": max((sum(f["recovery"]["down_s"]) for f in fleets if f.get("recovery")), default=0.0),
        },
        "timeline_s": {k: round(v - timeline["launch"], 2) for k, v in timeline.items()}
        | {
            "go": round(t_go - timeline["launch"], 2),
            "done": round(t_done - timeline["launch"], 2),
        },
        "characterization": characterization(
            cfg, t_go, t_done, hosts, rows, calls, vllm_raw, states, sims, model_calls, sim_core_s, workers
        ),
        "agent_states_over_time": states,
        "gpu": gpu,
        "vllm_counters_delta": vllm,
        "fleet_endpoints": fleet_info,
        "toolservice": service,
        "dictionary": dict_stats,
        "hosts": hosts,
        "versions": versions(),
        "node": socket.gethostname(),  # the launcher's
        "nodes": runtime.nodes,
    }

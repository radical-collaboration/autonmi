"""`autonmi-launch`: run a materials-screening campaign.

Local, without Dragon or a GPU (the stub model, a thread pool for simulations):

    autonmi-launch --runtime local --agents 100 --processes 2 --sim-median 0.05 --no-burn

Under one Dragon runtime, with vLLM servers from a separate GPU job:

    dragon -s <path to this file> --runtime dragon --agents 1000 --processes 2 \\
        --model openai --endpoints-file RUN/endpoints --api-key-file RUN/api-key --stop-file RUN/stop

Writes `<runs>/<run id>/summary.json` and raw data under `<runs>/<run id>/raw/`. `<runs>` is
`--runs-dir`, or `$AUTONMI_RUNS`, or `./runs`. Exit status 0 when every check passes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from autonmi.demo.config import Benchmark, ModelConfig
from autonmi.demo.launch.campaign import LaunchConfig, run
from autonmi.demo.telemetry.live import INTERVAL_S, NO_COLLECTOR, SAMPLE, LiveConfig, require


def parse(argv: list[str] | None = None) -> LaunchConfig:
    d = Benchmark()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runtime", choices=["local", "dragon"], default="local")
    p.add_argument("--agents", type=int, default=d.agents)
    p.add_argument("--processes", type=int, default=2)
    p.add_argument("--workers", type=int, default=None, help="RHAPSODY pool workers per agent process")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--max-sims", type=int, default=d.max_sims)
    p.add_argument("--sims-per-agent", type=int, default=d.sims_per_agent, help="0: the physics decides (2-3)")
    p.add_argument("--lookup-calls", type=int, default=d.lookup_calls)
    p.add_argument("--sim-distribution", choices=["lognormal", "fixed", "uniform"], default=d.sim_distribution)
    p.add_argument("--sim-median", type=float, default=d.sim_median_s, help="seconds")
    p.add_argument("--sim-sigma", type=float, default=d.sim_sigma)
    p.add_argument("--sim-range", type=float, nargs=2, default=d.sim_range_s, help="seconds, for uniform")
    p.add_argument("--sim-out-elems", type=int, default=d.sim_out_elems)
    p.add_argument("--no-burn", dest="burn", action="store_false", help="simulations sleep instead of spinning a CPU")
    p.add_argument("--mcp-latency-ms", type=float, nargs=2, default=d.mcp_latency_ms)
    p.add_argument(
        "--suspend-fraction", type=float, default=d.suspend_fraction, help="share of simulations agents suspend before"
    )
    p.add_argument(
        "--no-suspend", dest="suspend_fraction", action="store_const", const=0.0, help="--suspend-fraction 0"
    )
    p.add_argument("--agents-per-process", type=int, default=d.agents_per_process)
    p.add_argument(
        "--sim-cost-sigma", type=float, default=d.sim_cost_sigma,
        help="spread of each candidate's simulation-cost scale (lognormal, median 1; 0: the same for all)",
    )  # fmt: skip
    p.add_argument(
        "--think-budget", type=int, default=d.think_budget,
        help="thinking budget (tokens) of each decision call; 0: thinking off, as without the knob",
    )  # fmt: skip
    p.add_argument(
        "--think-policy", choices=["fixed", "proportional"], default=d.think_policy,
        help="fixed: every agent gets the budget; proportional: the budget times its candidate's cost scale",
    )  # fmt: skip
    p.add_argument("--think-budget-max", type=int, default=d.think_budget_max, help="the clip of a proportional budget")
    p.add_argument(
        "--think-gain", type=float, default=d.think_gain,
        help="the modeled gain of reasoning: contraction / (1 + gain * log2(1 + budget / 256)); 0: cost only",
    )  # fmt: skip
    p.add_argument(
        "--think-gain-on", choices=["used", "asked"], default=d.think_gain_on,
        help="the budget the gain counts: min(budget, thinking tokens used), or the budget asked for",
    )  # fmt: skip
    p.add_argument(
        "--plan-calls", type=int, default=d.plan_calls,
        help="calls to the note tool (a plan or a reflection) at each decision point; 0: none",
    )  # fmt: skip
    p.add_argument(
        "--tool-result-tokens", type=int, default=d.tool_result_tokens,
        help="tokens of padding in each reference lookup (a document) and analysis (its spectrum); 0: none",
    )  # fmt: skip
    p.add_argument("--model", choices=["stub", "openai"], default="stub")
    p.add_argument("--endpoints", default="", help="comma-separated vLLM base URLs")
    p.add_argument("--endpoints-file", default=None)
    p.add_argument("--api-key-file", default=None)
    p.add_argument("--model-name", default="Qwen3-8B")
    m = ModelConfig()
    p.add_argument(
        "--cap-tokens", type=int, default=m.cap_tokens_per_replica,
        help="admission cap per model replica, in tokens of live context in flight, across all agent processes (0: off)",
    )  # fmt: skip
    p.add_argument(
        "--cap", type=int, default=m.cap_per_replica,
        help="admission cap per model replica, in requests in flight, across all agent processes",
    )  # fmt: skip
    p.add_argument("--reply-reserve", type=int, default=m.reply_reserve_tokens, help="tokens counted for each reply")
    p.add_argument(
        "--replica-rate",
        type=float,
        default=None,
        help="model calls/s one replica serves (G2), for the model's lower bound",
    )
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--stub-replicas", type=int, default=1)
    p.add_argument("--stub-latency", type=float, default=0.0, help="seconds per stub model call")
    p.add_argument("--stub-kv-tokens", type=int, default=0, help="the stub's prefix cache per replica, in tokens")
    p.add_argument(
        "--stub-tool-retries", type=int, default=m.stub_tool_retries,
        help="times the stub asks again for a lookup that failed, as a model reading the error would",
    )  # fmt: skip
    p.add_argument(
        "--stub-decode-rate", type=float, default=m.stub_decode_tps,
        help="the stub's thinking tokens per second of a call: its latency grows with the budget",
    )  # fmt: skip
    p.add_argument(
        "--stub-think-median", type=float, default=m.stub_think_median,
        help="the stub's natural thinking per decision call, in tokens (median of a lognormal; 0: the whole budget)",
    )  # fmt: skip
    p.add_argument("--stub-think-sigma", type=float, default=m.stub_think_sigma)
    p.add_argument(
        "--tokenizer", default=None,
        help="the model's tokenizer (its directory or tokenizer.json), to count thinking tokens exactly",
    )  # fmt: skip
    p.add_argument(
        "--thinking-off", type=json.loads, default=m.thinking_off,
        help="the model's chat-template arguments for thinking off, as JSON (default Qwen3's)",
    )  # fmt: skip
    p.add_argument(
        "--thinking-on", type=json.loads, default=m.thinking_on,
        help="the model's chat-template arguments for thinking on, as JSON (default Qwen3's)",
    )  # fmt: skip
    p.add_argument("--vllm-interval", type=float, default=2.0, help="seconds between reads of the servers' counters")
    p.add_argument("--step", type=float, default=5.0, help="seconds per bin of the summary's time series")
    p.add_argument("--managers", type=int, default=4, help="RaDEX dictionary managers")
    p.add_argument("--manager-gib", type=float, default=2.0)
    p.add_argument(
        "--mcp-servers", type=int, default=4, help="MCP server processes (one serves about 3,000 lookups/s on a core)"
    )
    p.add_argument(
        "--toolservices", type=int, default=8,
        help="tool-service processes, each for a share of the agent processes (one gets through about 1,300 lookups/s)",
    )  # fmt: skip
    p.add_argument("--mcp-clients", type=int, default=8, help="MCP clients per tool service, at least one per server")
    p.add_argument("--mcp-per-client", type=int, default=16)
    p.add_argument("--start-batch", type=int, default=100)
    p.add_argument("--start-interval", type=float, default=0.5)
    p.add_argument("--stop-file", default=None)
    p.add_argument("--gpu-log", default=None)
    p.add_argument("--model-wait", type=float, default=1800.0, help="seconds to wait for the model servers at first")
    p.add_argument(
        "--model-outage", type=float, default=m.outage_s,
        help="seconds a call waits for its model server to come back (restarted, or its job requeued); 0: fail at once",
    )  # fmt: skip
    p.add_argument(
        "--timeout", type=float, default=7200.0,
        help="seconds from the start of the campaign until every agent must be done; past it the run fails without a summary",
    )  # fmt: skip
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--label", default="")
    p.add_argument(
        "--keep-conversations", type=int, default=0,
        help="agents 0 to k-1 write their conversations to raw/, for the rate probe (autonmi.demo.launch.rate)",
    )  # fmt: skip
    live = p.add_argument_group(
        "live dashboard (optional)",
        "stream each agent process's telemetry to an OpenTelemetry collector, such as `live/stack.sh`'s; off by "
        "default, and it needs requirements-live.txt",
    )
    live.add_argument(
        "--otlp", nargs="?", const="", default=None, metavar="URL",
        help="the collector's OTLP/HTTP base URL; without one, OTEL_EXPORTER_OTLP_ENDPOINT, as `live/stack.sh env` sets it",
    )  # fmt: skip
    live.add_argument("--otlp-run", default=None, help="the run's name on the dashboard (default: the run id)")
    live.add_argument("--otlp-sample", type=float, default=SAMPLE, help="the share of agents whose spans are kept")
    live.add_argument("--otlp-interval", type=float, default=INTERVAL_S, help="seconds between metric exports")
    live.add_argument(
        "--otlp-no-spans", dest="otlp_spans", action="store_false", default=None,
        help="metrics only (also with OTEL_TRACES_EXPORTER=none, as a stack without a trace store sets it)",
    )  # fmt: skip
    live.add_argument(
        "--otlp-no-rhapsody", dest="otlp_rhapsody", action="store_false",
        help="no RHAPSODY telemetry in the agent processes: no simulations on the dashboard",
    )  # fmt: skip
    a = p.parse_args(argv)
    bench = Benchmark(
        agents=a.agents, seed=a.seed, max_sims=a.max_sims, sims_per_agent=a.sims_per_agent, lookup_calls=a.lookup_calls,
        sim_distribution=a.sim_distribution, sim_median_s=a.sim_median, sim_sigma=a.sim_sigma, sim_range_s=tuple(a.sim_range),
        sim_out_elems=a.sim_out_elems, sim_burn=a.burn, mcp_latency_ms=tuple(a.mcp_latency_ms),
        suspend_fraction=a.suspend_fraction, agents_per_process=a.agents_per_process,
        sim_cost_sigma=a.sim_cost_sigma, think_budget=a.think_budget, think_policy=a.think_policy,
        think_budget_max=a.think_budget_max, think_gain=a.think_gain, think_gain_on=a.think_gain_on,
        plan_calls=a.plan_calls, tool_result_tokens=a.tool_result_tokens,
    )  # fmt: skip
    model = ModelConfig(
        kind=a.model, endpoints=[u for u in a.endpoints.split(",") if u], name=a.model_name,
        cap_tokens_per_replica=a.cap_tokens, cap_per_replica=a.cap, reply_reserve_tokens=a.reply_reserve,
        max_tokens=a.max_tokens, stub_replicas=a.stub_replicas, stub_latency_s=a.stub_latency,
        stub_kv_tokens=a.stub_kv_tokens, stub_tool_retries=a.stub_tool_retries, stub_decode_tps=a.stub_decode_rate,
        stub_think_median=a.stub_think_median, stub_think_sigma=a.stub_think_sigma,
        tokenizer=a.tokenizer, thinking_off=a.thinking_off, thinking_on=a.thinking_on, outage_s=a.model_outage,
        endpoints_file=a.endpoints_file, api_key_file=a.api_key_file,
    )  # fmt: skip
    run_id = a.run_id or f"{a.runtime}-{a.model}-{a.agents}-{time.strftime('%Y%m%dT%H%M%S')}"
    runs = Path(a.runs_dir or os.environ.get("AUTONMI_RUNS", "runs"))
    live_cfg = None
    if a.otlp is not None:
        extra = {} if a.otlp_spans is None else {"spans": a.otlp_spans}
        try:
            live_cfg = LiveConfig.from_env(
                a.otlp or None, run=a.otlp_run or run_id, sample=a.otlp_sample, interval_s=a.otlp_interval,
                rhapsody=a.otlp_rhapsody, **extra,
            )  # fmt: skip
        except ValueError as exc:
            p.error(str(exc))
    return LaunchConfig(
        run_id=run_id, run_dir=str(runs / run_id), runtime=a.runtime, bench=bench, model=model,
        processes=a.processes, workers=a.workers, managers=a.managers, manager_gib=a.manager_gib,
        mcp_servers=a.mcp_servers, toolservices=a.toolservices, mcp_clients=a.mcp_clients,
        mcp_per_client=a.mcp_per_client, start_batch=a.start_batch,
        start_interval_s=a.start_interval, endpoints_file=a.endpoints_file, api_key_file=a.api_key_file,
        stop_file=a.stop_file, gpu_log=a.gpu_log, model_wait_s=a.model_wait, timeout_s=a.timeout, label=a.label,
        replica_rate=a.replica_rate, vllm_interval_s=a.vllm_interval, step_s=a.step,
        keep_conversations=a.keep_conversations, live=live_cfg,
    )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    cfg = parse(argv)
    if cfg.live is not None:
        # Both before anything starts. No default address: OpenTelemetry's, localhost:4318, may be another
        # user's collector on a shared node.
        if not cfg.live.endpoint:
            print(f"autonmi-launch: {NO_COLLECTOR}", file=sys.stderr)
            return 2
        try:
            require()
        except ModuleNotFoundError as exc:
            print(f"autonmi-launch: {exc}", file=sys.stderr)
            return 2
    if cfg.runtime == "dragon":
        import multiprocessing

        import dragon  # noqa: F401 - registers Dragon's multiprocessing start method

        multiprocessing.set_start_method("dragon", force=True)
    print(f"[launch] run {cfg.run_id}: {cfg.bench.agents} agents, {cfg.processes} processes, {cfg.runtime}", flush=True)
    if cfg.runtime == "dragon":
        # A Dragon call stuck in a thread (such as the dictionary's shutdown) would keep this, the
        # runtime's head process, from exiting, and with it the whole runtime until the job's time
        # limit. So the process doesn't wait for the loop's threads: it ends with os._exit once
        # everything is written.
        code = 1
        loop = asyncio.new_event_loop()
        try:
            code = report(loop.run_until_complete(run(cfg)), cfg)
        except BaseException:  # noqa: BLE001 - printed, then the exit below
            import traceback

            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    return report(asyncio.run(run(cfg)), cfg)


def report(summary: dict, cfg: LaunchConfig) -> int:
    """Print the campaign's result; the exit status (0 when every check passes)."""
    r = summary["results"]
    c = summary["characterization"]
    print(
        f"[launch] ok={summary['ok']} checks={summary['checks']} verified={summary['verification']['verified']}"
        f"/{cfg.bench.agents} wall={r['wall_s']} s model_calls/s={r['model_calls_per_s']} sims/s={r['simulations_per_s']}"
        f" bounds={c['lower_bounds']} first_out={c['bottleneck']['first']}",
        flush=True,
    )
    return 0 if summary["ok"] else 1


def old_name_main(argv: list[str] | None = None) -> int:
    """`rascal-launch`, the old name of `autonmi-launch`: says so, then runs it."""
    print("warning: rascal-launch is now autonmi-launch; the old name goes away in a later release", file=sys.stderr)
    return main(argv)


if __name__ == "__main__":
    sys.exit(main())

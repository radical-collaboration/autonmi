"""An application as a workflow mini-app: an AsyncFlow application on AUTONMI.

    python examples/miniapp.py --agents 200 --populations 2

    # under Dragon: RaDEX, tool services and populations as Dragon processes
    python -m dragon -s examples/miniapp.py --runtime dragon --populations 2 --workers 52 \
        --model openai --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key

The application is named by its factory, as the conformance kit names it: `--definition
module:factory`, a function of a number of agents and a run directory that returns the definition.
The default is the kit's tool-calling toy, whose agents look a number up on an MCP server, double
it and the next ones as tasks, and report their sum.

The script has workflow-mini-apps' shape: it builds the engine and its telemetry, attaches
`wfMiniAPI.api.MiniApp`, runs the workflow inside it, and owns the shutdown. The workflow adds the
campaign's populations to the engine, one AsyncFlow node each, with an engine of their own for
their agents' tasks.

With `--runtime dragon` the mini-app's engine runs on RHAPSODY's native Dragon backend (2 pool
workers), and each population is a function task that backend starts as a Dragon process of its
own. With `--model openai` the fleet calls the model servers whose base URLs `--endpoints-file`
lists, and the mini-app samples the servers' own counters over the campaign
(`autonmi.vllm.VllmSampler`), so that the run's checks compare Flowgentic's token counts with theirs.

Writes `<run-dir>/`: `launcher/` (the mini-app's checkpoint and MiniApp's report), `populations/`
(each population's checkpoint and stats), `app/` (per-agent rows and checks), `otel/`
(Flowgentic's export, one directory per population process under Dragon; a tenth of the agents'
spans unless `--span-ratio 1`), `services/`, `vllm/`.
Exit status 0 when every check passes and the telemetry is complete.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from radical.asyncflow import WorkflowEngine
from wfMiniAPI.api import MiniApp

from autonmi import Campaign, CampaignConfig, PopulationConfig, Telemetry
from autonmi.assemble import assemble
from autonmi.models import api_key, read_endpoints, wait_for_servers
from autonmi.vllm import VllmSampler

# --node-samplers: the populations' `PopulationConfig.node_samplers`
NODE_SAMPLERS = {"auto": None, "on": True, "off": False}


def json_object(text: str) -> dict:
    """Parse `--chat-template-args`: a JSON object only.

    Any other JSON value is refused here, rather than after the servers are up (a list, a string, a
    number) or silently (`false`, `[]` and `0` would send no arguments).
    """
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"not JSON ({e}): {text!r}") from None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError(f'a JSON object is needed, such as {{"enable_thinking": false}}, not {text!r}')
    return value


def share(text: str) -> float:
    """Parse `--agents-may-miss`: a share, from 0 to 1, refused here rather than after the launcher starts."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"a share is from 0 to 1, not {text!r}")
    return value


def parse(argv=None) -> argparse.Namespace:
    """Parse the command line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--definition",
        default="autonmi.conformance.toy:tool_definition",
        help="the application's factory, module:function; factory(agents, run_dir) returns its definition",
    )
    p.add_argument("--agents", type=int, default=200)
    p.add_argument("--populations", type=int, default=1)
    p.add_argument("--workers", type=int, default=8, help="task workers per population")
    p.add_argument(
        "--reuse-event-loop",
        action="store_true",
        help="one event loop per worker thread for the agents' tasks (needs RHAPSODY with rhapsody#163)",
    )
    p.add_argument("--runtime", choices=["local", "dragon"], default="local")
    p.add_argument(
        "--kill-grace",
        type=float,
        default=None,
        help="under Dragon, seconds a population's process may take to exit after its result before "
        "RHAPSODY kills it (its kill_grace; RHAPSODY's default is 2 s)",
    )
    p.add_argument("--mcp-servers", type=int, default=4, help="the application's MCP servers, if it has any")
    p.add_argument("--toolservices", type=int, default=8, help="at most one per population")
    p.add_argument("--stagger-batch", type=int, default=100)
    p.add_argument("--stagger-interval", type=float, default=0.5)
    p.add_argument("--model", choices=["stub", "openai"], default="stub")
    p.add_argument("--endpoints-file", default=None, help="the model servers' base URLs, one per line")
    p.add_argument("--api-key-file", default=None)
    p.add_argument("--model-name", default="Qwen3-8B")
    p.add_argument("--max-tokens", type=int, default=4096, help="tokens per reply, a model's reasoning included")
    p.add_argument(
        "--chat-template-args",
        type=json_object,
        default=None,
        metavar="JSON",
        help="chat-template arguments sent with every call, as a JSON object, in place of "
        '{"enable_thinking": false}; a model whose template takes another, such as a reasoning strength, needs its own',
    )
    p.add_argument("--cap-tokens", type=int, default=235_000, help="admitted tokens per replica")
    p.add_argument("--cap-requests", type=int, default=96, help="admitted requests per replica")
    p.add_argument("--model-wait", type=float, default=1800.0, help="seconds to wait for the model servers")
    p.add_argument("--vllm-interval", type=float, default=2.0, help="seconds between samples of the servers")
    p.add_argument(
        "--span-ratio", type=float, default=0.1, help="share of the agents whose spans are exported (1: every span)"
    )
    p.add_argument("--metrics-interval", type=float, default=10.0, help="seconds between metric exports")
    p.add_argument("--timeout", type=float, default=None, help="seconds the populations may run, all together")
    p.add_argument(
        "--agents-may-miss",
        type=share,
        default=0.0,
        metavar="SHARE",
        help="share of the agents, from 0 to 1, that a check of the agents one by one may find at fault and "
        "still pass, as when a model server's agents end without their result or with a wrong one",
    )
    p.add_argument(
        "--no-rhapsody-telemetry",
        dest="rhapsody_telemetry",
        action="store_false",
        help="the populations start no RHAPSODY telemetry, checkpoint or MiniApp part",
    )
    p.add_argument(
        "--node-samplers",
        choices=list(NODE_SAMPLERS),
        default="auto",
        help="under Dragon, whether the populations' RHAPSODY telemetry samples the nodes (the mini-app's "
        "does); auto: on one node yes, across nodes no",
    )
    p.add_argument(
        "--conversations",
        action="store_true",
        help="write the conversation of every tool-calling agent that ends without its result "
        "(app/conversations-p<index>.jsonl)",
    )
    p.add_argument("--run-dir", default=None)
    return p.parse_args(argv)


async def make_backend(cfg: argparse.Namespace):
    """Make the mini-app's own backend: RHAPSODY's native one under Dragon, a thread pool locally."""
    if cfg.runtime == "dragon":
        from rhapsody.backends import DragonNativeExecutionBackend

        options = {} if cfg.kill_grace is None else {"kill_grace": cfg.kill_grace}
        return await DragonNativeExecutionBackend(workers_per_node=2, **options)
    from rhapsody.backends import ConcurrentExecutionBackend

    return await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=4))


async def run_miniapp(cfg: argparse.Namespace, run_dir: Path) -> int:
    """Run the workflow inside the run's MiniApp, own the shutdown, and return the exit status."""
    backend = await make_backend(cfg)
    flow = await WorkflowEngine.create(backend=backend, work_dir=str(run_dir))
    telemetry = await flow.start_telemetry(checkpoint_path=str(run_dir / "launcher"))
    app = MiniApp(flow, telemetry)
    ok = False
    try:
        async with app, flow.workflow_scope("miniapp"):
            ok = await miniapp_workflow(cfg, flow, run_dir, app)
    finally:
        try:
            await flow.shutdown()
        finally:
            await telemetry.stop()
            app.verify()
    report = app.report
    print(
        f"[miniapp] checks {'pass' if ok and report.checks_pass else 'FAIL'}; telemetry "
        f"{'complete' if report.telemetry_complete else 'INCOMPLETE'}; {run_dir}",
        flush=True,
    )
    return 0 if ok and report.exit_hint == 0 else 1


async def miniapp_workflow(cfg: argparse.Namespace, flow, run_dir: Path, app) -> bool:
    """Run the application's campaign on `flow`, and return whether its checks pass."""
    module, _, factory = cfg.definition.partition(":")
    definition = getattr(importlib.import_module(module), factory)(cfg.agents, run_dir)
    model = None
    if cfg.model == "openai":  # the model servers, once all answer: the fleet's settings
        settings = {"name": cfg.model_name, "max_tokens": cfg.max_tokens}
        if cfg.chat_template_args is not None:
            settings["thinking_off"] = cfg.chat_template_args
        model = await wait_for_servers(cfg.endpoints_file, cfg.api_key_file, wait_s=cfg.model_wait, **settings)
    campaign = Campaign(
        flow,
        definition,
        CampaignConfig(
            run_dir=str(run_dir),
            populations=cfg.populations,
            runtime=cfg.runtime,
            mcp_servers=cfg.mcp_servers,
            toolservices=cfg.toolservices,
            telemetry=Telemetry(span_ratio=cfg.span_ratio, interval_s=cfg.metrics_interval),
            timeout_s=cfg.timeout,
            agents_may_miss=cfg.agents_may_miss,
            population=PopulationConfig(
                workers=cfg.workers,
                stagger_batch=cfg.stagger_batch,
                stagger_interval_s=cfg.stagger_interval,
                reuse_event_loop=cfg.reuse_event_loop,
                cap_tokens=cfg.cap_tokens,
                cap_requests=cfg.cap_requests,
                model=model,
                rhapsody_telemetry=cfg.rhapsody_telemetry,
                node_samplers=NODE_SAMPLERS[cfg.node_samplers],
                conversations=cfg.conversations,
            ),
        ),
        app=app,
    )
    try:
        await campaign.start_services()
        sampler = None
        if model is not None:
            sampler = VllmSampler(list(model.endpoints), api_key(model), cfg.vllm_interval)
            sampler.start()
        try:
            t0 = time.time()
            await campaign.run()
            logging.getLogger("miniapp").info("campaign done in %.1f s", time.time() - t0)
        finally:
            if sampler is not None:
                await asyncio.to_thread(sampler.stop)
                (run_dir / "vllm").mkdir(parents=True, exist_ok=True)
                # where the model servers are now: a requeued model job moves, and the sampler doesn't
                try:
                    moved = {"endpoints_at_end": read_endpoints(cfg.endpoints_file)}
                except OSError:  # a job that is starting again: no comparison of endpoints
                    moved = {}
                (run_dir / "vllm" / "vllm.json").write_text(json.dumps({**sampler.raw(), **moved}) + "\n")
            await campaign.stop_services()
        return campaign.check()
    except BaseException:  # why, written before the teardown, which can hang under Dragon
        import traceback

        (run_dir / "app").mkdir(parents=True, exist_ok=True)
        (run_dir / "app" / "workflow-error.txt").write_text(traceback.format_exc())
        raise
    finally:
        await campaign.close()


def main(argv=None) -> int:
    """Run the mini-app, assemble its summary, and return the exit status."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = parse(argv)
    if cfg.model == "openai" and not cfg.endpoints_file:
        raise SystemExit("--model openai needs --endpoints-file")
    run_dir = Path(cfg.run_dir or f"runs/miniapp-{cfg.agents}-{time.strftime('%Y%m%dT%H%M%S')}")
    if run_dir.is_dir() and any(run_dir.iterdir()):  # a second run's reports would join the first's
        raise SystemExit(f"{run_dir} is not empty: give a new run directory")
    run_dir.mkdir(parents=True, exist_ok=True)
    if float(os.environ.get("AUTONMI_STACKS") or 0) > 0:  # every thread's stack, every s seconds
        import faulthandler

        stacks = open(run_dir / "launcher-stacks.txt", "w")  # noqa: SIM115
        faulthandler.dump_traceback_later(float(os.environ["AUTONMI_STACKS"]), repeat=True, file=stacks)
    rc = asyncio.run(run_miniapp(cfg, run_dir))  # the campaign configures Flowgentic's export, and shuts it down
    summary = assemble(run_dir)
    print(
        f"[miniapp] assembled: {summary['agents']} agents, {summary['simulations']} simulations, "
        f"{summary['model_calls']} model calls; checks {'pass' if summary['ok'] else 'FAIL'}",
        flush=True,
    )
    return rc or (0 if summary["ok"] else 1)


if __name__ == "__main__":
    sys.exit(main())

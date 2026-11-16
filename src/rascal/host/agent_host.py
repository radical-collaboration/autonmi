"""An agent process: runs its share of the campaign's agents.

It opens the store, starts its own RHAPSODY session for simulations, connects to the tool service
and the model fleet, and builds the agent graph. After start-up it sets the collector's first
threshold (`gc.set_threshold(100_000, 10, 10)`); it starts agents in batches; once all have
started, it runs `gc.collect(); gc.freeze()` (the agent-host defaults, MTU-79). Each agent:

- runs its graph until it stops before a simulation (the graph's interrupt; the checkpoint is in
  the store), then submits the simulation, drops its state and waits;
- when the simulation ends, checks that the store holds the suspended checkpoint, and resumes from
  it (`ainvoke(None)`): the `simulate` tool finds the finished task by its key;
- ends when the model answers without a tool call. An agent that ends without a report is asked
  once to report (a deviation, counted).

`host_main` runs it as a process (a Dragon process, or a thread in local runs), reporting on a
control queue; `AgentHost` can be driven directly too.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, messages_to_dict

from rascal.config import HostConfig
from rascal.fleet import make_fleet
from rascal.host.compute import Compute, backend_workers, make_session
from rascal.store import open_store
from rascal.store.saver import StoreSaver
from rascal.telemetry import DONE, HOST, SIM_WAIT, AgentStates, GcTimer, LoopLag, ProcessSampler, percentiles
from rascal.toolservice.client import ToolServiceClient
from rascal.workflow import physics
from rascal.workflow.graph import build_graph, note_runs
from rascal.workflow.prompts import NUDGE, system_prompt, task_message
from rascal.workflow.tools import make_tools


@dataclass(slots=True)
class AgentRecord:
    cid: str
    t_start: float = 0.0
    t_end: float = 0.0
    finished: bool = False
    error: str | None = None
    suspensions: int = 0
    resumes: int = 0
    resumes_from_store: int = 0
    nudges: int = 0
    sim_wait_s: float = 0.0
    lookups: int = 0
    analyses: int = 0
    store_misses: int = 0  # analyses of a key a simulation wrote that the store did not have
    wrong_keys: list = field(default_factory=list)  # keys the model passed to analyze that no simulation returned
    sims: list = field(default_factory=list)  # (temperature, doping, result key)
    sim_budgets: dict = field(default_factory=dict)  # result key -> thinking budget of the call that chose it
    notes: int = 0  # calls to the note tool
    note_chars: int = 0
    note_runs: list = field(default_factory=list)  # notes at each decision point, in order (`graph.note_runs`)
    notes_misplaced: int = 0  # notes not at a decision point
    report: dict | None = None
    tool_s: dict = field(default_factory=lambda: defaultdict(float))


class AgentHost:
    def __init__(self, cfg: HostConfig, toolservice) -> None:
        self.cfg = cfg
        self.bench = cfg.bench
        self.toolservice = toolservice
        indices = range(cfg.first, cfg.first + cfg.count)
        self.candidates = {physics.cid_of(i): physics.candidate(i, self.bench) for i in indices}
        self.records = {cid: AgentRecord(cid) for cid in self.candidates}
        self.states = AgentStates(self.candidates)
        self.started = 0
        self.problems: list[str] = []
        self.errors: Counter[str] = Counter()
        self.conversations: dict[str, list] = {}  # the agents below `keep_conversations`, when they end

    async def start(self) -> None:
        t0 = time.perf_counter()
        self.store = open_store(self.cfg.store_spec)
        self.saver = StoreSaver(self.store)
        self.session, self.backend = await make_session(self.cfg.compute, self.cfg.workers)
        self.compute = Compute(self.session, self.cfg.store_spec, self.bench, backend_workers(self.backend))
        self.fleet = make_fleet(self.cfg.model, self.states, self.bench, share=self.cfg.cap_share)
        self.states.add_probe("gates", self.fleet.gate_snapshot)
        self.graph = build_graph(self.fleet, make_tools(self), self.saver, self.bench)
        self.system = system_prompt(self.bench)
        self.startup_s = time.perf_counter() - t0

    async def close(self, timeout: float = 120.0) -> None:
        try:
            await asyncio.wait_for(self.session.close(), timeout)
        except Exception as exc:  # noqa: BLE001 - a slow shutdown must not lose the run's data
            print(f"host {self.cfg.index}: session close: {type(exc).__name__}: {exc}", flush=True)

    # --- one agent ------------------------------------------------------------------------------

    async def run_agent(self, cid: str) -> None:
        rec = self.records[cid]
        rec.t_start = time.time()
        self.states.enter(cid, HOST)
        self.started += 1
        config = {"configurable": {"thread_id": cid}, "recursion_limit": 100}
        inp: dict | None = {
            "messages": [SystemMessage(self.system), HumanMessage(task_message(self.candidates[cid], self.bench))]
        }
        try:
            while True:
                out = await self.graph.ainvoke(inp, config, durability="exit")
                last = out["messages"][-1]
                if last.tool_calls:  # stopped before a simulation
                    calls = [c for c in last.tool_calls if c["name"] == "simulate"]
                    if not calls:
                        raise RuntimeError(f"stopped before {[c['name'] for c in last.tool_calls]}")
                    del out, last  # the agent's state lives in the store until it resumes
                    await self._suspend(cid, rec, calls, config)
                    inp = None
                    continue
                if rec.report is None and rec.nudges < 1:
                    rec.nudges += 1
                    inp = {"messages": [HumanMessage(NUDGE)]}
                    continue
                rec.finished = rec.report is not None
                if self.bench.plan_calls:
                    rec.note_runs, rec.notes_misplaced = note_runs(out["messages"], self.bench)
                if physics.index_of(cid) < self.cfg.keep_conversations:
                    self.conversations[cid] = messages_to_dict(out["messages"])
                break
        except Exception as exc:  # noqa: BLE001 - one agent's failure must not stop the others
            rec.error = f"{type(exc).__name__}: {exc}"[:500]
            self.errors[type(exc).__name__] += 1
            if len(self.problems) < 5:
                self.problems.append(f"{cid}: {''.join(traceback.format_exception(exc)[-6:])}"[:3000])
        finally:
            rec.t_end = time.time()
            self.states.enter(cid, DONE)

    async def _suspend(self, cid: str, rec: AgentRecord, calls: list, config: dict) -> None:
        rec.suspensions += 1
        t = time.perf_counter()
        self.states.enter(cid, SIM_WAIT)
        try:
            jobs = [
                self.compute.simulate(cid, c["id"], c["args"].get("temperature"), c["args"].get("doping"))
                for c in calls
            ]
            await asyncio.gather(*jobs)
        finally:
            self.states.enter(cid, HOST)
            rec.sim_wait_s += time.perf_counter() - t
        snapshot = await self.graph.aget_state(config)  # read back from the store
        if snapshot.next == ("simulate",):
            rec.resumes_from_store += 1
        rec.resumes += 1

    # --- the campaign ---------------------------------------------------------------------------

    async def run(self) -> dict:
        cfg = self.cfg
        gc.collect()
        _, t1, t2 = gc.get_threshold()
        gc.set_threshold(cfg.gc_threshold, t1, t2)
        lag, gct, sampler = LoopLag(), GcTimer(), ProcessSampler()
        lag.start()
        gct.start()
        sampler.start()
        self.states.start()
        cpu0 = os.times()
        t0 = time.time()
        tasks: list[asyncio.Task] = []
        cids = list(self.candidates)
        loop = asyncio.get_running_loop()
        for i in range(0, len(cids), cfg.start_batch):
            if i:
                await asyncio.sleep(cfg.start_interval_s)
            tasks += [loop.create_task(self.run_agent(cid)) for cid in cids[i : i + cfg.start_batch]]
        t_all_started = time.time()
        await asyncio.sleep(0)
        t = time.perf_counter()
        gc.collect()
        gc.freeze()
        freeze = {
            "at_s": round(time.time() - t0, 3),
            "call_s": round(time.perf_counter() - t, 4),
            "frozen": gc.get_freeze_count(),
        }
        await asyncio.gather(*tasks)
        wall = time.time() - t0
        cpu1 = os.times()
        self.states.stop()
        sampler.stop()
        gct.stop()
        lag.stop()
        return self.metrics(
            t0, wall, t_all_started - t0, cpu1.user + cpu1.system - cpu0.user - cpu0.system, lag, gct, sampler, freeze
        )

    def metrics(self, t0, wall, start_s, cpu_s, lag, gct, sampler, freeze) -> dict:
        recs = list(self.records.values())
        tools = Counter()
        for r in recs:
            tools.update(r.tool_s)
        model_wait = sum(v[1] for v in self.fleet.per_agent.values())
        model_service = sum(v[2] for v in self.fleet.per_agent.values())
        lifetimes = [r.t_end - r.t_start for r in recs if r.t_end]
        busy = sum(lifetimes)
        sim_wait = sum(r.sim_wait_s for r in recs)
        other_tools = sum(v for k, v in tools.items() if k != "simulate")  # simulate's wait is in sim_wait
        host = busy - model_wait - model_service - sim_wait - other_tools
        # The same agent-seconds, with the tools split into queue and run (M2's harness):
        # - a simulation's queue is submit to start in a worker; its run, start to result written;
        #   the rest of the agent's wait (the result back to the agent, the resume) is the host's;
        # - an MCP call's run is its time at the tool service, its queue the rest (queues and loops);
        # - analyze and report run in the agent process: tool run.
        c, ts = self.compute, self.toolservice
        sim_queue, sim_run = sum(c.queue_s), sum(c.run_s)
        mcp_total = sum(ts.total_s)
        mcp_run = sum(ts.at_service_s)
        in_process = sum(v for k, v in tools.items() if k not in ("simulate", "lookup_reference"))
        tool_queue = sim_queue + (mcp_total - mcp_run)
        tool_run = sim_run + mcp_run + in_process
        split = {
            "model_queue": round(model_wait, 1),
            "model_service": round(model_service, 1),
            "tool_queue": round(tool_queue, 1),
            "tool_run": round(tool_run, 1),
            "host": round(busy - model_wait - model_service - tool_queue - tool_run, 1),
            "total": round(busy, 1),
        }
        split_detail = {
            "simulation_queue": round(sim_queue, 1),
            "simulation_run": round(sim_run, 1),
            "simulation_return": round(sim_wait - sim_queue - sim_run, 1),
            "mcp_queue": round(mcp_total - mcp_run, 1),
            "mcp_run": round(mcp_run, 1),
            "in_process_tools": round(in_process, 1),
        }
        return {
            "index": self.cfg.index,
            "agents": len(recs),
            "t0": t0,
            "wall_s": round(wall, 3),
            "start_s": round(start_s, 3),
            "startup_s": round(self.startup_s, 3),
            "finished": sum(r.finished for r in recs),
            "errors": dict(self.errors),
            "problems": self.problems,
            "suspensions": sum(r.suspensions for r in recs),
            "resumes": sum(r.resumes for r in recs),
            "resumes_from_store": sum(r.resumes_from_store for r in recs),
            "nudges": sum(r.nudges for r in recs),
            "lookups": sum(r.lookups for r in recs),
            "analyses": sum(r.analyses for r in recs),
            "notes": sum(r.notes for r in recs),
            "note_chars": sum(r.note_chars for r in recs),
            "store_misses": sum(r.store_misses for r in recs),
            "analyze_wrong_keys": sum(len(r.wrong_keys) for r in recs),
            "wrong_key_examples": [(r.cid, k) for r in recs for k in r.wrong_keys][:5],
            "agent_lifetime_s": percentiles(lifetimes),
            "time_split_agent_s": {
                "model_queue": round(model_wait, 1),
                "model_service": round(model_service, 1),
                "simulation_wait": round(sim_wait, 1),
                "other_tools": round(other_tools, 1),
                "host": round(host, 1),
                "total": round(busy, 1),
            },
            "time_split": split,
            "time_split_detail": split_detail,
            "tool_s": {k: round(v, 2) for k, v in tools.items()},
            "states": self.states.summary(),
            "fleet": self.fleet.metrics(wall),
            "compute": self.compute.metrics(wall),
            "toolservice_client": self.toolservice.metrics(),
            "store": self.store.metrics(),
            "saver": self.saver.metrics(),
            "loop_lag": lag.weighted(),
            "gc": {**gct.summary(), "threshold": list(gc.get_threshold()), "freeze": freeze},
            "process": {**sampler.summary(), "cpu_s": round(cpu_s, 1), "cpu_share_of_wall": round(cpu_s / wall, 3)},
        }

    def agent_rows(self) -> list[dict]:
        rows = []
        per_agent = self.fleet.per_agent
        for r in self.records.values():
            d = asdict(r)
            d["tool_s"] = dict(r.tool_s)
            calls, wait, service, thinking = per_agent.get(r.cid, (0, 0.0, 0.0, 0))
            d.update(model_calls=calls, model_wait_s=wait, model_service_s=service)
            if self.bench.think_budget or self.bench.sim_cost_sigma:
                i = physics.index_of(r.cid)
                d.update(
                    think_budget=physics.think_budget(i, self.bench),
                    thinking_tokens=thinking,
                    cost_scale=round(physics.cost_scale(i, self.bench), 4),
                )
            d["sim_drawn_s"] = round(self.compute.thread_seconds.get(r.cid, 0.0), 3)
            rows.append(d)
        return rows

    def write_raw(self, raw_dir: str) -> None:
        d = Path(raw_dir)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"agents-{self.cfg.index}.jsonl", "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in self.agent_rows())
        (d / f"states-{self.cfg.index}.json").write_text(json.dumps(self.states.series_dict()))
        (d / f"fleet-{self.cfg.index}.json").write_text(json.dumps(self.fleet.raw()))
        (d / f"compute-{self.cfg.index}.json").write_text(json.dumps(self.compute.raw()))
        if self.conversations:
            with open(d / f"conversations-{self.cfg.index}.jsonl", "w") as f:
                f.writelines(json.dumps({"cid": c, "messages": m}) + "\n" for c, m in self.conversations.items())


def host_main(cfg: HostConfig, req_q, reply_q, ctrl_q, go_q) -> None:
    """One agent process: start, report ready, wait for the go, run, report, close."""
    try:
        asyncio.run(_host(cfg, req_q, reply_q, ctrl_q, go_q))
    except BaseException:
        ctrl_q.put(("host-failed", cfg.index, traceback.format_exc()[-4000:]))
        raise


async def _host(cfg: HostConfig, req_q, reply_q, ctrl_q, go_q) -> None:
    client = ToolServiceClient(req_q, reply_q, cfg.index)
    client.start()
    host = AgentHost(cfg, client)
    await host.start()
    ctrl_q.put(
        (
            "host-ready",
            cfg.index,
            {"pid": os.getpid(), "startup_s": round(host.startup_s, 2), "workers": host.compute.workers},
        )
    )
    await asyncio.to_thread(go_q.get)
    try:
        m = await host.run()
        if cfg.raw_dir:
            host.write_raw(cfg.raw_dir)
        ctrl_q.put(("host-done", cfg.index, m))
    finally:
        client.stop()
        await host.close()

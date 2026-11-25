"""An agent process: runs its share of the campaign's agents on Flowgentic's agent host.

It opens the store, starts its own RHAPSODY session for simulations, connects to the tool service
and the model fleet, and builds the agent graph, with Flowgentic's checkpointer on the store. Then
Flowgentic's `AgentHost` runs the agents: it sets the collector's first threshold
(`gc.set_threshold(100_000, 10, 10)`), starts agents in batches, and once all have started runs
`gc.collect(); gc.freeze()` (the agent-host defaults, MTU-79). Each agent:

- runs its graph until its `simulate` tool suspends it (Flowgentic's task tool: the checkpoint is
  in the store, the agent's state dropped); the host awaits the simulation and resumes the agent
  from the store, and `simulate` finds the finished task by its key;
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

from flowgentic.host import Agent, AgentState, Collector, Finished, Stagger, Suspended
from flowgentic.host import AgentHost as FlowgenticHost
from flowgentic.langgraph import GraphRunner, KeyValueSaver
from langchain_core.messages import HumanMessage, SystemMessage, messages_to_dict
from langchain_core.utils.function_calling import convert_to_openai_tool

from autonmi.demo.config import HostConfig
from autonmi.demo.fleet import make_fleet
from autonmi.demo.host.compute import Compute, backend_workers, make_session
from autonmi.demo.store import open_store
from autonmi.demo.telemetry import AgentStates, ProcessSampler, live, percentiles
from autonmi.demo.toolservice.client import ToolServiceClient
from autonmi.demo.workflow import physics
from autonmi.demo.workflow.graph import build_graph, note_runs
from autonmi.demo.workflow.prompts import NUDGE, system_prompt, task_message
from autonmi.demo.workflow.tools import make_tools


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
    call_budgets: dict = field(default_factory=dict)  # simulate call id -> that budget, until the simulation ends
    notes: int = 0  # calls to the note tool
    note_chars: int = 0
    note_runs: list = field(default_factory=list)  # notes at each decision point, in order (`graph.note_runs`)
    notes_misplaced: int = 0  # notes not at a decision point
    report: dict | None = None
    tool_s: dict = field(default_factory=lambda: defaultdict(float))


class _Runner(GraphRunner):
    """Flowgentic's graph runner, with the records: suspensions, resumes checked against the store,
    and the nudge to an agent that ends without a report."""

    def __init__(self, host: AgentHost, graph) -> None:
        super().__init__(graph, config={"recursion_limit": 100}, durability="exit")
        self.host = host

    async def start(self, agent: Agent):
        return await self._after(agent, await super().start(agent))

    async def resume(self, agent: Agent, done: dict):
        rec = self.host.records[agent.id]
        # Read back from the store; keep only the answer: the snapshot is the agent's whole state,
        # and the agent runs on, through its model calls' admission waits, before this returns.
        if (await self.graph.aget_state(self._config(agent))).next:
            rec.resumes_from_store += 1
        rec.resumes += 1
        return await self._after(agent, await super().resume(agent, done))

    async def _after(self, agent: Agent, step):
        rec = self.host.records[agent.id]
        if isinstance(step, Suspended):
            rec.suspensions += 1
            return step
        if isinstance(step, Finished):
            if rec.report is None and rec.nudges < 1:
                rec.nudges += 1
                nudge = Agent(agent.id, {"messages": [HumanMessage(NUDGE)]}, agent.config)
                return await self.start(nudge)
            rec.finished = rec.report is not None
            ended = getattr(self.host, "_ended", None)  # the conversation at its end, for the notes
            if ended is not None:
                ended(agent.id, step.output)
        return step


class AgentHost:
    def __init__(self, cfg: HostConfig, toolservice) -> None:
        self.cfg = cfg
        self.bench = cfg.bench
        self.toolservice = toolservice
        indices = range(cfg.first, cfg.first + cfg.count)
        self.candidates = {physics.cid_of(i): physics.candidate(i, self.bench) for i in indices}
        self.records = {cid: AgentRecord(cid) for cid in self.candidates}
        self.states = AgentStates(self.candidates)
        self.problems: list[str] = []
        self.errors: Counter[str] = Counter()
        self.conversations: dict[str, list] = {}  # the agents below `keep_conversations`, when they end
        self.telemetry: live.LiveTelemetry | None = None  # the stream to the live dashboard, with `cfg.live`

    async def start(self) -> None:
        t0 = time.perf_counter()
        self.store = open_store(self.cfg.store_spec)
        self.saver = KeyValueSaver(self.store)
        if self.cfg.live is not None:
            # One SDK per process: a local run's agent hosts are threads of one process, named for it.
            instance = "local" if self.cfg.compute == "local" else f"agents-{self.cfg.index}"
            self.telemetry = live.configure(self.cfg.live, instance)
        self.session, self.backend = await make_session(self.cfg.compute, self.cfg.workers)
        if self.telemetry is not None and self.cfg.live.rhapsody:
            await self.session.start_telemetry(**self.telemetry.rhapsody_options())
        self.compute = Compute(
            self.session, self.cfg.store_spec, self.bench, backend_workers(self.backend), self.toolservice
        )
        self.compute.on_sim = self._on_sim
        self.fleet = make_fleet(self.cfg.model, self.states, self.bench, share=self.cfg.cap_share)
        self.states.add_probe("gates", self.fleet.gate_snapshot)
        self.tools = make_tools(self)
        self.graph = build_graph(self.fleet, self.tools, self.saver, self.bench, on_budget=self._on_budget)
        self.system = system_prompt(self.bench)
        self.startup_s = time.perf_counter() - t0

    def _ended(self, cid: str, output) -> None:
        """An agent's conversation at its end: its notes per decision point, and kept for the rate
        probe when its index is below `keep_conversations`."""
        messages = output.get("messages") if isinstance(output, dict) else None
        if not messages:
            return
        rec = self.records[cid]
        if self.bench.plan_calls:
            rec.note_runs, rec.notes_misplaced = note_runs(messages, self.bench)
        if physics.index_of(cid) < self.cfg.keep_conversations:
            self.conversations[cid] = messages_to_dict(messages)

    def _on_budget(self, cid: str, call_id: str, budget: int) -> None:
        self.records[cid].call_budgets[call_id] = budget

    def _on_sim(self, cid: str, call_id: str, temperature: float, doping: float, key: str) -> None:
        rec = self.records[cid]
        budget = rec.call_budgets.pop(call_id, 0)
        if not any(s[2] == key for s in rec.sims):
            rec.sims.append((temperature, doping, key))
            if budget:
                rec.sim_budgets[key] = budget

    async def close(self, timeout: float = 120.0) -> None:
        try:
            await asyncio.wait_for(self.session.close(), timeout)
        except Exception as exc:  # noqa: BLE001 - a slow shutdown must not lose the run's data
            print(f"host {self.cfg.index}: session close: {type(exc).__name__}: {exc}", flush=True)
        if self.telemetry is not None:
            self.telemetry = None
            try:
                await asyncio.to_thread(live.release)
            except Exception as exc:  # noqa: BLE001 - the stream must not fail the run
                print(f"host {self.cfg.index}: live telemetry: {type(exc).__name__}: {exc}", flush=True)

    def _done(self, result, output) -> None:
        self.fleet.agent_done(result.id)  # the agent makes no more model calls
        rec = self.records[result.id]
        rec.t_start, rec.t_end = result.t_start, result.t_end
        if result.status == "failed":
            rec.error = result.error
            kind = (result.error or "Error").split(":", 1)[0]
            self.errors[kind] += 1
            if len(self.problems) < 5:
                self.problems.append(f"{result.id}: {result.error}"[:3000])
        elif result.status == "interrupted":
            rec.error = f"interrupted: {result.interrupts!r}"[:500]
            self.errors["Interrupted"] += 1
        elif result.status == "cancelled":  # the host was cancelled while the agent ran
            rec.error = "cancelled"
            self.errors["Cancelled"] += 1

    # --- the campaign ---------------------------------------------------------------------------

    async def run(self) -> dict:
        cfg = self.cfg
        sampler = ProcessSampler()
        sampler.start()
        self.states.start()
        host = FlowgenticHost(
            _Runner(self, self.graph),
            max_live_agents=max(1, cfg.count),
            stagger=Stagger(batch=cfg.start_batch, interval_s=cfg.start_interval_s),
            collector=Collector(threshold=cfg.gc_threshold),
            on_done=self._done,
            states=self.states,
        )
        agents = [
            Agent(cid, {"messages": [SystemMessage(self.system), HumanMessage(task_message(c, self.bench))]})
            for cid, c in self.candidates.items()
        ]
        cpu0 = os.times()
        t0 = time.time()
        if self.telemetry is not None:
            with live.agents_context():  # each agent's spans a trace of its own, not under RHAPSODY's session
                report = await host.run(agents)
        else:
            report = await host.run(agents)
        wall = time.time() - t0
        cpu1 = os.times()
        self.states.stop()
        sampler.stop()
        for cid, (calls, seconds) in self.toolservice.lookups_by_agent.items():
            rec = self.records.get(cid)
            if rec is not None:
                rec.lookups += calls
                rec.tool_s["lookup_reference"] += seconds
        freeze = report.collector.get("freeze") or {}
        return self.metrics(
            t0, wall, freeze.get("at_s", 0.0), cpu1.user + cpu1.system - cpu0.user - cpu0.system, report, sampler
        )

    def metrics(self, t0, wall, start_s, cpu_s, report, sampler) -> dict:
        recs = list(self.records.values())
        tools = Counter()
        for r in recs:
            tools.update(r.tool_s)
        model_wait = sum(v[1] for v in self.fleet.per_agent.values())
        model_service = sum(v[2] for v in self.fleet.per_agent.values())
        lifetimes = [r.t_end - r.t_start for r in recs if r.t_end]
        busy = sum(lifetimes)
        # agent-seconds waiting for a simulation, suspended or not (Flowgentic's TOOL_WAIT)
        sim_wait = self.states.agent_seconds()[AgentState.TOOL_WAIT]
        other_tools = sum(v for k, v in tools.items() if k != "simulate")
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
        collector = dict(report.collector)
        freeze = collector.pop("freeze", {})
        collector.pop("settings", None)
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
            "saver": self.saver.stats(),
            "loop_lag": report.loop_lag,
            "gc": {**collector, "threshold": [self.cfg.gc_threshold, *gc.get_threshold()[1:]], "freeze": freeze},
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
            try:  # the tools as the model servers saw them, for the rate probe
                (d / "tools.json").write_text(json.dumps([convert_to_openai_tool(t) for t in self.tools]))
            except Exception as exc:  # noqa: BLE001 - the probe falls back to the tools' own schemas
                print(f"host {self.cfg.index}: tools.json: {type(exc).__name__}: {exc}", flush=True)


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

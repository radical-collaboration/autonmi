"""Where simulations run, and what a dead worker costs (`autonmi.pools`), with the toy application in
`recovery_toy.py`: locally, and under Dragon on a node, by hand.

A simulation's worker killed with SIGKILL fails the tasks it was running; the population counts them
as lost, runs them again (`PopulationConfig.retries`), and goes on. Locally that needs the framework's
pools, which replace themselves: a plain `ProcessPoolExecutor` fails every later task too. Simulations
given GPUs see one each, a campaign shares its simulation GPUs among its populations, and simulations on
CPUs see none.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import multiprocessing
import os
import subprocess
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def _missing(*modules: str) -> list[str]:
    out = []
    for m in modules:
        try:
            if importlib.util.find_spec(m) is None:
                out.append(m)
        except ModuleNotFoundError:
            out.append(m)
    return out


NEEDS = _missing("flowgentic.loop", "wfMiniAPI.api", "radical.asyncflow", "cloudpickle")
pytestmark = [
    pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}"),
    pytest.mark.skipif(sys.platform == "win32", reason="kills workers with SIGKILL"),
]


def plain_spawn_pool(workers: int) -> ProcessPoolExecutor:
    """The executor before the framework's pools: a plain pool of spawned processes."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def _cuda_gpus() -> list[int]:
    """This machine's GPUs, if PyTorch is here and sees any; else none."""
    if _missing("torch"):
        return []
    import torch

    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


def _population(tmp_path, toy, **settings):
    from autonmi.demo.store import forget_store, open_store
    from autonmi.population import PopulationConfig, run_population

    cfg = PopulationConfig(stagger_interval_s=0.0, **settings)
    spec = f"memory:recovery-{tmp_path.name}"
    try:
        return asyncio.run(run_population(toy, 0, list(toy.agents()), tmp_path, cfg, open_store(spec), spec))
    finally:
        forget_store(spec)


# --- lost workers ------------------------------------------------------------------------------------


def test_lost_tells_a_dead_worker_from_the_tasks_own_error():
    from autonmi.pools import lost

    dragon = RuntimeError("Dragon worker 3 on node1 exited with code -9 while running task.000009")
    assert lost(dragon)
    assert lost(RuntimeError("no Dragon worker for ('node1', (1,)): worker 4 could not start"))
    assert lost(BrokenProcessPool("A process in the process pool was terminated abruptly"))
    wrapped = RuntimeError("the simulation's task failed")
    wrapped.__cause__ = dragon
    assert lost(wrapped)
    assert lost(f"RuntimeError: {dragon}")  # as Flowgentic's task records keep it
    assert lost(f"SimulationFailed: the simulation's task failed: RuntimeError: {dragon}")  # as a row does
    assert lost("BrokenProcessPool: A process in the process pool was terminated abruptly")
    assert not lost(ValueError("Dragon worker 3 on node1 exited with code -9 while running task.000009"))
    # in text, only the errors' own types count, not words in another error's message
    assert not lost("ValueError: Dragon worker 3 on node1 exited with code -9 while running task.000009")
    assert not lost("ValueError: the BrokenProcessPool of my own code")
    assert not lost("ValueError: no Dragon worker for this input")
    assert not lost(RuntimeError("the simulation diverged"))
    assert not lost("ValueError: no double of -1")
    assert not lost(None)


def test_a_spawn_pool_replaces_itself_when_a_worker_dies():
    from recovery_toy import simulate

    from autonmi.pools import SpawnPool

    pool = SpawnPool(2)
    try:
        with pytest.raises(BrokenProcessPool):
            pool.submit(simulate, 1, True).result(timeout=60)
        assert pool.submit(simulate, 2).result(timeout=60)["y"] == 4
        assert pool.replaced == 1
    finally:
        pool.shutdown()


def test_a_spawn_pool_refuses_tasks_after_shutdown():
    """A pool that broke and was then shut down stays shut: it does not replace itself."""
    from recovery_toy import simulate

    from autonmi.pools import GpuPools, SpawnPool

    pool = SpawnPool(1)
    with pytest.raises(BrokenProcessPool):
        pool.submit(simulate, 1, True).result(timeout=60)
    pool.shutdown()
    with pytest.raises(RuntimeError, match="after shutdown"):
        pool.submit(simulate, 2)
    assert pool.replaced == 0
    pools = GpuPools([0])
    pools.shutdown()
    with pytest.raises(RuntimeError, match="after shutdown"):
        pools.submit(simulate, 2)


def test_gpu_pools_do_not_deadlock_when_a_worker_dies_while_tasks_are_submitted():
    """The pool's manager thread fails a dead pool's tasks under its own lock, and their callbacks
    count them down, while the event loop's thread goes on submitting: the two must not wait for each
    other. A slow callback widens the window. In a process of its own, with a watchdog."""
    code = textwrap.dedent(
        f"""
        import faulthandler, multiprocessing, os, signal, sys, threading, time
        sys.path.insert(0, {str(HERE)!r})
        from concurrent.futures.process import BrokenProcessPool
        from recovery_toy import simulate
        from autonmi.pools import GpuPools

        def watchdog():
            time.sleep(40)
            faulthandler.dump_traceback(all_threads=True)
            for p in multiprocessing.active_children():
                os.kill(p.pid, signal.SIGKILL)
            os._exit(3)

        for v in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
            os.environ.pop(v, None)
        pools = GpuPools([0], slots=2)
        pools.submit(simulate, 0).result(timeout=60)  # both workers up
        threading.Thread(target=watchdog, daemon=True).start()
        killer = pools.submit(simulate, 1, True)
        queued = [pools.submit(simulate, i) for i in range(200)]
        queued[0].add_done_callback(lambda f: time.sleep(0.5))
        t0 = time.time()
        while time.time() - t0 < 3:
            try:
                pools.submit(simulate, 2)
            except BrokenProcessPool:
                pass
            time.sleep(0.0005)
        print("no deadlock", pools.replaced, type(killer.exception(timeout=30)).__name__, flush=True)
        for p in multiprocessing.active_children():
            os.kill(p.pid, signal.SIGKILL)
        os._exit(0)
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0 and "no deadlock" in proc.stdout, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert proc.stdout.split()[-1] == "BrokenProcessPool"


def test_locally_a_dead_worker_fails_every_task_in_its_pool(tmp_path):
    """A process pool breaks as a whole: the dead worker's tasks fail, and so do the others running
    or queued in it then; later tasks go to its replacement. The population goes on."""
    from recovery_toy import Toy, total

    from autonmi.pools import lost

    result = _population(tmp_path, Toy(12, killer=2), workers=2, executor="autonmi.pools:spawn_pool", retries=0)
    rows = {r["agent_id"]: r for r in result.rows}
    failed = sorted(a for a, r in rows.items() if r["status"] == "failed")
    assert "a2" in failed and len(failed) > 1, failed  # more than the killer: its pool's other tasks
    assert all(lost(rows[a]["error"]) for a in failed), [rows[a]["error"] for a in failed]
    for a, r in rows.items():
        if a not in failed:
            assert r["status"] == "done" and r["result"]["total"] == total(int(a[1:])), r
    assert result.stats["lost_tasks"] >= len(failed), result.stats  # a pool is replaced at the next task, if any


def test_one_agent_at_a_time_a_dead_worker_fails_only_its_agent(tmp_path):
    """One agent at a time, so the broken pool held only the killer's tasks."""
    from recovery_toy import Toy, total

    from autonmi.pools import lost

    result = _population(
        tmp_path, Toy(6, killer=2), workers=2, max_live=1, executor="autonmi.pools:spawn_pool", retries=0
    )
    rows = {r["agent_id"]: r for r in result.rows}
    assert rows["a2"]["status"] == "failed" and lost(rows["a2"]["error"]), rows["a2"]
    for i in (0, 1, 3, 4, 5):
        assert rows[f"a{i}"]["status"] == "done" and rows[f"a{i}"]["result"]["total"] == total(i), rows[f"a{i}"]
    stats = result.stats
    assert list(stats["lost_tasks_by_agent"]) == ["a2"] and stats["lost_tasks"] in (1, 2), stats
    assert stats["pool_replaced"] == 1


def test_a_plain_process_pool_fails_every_task_after_a_death(tmp_path):
    """Why the framework's pools replace themselves."""
    from recovery_toy import Toy

    from autonmi.pools import lost

    result = _population(
        tmp_path, Toy(6, killer=2), workers=2, max_live=1, executor=f"{__name__}:plain_spawn_pool", retries=0
    )
    rows = {r["agent_id"]: r for r in result.rows}
    assert [rows[f"a{i}"]["status"] for i in range(6)] == ["done", "done"] + ["failed"] * 4
    assert all(lost(rows[f"a{i}"]["error"]) for i in range(2, 6))
    assert result.stats["pool_replaced"] is None


# --- running lost simulations again ------------------------------------------------------------------


@pytest.mark.parametrize("suspend", [True, False])
def test_a_lost_simulation_runs_again_and_its_agent_finishes(tmp_path, suspend):
    """Its first run kills its worker; the second, with the same arguments, gives the same result as a
    run where nothing died."""
    from recovery_toy import Toy, total

    toy = Toy(6, killer=2, marker=str(tmp_path / "died-once"), suspend=suspend)
    result = _population(tmp_path, toy, workers=2, max_live=1, executor="autonmi.pools:spawn_pool")
    rows = {r["agent_id"]: r for r in result.rows}
    for i in range(6):
        assert rows[f"a{i}"]["status"] == "done" and rows[f"a{i}"]["result"]["total"] == total(i), rows[f"a{i}"]
    runner, stats = result.stats["runner"], result.stats
    assert runner["lost"] == stats["lost_tasks"] >= 1 and runner["rerun"] == runner["lost"], stats
    assert runner["lost_for_good"] == 0 and list(stats["lost_tasks_by_agent"]) == ["a2"]
    assert rows["a2"]["tasks_ok"] == 2 and rows["a2"]["tasks_failed"] == runner["lost"]
    assert runner["simulations"] == 12  # the agents' simulations, not their runs
    assert rows["a2"]["suspensions"] == (2 if suspend else 0)


def test_with_many_agents_live_every_lost_simulation_runs_again(tmp_path):
    """One death fails every task in its pool, the others' too: each runs again, and every agent
    finishes with the result of a run where nothing died."""
    from recovery_toy import Toy, total

    toy = Toy(12, killer=2, marker=str(tmp_path / "died-once"))
    result = _population(tmp_path, toy, workers=2, executor="autonmi.pools:spawn_pool")
    rows = {r["agent_id"]: r for r in result.rows}
    for i in range(12):
        assert rows[f"a{i}"]["status"] == "done" and rows[f"a{i}"]["result"]["total"] == total(i), rows[f"a{i}"]
    runner, stats = result.stats["runner"], result.stats
    assert runner["lost"] == stats["lost_tasks"] == runner["rerun"] >= 1 and runner["lost_for_good"] == 0, stats


def test_on_gpu_pools_with_many_agents_live_every_lost_simulation_runs_again(tmp_path, monkeypatch):
    """The same on a GPU's pool of two workers, where a death used to hang the population."""
    from recovery_toy import Toy, total

    _no_gpu_variables(monkeypatch)
    toy = Toy(40, killer=0, marker=str(tmp_path / "died-once"))
    result = _population(tmp_path, toy, gpus=[0], gpu_slots=2)
    rows = {r["agent_id"]: r for r in result.rows}
    for i in range(40):
        assert rows[f"a{i}"]["status"] == "done" and rows[f"a{i}"]["result"]["total"] == total(i), rows[f"a{i}"]
    runner, stats = result.stats["runner"], result.stats
    assert runner["lost"] == stats["lost_tasks"] == runner["rerun"] >= 1, stats


@pytest.mark.parametrize("suspend", [True, False])
@pytest.mark.parametrize("max_retries", [None, 1])
def test_each_lost_task_is_counted_once(tmp_path, suspend, max_retries):
    """A task left to fail is counted once, however many rounds its fan-out's other calls run again."""
    from recovery_toy import Toy

    toy = Toy(3, killer=1, suspend=suspend)  # a1's second simulation kills its worker every time
    result = _population(
        tmp_path, toy, workers=2, max_live=1, executor="autonmi.pools:spawn_pool", max_retries=max_retries
    )
    runner, stats = result.stats["runner"], result.stats
    assert runner["lost"] == stats["lost_tasks"], stats
    assert runner["lost"] == runner["rerun"] + runner["lost_for_good"], runner
    assert 1 <= runner["lost_for_good"] <= 2, runner  # a1's two calls at most


def test_max_retries_is_spent_only_when_it_stops_a_run_again(tmp_path):
    from recovery_toy import Toy

    settings = {"workers": 2, "max_live": 1, "executor": "autonmi.pools:spawn_pool"}
    result = _population(tmp_path, Toy(3), max_retries=0, **settings)
    assert result.stats["runner"]["lost"] == 0 and not result.stats["runner"]["max_retries_spent"], result.stats


def test_a_simulation_whose_worker_always_dies_fails_its_agent_after_retries_plus_one_runs(tmp_path):
    from recovery_toy import Toy

    from autonmi.pools import lost

    result = _population(tmp_path, Toy(3, killer=1), workers=2, max_live=1, executor="autonmi.pools:spawn_pool")
    rows = {r["agent_id"]: r for r in result.rows}
    assert [rows[f"a{i}"]["status"] for i in range(3)] == ["done", "failed", "done"]
    assert "its worker died in each of its 3 runs" in rows["a1"]["error"] and lost(rows["a1"]["error"])
    assert result.stats["runner"]["lost_for_good"] >= 1


def test_a_simulations_own_error_is_not_run_again(tmp_path):
    from recovery_toy import Toy

    result = _population(tmp_path, Toy(3, failer=1), workers=2, executor="autonmi.pools:spawn_pool")
    rows = {r["agent_id"]: r for r in result.rows}
    assert rows["a1"]["status"] == "failed" and "diverged" in rows["a1"]["error"]
    assert result.stats["runner"]["rerun"] == 0 and result.stats["lost_tasks"] == 0


def test_max_retries_caps_the_runs_again_of_the_whole_population(tmp_path):
    from recovery_toy import Toy

    from autonmi.pools import lost

    settings = {"workers": 2, "max_live": 1, "executor": "autonmi.pools:spawn_pool"}
    result = _population(tmp_path / "zero", Toy(3, killer=1, marker=str(tmp_path / "once")), max_retries=0, **settings)
    a1 = {r["agent_id"]: r for r in result.rows}["a1"]
    assert a1["status"] == "failed" and "has run max_retries=0 again" in a1["error"] and lost(a1["error"]), a1
    assert result.stats["runner"]["rerun"] == 0 and result.stats["runner"]["max_retries_spent"]
    result = _population(tmp_path / "one", Toy(3, killer=1), max_retries=1, **settings)  # always dies
    rows = {r["agent_id"]: r for r in result.rows}
    assert [rows[f"a{i}"]["status"] for i in range(3)] == ["done", "failed", "done"]
    assert "max_retries=1" in rows["a1"]["error"], rows["a1"]  # the cap stopped it, not its own retries
    assert result.stats["runner"]["rerun"] == 1 and result.stats["runner"]["max_retries_spent"]


def test_each_new_run_goes_to_the_variant_with_the_fewest_in_flight():
    """The runner's choice among a scripted agent's tool variants, one per GPU under Dragon."""
    from concurrent.futures import Future

    from autonmi.scripted import ScriptedAgent, ScriptRunner

    class Runtime:
        def __init__(self):
            self.sent = []

        def submit(self, tool, agent_id, call_id, args, scope=""):
            self.sent.append((tool, Future()))
            return self.sent[-1][1]

    runtime = Runtime()
    agent = ScriptedAgent(start=dict, step=None, simulate="gpu0")
    runner = ScriptRunner(None, agent, runtime, None, variants=["gpu0", "gpu1"])
    for c in range(3):
        runner._submit("a0", f"c{c}", {}, "0")
    runtime.sent[1][1].set_result(1)  # gpu1's only run ends
    runner._submit("a0", "c3", {}, "0")
    assert [tool for tool, _ in runtime.sent] == ["gpu0", "gpu1", "gpu0", "gpu1"]


def test_several_gpus_for_tool_calling_agents_are_refused():
    from autonmi.agent import ToolAgent
    from autonmi.pools import on_dragon_gpus

    with pytest.raises(ValueError, match="takes one GPU"):
        on_dragon_gpus(ToolAgent(system_prompt="", tools=[]), [0, 1])


def test_negative_retries_are_refused():
    from autonmi.scripted import ScriptedAgent, ScriptRunner

    with pytest.raises(ValueError, match="retries"):
        ScriptRunner(None, ScriptedAgent(start=dict, step=None, simulate=None), None, None, retries=-1)
    with pytest.raises(ValueError, match="max_retries"):
        ScriptRunner(None, ScriptedAgent(start=dict, step=None, simulate=None), None, None, max_retries=-1)


# --- GPUs ---------------------------------------------------------------------------------------------


def _no_gpu_variables(monkeypatch) -> None:
    from autonmi.pools import GPU_VARIABLES

    for name in GPU_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_gpu_pools_give_each_task_one_gpu_and_spread_them(monkeypatch):
    _no_gpu_variables(monkeypatch)
    from recovery_toy import simulate

    from autonmi.pools import GpuPools, SpawnPool

    pools = GpuPools([3, 5], slots=2)
    try:
        seen = [f.result(timeout=60)["gpu"] for f in [pools.submit(simulate, i) for i in range(8)]]
    finally:
        pools.shutdown()
    assert set(seen) == {"3", "5"}, seen
    hidden = SpawnPool(1, gpu="")
    try:
        assert hidden.submit(simulate, 1).result(timeout=60)["gpu"] == ""
    finally:
        hidden.shutdown()


def test_a_population_on_gpus_runs_each_simulation_on_one_of_them(tmp_path):
    """With this machine's GPUs if CUDA sees any (and then CUDA sees one per simulation), or with
    made-up ids, which only the variable carries."""
    from recovery_toy import Toy, total

    gpus = _cuda_gpus()
    cuda = bool(gpus)
    gpus = gpus or [0, 1]
    result = _population(tmp_path, Toy(8, cuda=cuda), gpus=gpus, gpu_slots=2)
    sims = []
    for r in result.rows:
        i = int(r["agent_id"][1:])
        assert r["status"] == "done" and r["result"]["total"] == total(i), r
        sims += r["result"]["sims"]
    assert {s["gpu"] for s in sims} == {str(g) for g in gpus}, sims
    if cuda:
        assert all(s["devices"] == 1 for s in sims)
        assert len({s["uuid"] for s in sims}) == len(gpus)
    assert os.getpid() not in {s["pid"] for s in sims}


def test_gpu_ids_are_positions_in_the_jobs_list(monkeypatch):
    from recovery_toy import simulate

    from autonmi.pools import GpuPools, gpu_env, local_gpus, split_gpus

    _no_gpu_variables(monkeypatch)
    assert gpu_env(3) == {"CUDA_VISIBLE_DEVICES": "3"} and local_gpus() in ([], list(range(len(local_gpus()))))
    assert gpu_env("") == {"CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    assert gpu_env(1) == {"CUDA_VISIBLE_DEVICES": "6"} and local_gpus() == [0, 1]
    with pytest.raises(ValueError, match="not one of this job's"):
        gpu_env(2)
    pools = GpuPools([0, 1])
    try:
        assert {f.result(timeout=60)["gpu"] for f in [pools.submit(simulate, i) for i in range(4)]} == {"4", "6"}
    finally:
        pools.shutdown()
    assert split_gpus([0, 1, 2, 3], 1, 2) == [1, 3] and split_gpus([0, 1], 2, 3) == [0]


def test_gpus_are_cudas_when_it_names_one_else_rocrs(monkeypatch):
    """Slurm can set both, to the same list, on NVIDIA nodes, where CUDA ignores ROCR's. The lists
    differ here only to show which one is read."""
    from autonmi.pools import gpu_env, local_gpus

    _no_gpu_variables(monkeypatch)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")  # set and empty: ROCr sees no GPU
    with pytest.raises(ValueError, match="ROCR_VISIBLE_DEVICES="):
        gpu_env(0)
    assert local_gpus() == []
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,3,5")  # AMD: only ROCR's, so that HIP numbers from 0
    assert gpu_env(1) == {"ROCR_VISIBLE_DEVICES": "3"} and local_gpus() == [0, 1, 2]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpu_env(1) == {"ROCR_VISIBLE_DEVICES": "3"} and local_gpus() == [0, 1, 2]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    assert gpu_env(1) == {"CUDA_VISIBLE_DEVICES": "6"} and local_gpus() == [0, 1]
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES=4,6"):
        gpu_env(2)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,6")  # HIP reads its own variable before CUDA's
    assert gpu_env(1) == {"CUDA_VISIBLE_DEVICES": "6", "HIP_VISIBLE_DEVICES": "6"}


def test_cpu_simulations_in_worker_processes_see_no_gpu(tmp_path, monkeypatch):
    """Even when this process sees GPUs, as a job shared with model servers does."""
    from recovery_toy import Toy

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    for executor in ("autonmi.pools:spawn_pool", f"{__name__}:plain_spawn_pool"):
        result = _population(tmp_path / executor.split(":")[1], Toy(3), workers=2, executor=executor)
        assert {s["gpu"] for r in result.rows for s in r["result"]["sims"]} == {""}, executor


def _campaign(tmp_path, toy, **settings):
    """The toy as a campaign in this process, with the campaign's settings."""
    from concurrent.futures import ThreadPoolExecutor

    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import ConcurrentExecutionBackend

    from autonmi import Campaign, CampaignConfig
    from autonmi.population import PopulationConfig

    async def run():
        flow = await WorkflowEngine.create(
            backend=await ConcurrentExecutionBackend(ThreadPoolExecutor(2)), work_dir=str(tmp_path)
        )
        cfg = CampaignConfig(
            run_dir=str(tmp_path / "run"),
            telemetry=None,
            population=PopulationConfig(workers=2, stagger_interval_s=0.0),
            **settings,
        )
        campaign = Campaign(flow, toy, cfg)
        try:
            await campaign.start_services()
            try:
                await campaign.run()
            finally:
                await campaign.stop_services()
                await campaign.close()
        finally:
            await flow.shutdown()
        return campaign

    return asyncio.run(run())


def _gpus_by_population(campaign) -> list[set]:
    return [{s["gpu"] for r in p.rows for s in r["result"]["sims"]} for p in campaign.results]


def test_a_campaign_shares_its_simulation_gpus_among_its_populations(tmp_path, monkeypatch):
    from recovery_toy import Toy

    _no_gpu_variables(monkeypatch)
    campaign = _campaign(tmp_path / "list", Toy(8), populations=2, simulation_gpus=[0, 1, 2])
    assert _gpus_by_population(campaign) == [{"0", "2"}, {"1"}]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,7")  # "all": the job's GPUs, numbered from 0
    campaign = _campaign(tmp_path / "all", Toy(8), populations=3, simulation_gpus="all")
    assert _gpus_by_population(campaign) == [{"5"}, {"7"}, {"5"}]


def test_a_campaign_refuses_simulation_gpus_it_cannot_read(tmp_path, monkeypatch):
    from recovery_toy import Toy

    from autonmi import Campaign, CampaignConfig

    _no_gpu_variables(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for bad, match in (("most", "None, 'all', a list"), ("all", "no GPU")):
        campaign = Campaign(None, Toy(2), CampaignConfig(run_dir=str(tmp_path / bad), simulation_gpus=bad))
        with pytest.raises(ValueError, match=match):
            campaign._node_gpus(None)


def test_a_campaign_shares_its_gpus_the_same_way_under_dragon(tmp_path):
    """Under Dragon, as locally, a population may get several GPUs: a population of scripted agents
    takes them, and one of tool-calling agents refuses them when it builds its agent."""
    from recovery_toy import Toy

    from autonmi import Campaign, CampaignConfig

    def shares(name: str, runtime: str, gpus: list[int], n: int):
        cfg = CampaignConfig(run_dir=str(tmp_path / name), runtime=runtime, simulation_gpus=gpus)
        return Campaign(None, Toy(2), cfg)._population_gpus([None] * n)  # one node: nothing placed

    assert shares("dragon", "dragon", [0, 1, 2, 3], 2) == [[0, 2], [1, 3]]
    assert shares("dragon-shared", "dragon", [0, 1], 3) == [[0], [1], [0]]
    assert shares("local", "local", [0, 1, 2, 3], 2) == [[0, 2], [1, 3]]


def test_gpu_slots_must_be_at_least_one():
    from autonmi.population import PopulationConfig

    with pytest.raises(ValueError, match="gpu_slots"):
        PopulationConfig(gpus=[0], gpu_slots=0)


def test_an_executor_whose_simulations_lose_the_gpus_says_so(tmp_path, caplog):
    """An application's own process pool: its simulations are made to see no GPU, and the population
    warns, since they may have used the job's GPUs before (`gpus` runs them on GPUs)."""
    from recovery_toy import Toy

    with caplog.at_level(logging.WARNING, logger="autonmi.population"):
        _population(tmp_path, Toy(2), workers=1, executor=f"{__name__}:plain_spawn_pool")
    assert any("see no GPU" in r.getMessage() for r in caplog.records), caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="autonmi.population"):
        _population(tmp_path / "own", Toy(2), workers=1, executor="autonmi.pools:spawn_pool")
    assert not any("see no GPU" in r.getMessage() for r in caplog.records), caplog.text


def test_a_population_with_gpus_and_an_executor_is_refused(tmp_path):
    from recovery_toy import Toy

    with pytest.raises(ValueError, match="give no executor"):
        _population(tmp_path, Toy(1), gpus=[0], executor="autonmi.pools:spawn_pool")


# --- under Dragon, by hand ----------------------------------------------------------------------------


def _under_dragon(tmp_path, mode: str, *args: str) -> dict:
    """`dragon_recovery.py` under `dragon -s`; its report. `dragon` can exit 0 when its head process
    failed, so the report decides."""
    out = tmp_path / "report.json"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")])}
    subprocess.run(
        [sys.executable, "-m", "dragon", "-s", str(HERE / "dragon_recovery.py"), mode, str(out), *args],
        env=env,
        timeout=600,
        check=False,
    )
    assert out.exists(), "the Dragon run wrote no report"
    report = json.loads(out.read_text())
    assert "error" not in report, report["error"]
    return report


dragon = pytest.mark.skipif(
    not os.environ.get("AUTONMI_DRAGON_TEST"),
    reason="needs Dragon on a node: set AUTONMI_DRAGON_TEST=1 (outside `dragon`: the test starts its own runtime)",
)


@pytest.mark.dragon
@dragon
def test_under_dragon_a_dead_worker_fails_only_its_task(tmp_path):
    """RHAPSODY's native backend fails the dead worker's task only, and replaces the worker."""
    from recovery_toy import total

    from autonmi.pools import lost

    report = _under_dragon(tmp_path, "death")  # with retries=0
    rows = {r["agent_id"]: r for r in report["rows"]}
    assert rows["a2"]["status"] == "failed" and lost(rows["a2"]["error"]), rows["a2"]
    for i in (0, 1, 3, 4, 5):
        assert rows[f"a{i}"]["status"] == "done" and rows[f"a{i}"]["result"]["total"] == total(i), rows[f"a{i}"]
    assert report["stats"]["lost_tasks"] == 1 and list(report["stats"]["lost_tasks_by_agent"]) == ["a2"]
    sims = [s for r in report["rows"] if r["result"] for s in r["result"]["sims"]]
    assert {s["gpu"] for s in sims} == {""}  # Dragon's CPU workers see the job's GPUs; the task hides them


@pytest.mark.dragon
@dragon
def test_under_dragon_a_population_without_rhapsody_telemetry(tmp_path):
    """`rhapsody_telemetry=False` on the native backend: the agents run, and no checkpoint is written."""
    from recovery_toy import total

    report = _under_dragon(tmp_path, "quiet")
    for r in report["rows"]:
        assert r["status"] == "done" and r["result"]["total"] == total(int(r["agent_id"][1:])), r
    assert report["stats"]["telemetry"] == {"checked": False, "rhapsody_telemetry": False}
    assert not list(tmp_path.glob("run-quiet/populations/p*/rhapsody"))


@pytest.mark.dragon
@dragon
def test_under_dragon_a_lost_simulation_runs_again(tmp_path):
    """Its first run kills its worker; RHAPSODY replaces the worker, and the population runs it again."""
    from recovery_toy import total

    report = _under_dragon(tmp_path, "retry")
    for r in report["rows"]:
        assert r["status"] == "done" and r["result"]["total"] == total(int(r["agent_id"][1:])), r
    assert report["stats"]["lost_tasks"] == 1 and report["stats"]["runner"]["rerun"] == 1


@pytest.mark.dragon
@dragon
@pytest.mark.skipif(
    not os.environ.get("AUTONMI_DRAGON_GPU"),
    reason="needs a GPU Dragon lists: set AUTONMI_DRAGON_GPU to its id (and AUTONMI_DRAGON_TEST=1)",
)
def test_under_dragon_simulations_run_on_the_population_gpu(tmp_path):
    """Pool workers that Dragon starts for the population's GPU, seeing only it, and no CPU workers."""
    from recovery_toy import total

    gpu = os.environ["AUTONMI_DRAGON_GPU"]
    report = _under_dragon(tmp_path, "gpu", gpu)
    sims = []
    for r in report["rows"]:
        assert r["status"] == "done" and r["result"]["total"] == total(int(r["agent_id"][1:])), r
        sims += r["result"]["sims"]
    assert {s["gpu"] for s in sims} == {gpu}, sims
    if report["cuda"]:
        assert all(s["devices"] == 1 for s in sims) and len({s["uuid"] for s in sims}) == 1


@pytest.mark.dragon
@dragon
@pytest.mark.skipif(
    not os.environ.get("AUTONMI_DRAGON_GPUS"),
    reason="needs two GPUs Dragon lists: set AUTONMI_DRAGON_GPUS to their ids, as '0,1' (and AUTONMI_DRAGON_TEST=1)",
)
def test_under_dragon_a_scripted_population_spreads_its_simulations_over_its_gpus(tmp_path):
    from recovery_toy import total

    gpus = os.environ["AUTONMI_DRAGON_GPUS"]
    report = _under_dragon(tmp_path, "gpu", gpus)
    sims = []
    for r in report["rows"]:
        assert r["status"] == "done" and r["result"]["total"] == total(int(r["agent_id"][1:])), r
        sims += r["result"]["sims"]
    assert {s["gpu"] for s in sims} == set(gpus.split(",")), sims
    if report["cuda"]:
        assert all(s["devices"] == 1 for s in sims) and len({s["uuid"] for s in sims}) == len(gpus.split(","))

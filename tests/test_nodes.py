"""A campaign across the nodes of one Dragon runtime: where populations, services, queues, workers
and GPUs go. On a fake Dragon, so that it runs in CI; the real runs are by hand, on a cluster.
"""

from __future__ import annotations

import asyncio
import os
import queue
import shlex
import socket
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest

# --- a fake Dragon: nodes, policies, queues and processes -------------------------------------------


@dataclass
class FakePolicy:
    class Placement:
        HOST_NAME = "host_name"

    placement: str | None = None
    host_name: str | None = None
    gpu_affinity: list = field(default_factory=list)


class FakeDragon:
    """Three nodes; this process runs on `here`. Records the queues and processes it makes."""

    def __init__(self, nodes=("n0", "n1", "n2"), here="n1", gpus=None) -> None:
        self.names = list(nodes)
        self.here = here
        self.gpus = gpus or {}
        self.queues: list = []
        self.procs: list = []
        dragon = self

        class Node:
            def __init__(self, ident) -> None:
                self.hostname = dragon.names[ident] if isinstance(ident, int) else ident
                self.gpus = dragon.gpus.get(self.hostname)

        class System:
            def __init__(self) -> None:
                self.nodes = list(range(len(dragon.names)))

        class Queue(queue.Queue):
            def __init__(self, maxsize=0, block_size=None, policy=None) -> None:
                super().__init__(maxsize)
                self.policy = policy
                dragon.queues.append(self)

        class Process:
            def __init__(self, target, args=(), policy=None) -> None:
                self.target, self.args, self.policy = target, args, policy

            def start(self) -> None:
                dragon.procs.append(self)

            def join(self, timeout=None) -> None:
                pass

        self.modules = {
            "dragon": types.ModuleType("dragon"),
            "dragon.native": types.ModuleType("dragon.native"),
            "dragon.native.machine": types.SimpleNamespace(Node=Node, System=System, current=lambda: Node(dragon.here)),
            "dragon.infrastructure": types.ModuleType("dragon.infrastructure"),
            "dragon.infrastructure.policy": types.SimpleNamespace(Policy=FakePolicy),
            "dragon.native.queue": types.SimpleNamespace(Queue=Queue),
            "dragon.native.process": types.SimpleNamespace(Process=Process),
        }


@pytest.fixture
def dragon(monkeypatch):
    fake = FakeDragon()
    for name, module in fake.modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return fake


def _host(policy) -> str | None:
    return None if policy is None else policy.host_name


# --- the runtimes -----------------------------------------------------------------------------------


def test_assign_hosts_places_components_in_contiguous_blocks():
    from autonmi._placement import assign_hosts

    assert assign_hosts(4, ["a", "b"]) == ["a", "a", "b", "b"]
    assert assign_hosts(5, ["a", "b"]) == ["a", "a", "a", "b", "b"]
    assert assign_hosts(6, ["a", "b", "c"]) == ["a", "a", "b", "b", "c", "c"]
    assert assign_hosts(2, ["a", "b", "c"]) == ["a", "b"]  # fewer components than nodes
    assert assign_hosts(0, ["a"]) == []
    with pytest.raises(ValueError, match="no nodes"):
        assign_hosts(2, [])
    with pytest.raises(ValueError, match="cannot place -1"):
        assign_hosts(-1, ["a"])


def test_the_local_runtime_has_one_node_and_ignores_placements():
    from autonmi._runtime import LocalRuntime

    rt = LocalRuntime()
    assert rt.nodes == [rt.head] == [socket.gethostname()]
    q = rt.queue(4, host="elsewhere")
    q.put(1)
    assert q.get() == 1
    rt.start(lambda: None, (), "noop", host="elsewhere").join()


def test_a_dragon_runtime_names_its_nodes_this_one_first_and_places_by_host(dragon, monkeypatch):
    import rhapsody.backends.data.dragon as data

    from autonmi._runtime import STORE_TIMEOUT_S, DragonRuntime, GiB

    made = {}

    class FakeData:
        def __init__(self, **kwargs) -> None:
            made.update(kwargs)

    monkeypatch.setattr(data, "DragonDataBackend", FakeData)
    rt = DragonRuntime(managers=2, manager_gib=1.5)  # outside Dragon: nothing asked yet
    assert rt.nodes == ["n1", "n0", "n2"] and rt.head == "n1"
    with pytest.raises(AttributeError):  # the fake has no start(): the store's sizes are what is checked
        asyncio.run(rt.start_store())
    assert made["n_nodes"] == 3 and made["managers_per_node"] == 2
    assert made["total_mem"] == int(3 * 2 * 1.5 * GiB)  # managers on every node
    assert made["timeout"] == STORE_TIMEOUT_S  # a manager stops waiting on a stuck client
    made.clear()
    with pytest.raises(AttributeError):
        asyncio.run(DragonRuntime(timeout_s=None).start_store())
    assert made["timeout"] is None  # Dragon's own: forever
    assert _host(rt.queue(8, host="n2").policy) == "n2" and rt.queue(8).policy is None
    rt.start(print, (), "p", host="n0")
    rt.start(print, (), "q")
    assert [_host(p.policy) for p in dragon.procs] == ["n0", None]
    with pytest.raises(ValueError, match="not a node of this runtime"):  # before Dragon sees it
        rt.queue(8, host="nowhere")
    with pytest.raises(ValueError, match="not a node of this runtime"):
        rt.start(print, (), "r", host="nowhere")
    assert len(dragon.procs) == 2
    with pytest.raises(ValueError, match="2 GiB or less"):
        DragonRuntime(manager_gib=2.5)


# --- the campaign's placement -------------------------------------------------------------------------


class _Runtime:
    """A Dragon runtime's stand-in for the campaign: nodes, placed queues and processes; a tool
    service it starts reports ready at once, and done when its request queue gets the end."""

    kind = "dragon"

    def __init__(self, nodes) -> None:
        self.nodes, self.head = list(nodes), nodes[0]
        self.queues: list = []
        self.started: list = []

    async def start_store(self) -> str:
        return "memory:placed"

    def queue(self, maxsize=0, host=None):
        q = queue.Queue(maxsize)
        q.host = host
        self.queues.append(q)
        return q

    def start(self, target, args, name, host=None):
        import threading

        self.started.append((name, host))
        cfg, requests, _, control = args
        control.put(("service-ready", {"index": cfg["index"]}))

        def serve() -> None:
            requests.get()  # the end
            control.put(("service-done", {"index": cfg["index"]}))

        threading.Thread(target=serve, daemon=True).start()

    async def stop(self) -> None:
        pass


class _Services:
    """A definition whose application starts one MCP server (none really: the URL is not used)."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def services(self, run_dir, servers=1):
        run_dir.mkdir(parents=True, exist_ok=True)
        return [], ["http://127.0.0.1:9"]


def _campaign(tmp_path, nodes, populations=4, workers=2, gpus=None, **config):
    from recovery_toy import Toy

    from autonmi import Campaign, CampaignConfig
    from autonmi.population import PopulationConfig

    cfg = CampaignConfig(
        run_dir=str(tmp_path / "run"),
        runtime="dragon",
        populations=populations,
        toolservices=2,
        telemetry=None,
        population=PopulationConfig(workers=workers, gpus=gpus),
        **config,
    )
    campaign = Campaign(None, _Services(Toy(8)), cfg)
    campaign.runtime = _Runtime(nodes)
    return campaign


def test_populations_go_to_the_nodes_in_blocks_and_the_services_and_queues_to_the_mini_apps(tmp_path, monkeypatch):
    from autonmi import _placement

    monkeypatch.setattr(_placement, "native_backend_takes_hosts", lambda: True)
    campaign = _campaign(tmp_path, ["a", "b"])
    asyncio.run(campaign.start_services())
    rt = campaign.runtime
    assert campaign._population_hosts() == ["a", "a", "b", "b"]
    assert rt.started == [("toolservice-0", "a"), ("toolservice-1", "a")]  # beside the MCP servers
    req, reply, control, _ = campaign._services
    assert [q.host for q in req] == ["a", "a"] and control.q.host == "a"
    assert [q.host for q in reply] == ["a"] * 4  # beside the services that write them (see campaign.py)
    asyncio.run(campaign.stop_services())


def test_on_one_node_nothing_is_placed(tmp_path):
    campaign = _campaign(tmp_path, ["a"])
    asyncio.run(campaign.start_services())
    assert campaign._population_hosts() == [None] * 4
    assert campaign.runtime.started == [("toolservice-0", None), ("toolservice-1", None)]
    assert {q.host for q in campaign.runtime.queues} == {None}
    asyncio.run(campaign.stop_services())


def test_several_nodes_without_rhapsody_s_hosts_take_only_gpu_only_populations(tmp_path, monkeypatch):
    from autonmi import _placement

    monkeypatch.setattr(_placement, "native_backend_takes_hosts", lambda: False)
    with pytest.raises(RuntimeError, match="hosts="):
        asyncio.run(_campaign(tmp_path / "cpu", ["a", "b"]).start_services())
    campaign = _campaign(tmp_path / "gpu", ["a", "b"], workers=0)  # no CPU workers to start anywhere
    asyncio.run(campaign.start_services())
    asyncio.run(campaign.stop_services())
    asyncio.run(_campaign(tmp_path / "one", ["a"]).start_services())  # one node: nothing to keep apart


def test_simulation_gpus_are_each_node_s_shared_by_its_populations(tmp_path, monkeypatch):
    from autonmi import _placement

    hosts = ["a", "a", "b", "c"]
    found = {"a": [0, 1], "b": [0, 1, 2, 3], "c": [0]}
    monkeypatch.setattr(_placement, "dragon_gpus", lambda host: found[host])
    # a list: the same GPU ids on every node, in each node's own numbering
    campaign = _campaign(tmp_path / "list", ["a", "b", "c"], simulation_gpus=[0, 1])
    assert campaign._population_gpus(hosts) == [[0], [1], [0, 1], [0, 1]]
    # "all": every GPU the job has on each node
    campaign = _campaign(tmp_path / "all", ["a", "b", "c"], simulation_gpus="all")
    assert campaign._population_gpus(hosts) == [[0], [1], [0, 1, 2, 3], [0]]
    # per node
    per_node = {"a": [1], "b": "all", "c": [0]}
    campaign = _campaign(tmp_path / "dict", ["a", "b", "c"], simulation_gpus=per_node)
    assert campaign._population_gpus(hosts) == [[1], [1], [0, 1, 2, 3], [0]]
    campaign = _campaign(tmp_path / "missing", ["a", "b", "c"], simulation_gpus={"a": [0]})
    with pytest.raises(ValueError, match="no GPUs for node 'b'"):
        campaign._population_gpus(hosts)
    found["c"] = []
    campaign = _campaign(tmp_path / "none", ["a", "b", "c"], simulation_gpus="all")
    with pytest.raises(ValueError, match="no GPU that can be found on node 'c'"):
        campaign._population_gpus(hosts)
    campaign = _campaign(tmp_path / "cpu", ["a", "b", "c"])
    assert campaign._population_gpus(hosts) is None


def test_gpu_settings_that_do_not_hold_are_refused_before_anything_starts(tmp_path, monkeypatch):
    """A node that `simulation_gpus` does not name, a GPU that a node lacks, or both GPU settings:
    `start_services` refuses them before the store, the MCP servers and the tool services start, not
    once every population has started."""
    from autonmi import _placement

    monkeypatch.setattr(_placement, "native_backend_takes_hosts", lambda: True)
    found = {"a": [0, 1], "b": [0]}
    monkeypatch.setattr(_placement, "dragon_gpus", lambda host: found[host])
    monkeypatch.setattr(_placement, "dragon_host", lambda: "a")

    def refused(name: str, nodes: list[str], match: str, **config) -> None:
        campaign = _campaign(tmp_path / name, nodes, **config)
        with pytest.raises(ValueError, match=match):
            asyncio.run(campaign.start_services())
        assert campaign.runtime.started == [] and campaign.runtime.queues == []
        assert campaign._store_spec != "memory:placed" and not (tmp_path / name / "run" / "services").exists()

    refused("unnamed", ["a", "b"], "no GPUs for node 'b'", simulation_gpus={"a": [0]})
    refused("lacking", ["a", "b"], r"node 'b' has no GPU \[1\]", simulation_gpus=[0, 1])
    refused("one-node", ["a"], r"node 'a' has no GPU \[2\]", simulation_gpus=[2])
    refused("pinned", ["a", "b"], r"node 'b' has no GPU \[1\]", gpus=[1])
    refused("both", ["a", "b"], "not both", simulation_gpus=[0], gpus=[0])
    campaign = _campaign(tmp_path / "fits", ["a", "b"], simulation_gpus=[0])
    asyncio.run(campaign.start_services())
    assert [name for name, _ in campaign.runtime.started] == ["toolservice-0", "toolservice-1"]
    asyncio.run(campaign.stop_services())


def test_each_population_task_names_its_node_and_carries_its_gpus(tmp_path, monkeypatch, dragon):
    """`run()` under Dragon: each population's task description places its process on its node,
    and its settings carry the node and that node's GPUs."""
    import autonmi.campaign as campaign_module
    from autonmi import _placement
    from autonmi.population import PopulationResult

    monkeypatch.setattr(_placement, "native_backend_takes_hosts", lambda: True)
    monkeypatch.setattr(_placement, "dragon_gpus", lambda host: [0, 1])
    ran: dict = {}

    async def run_population(definition, index, specs, run_dir, cfg, *args, **kwargs):
        ran[index] = cfg
        return PopulationResult(index, len(specs), [])

    monkeypatch.setattr(campaign_module, "run_population", run_population)
    described: dict = {}

    class Flow:
        def function_task(self, fn):
            async def task(index, *args, task_description=None):
                described[index] = task_description
                return await fn(index, *args)

            return task

    campaign = _campaign(tmp_path, ["a", "b"], simulation_gpus="all")
    campaign.flow = Flow()
    asyncio.run(campaign.run())
    assert [ran[i].host for i in range(4)] == ["a", "a", "b", "b"]
    assert [ran[i].gpus for i in range(4)] == [[0], [1], [0], [1]]
    assert {ran[i].backend for i in range(4)} == {"dragon"}
    for i, host in enumerate(["a", "a", "b", "b"]):
        template = described[i]["process_template"]
        assert template["policy"].host_name == host and template["cwd"] == os.getcwd()


def test_a_population_s_template_is_a_process_of_its_own_not_the_pool(dragon):
    """A template holding only a policy sends a function task to RHAPSODY's pool; the population's
    holds `cwd` too, so it gets a process of its own, on its node."""
    from rhapsody.backends import DragonNativeExecutionBackend

    from autonmi._placement import on_node

    assert on_node(None) == {"process_template": {}}
    template = on_node("n2")["process_template"]
    assert set(template) == {"policy", "cwd"} and template["policy"].host_name == "n2"
    assert DragonNativeExecutionBackend._pool_key(None, template, None, "t") is None
    assert DragonNativeExecutionBackend._pool_key(None, {}, None, "t") is None


# --- a population on its node -------------------------------------------------------------------------


def test_a_placed_population_keeps_its_backend_on_its_node(dragon, monkeypatch):
    from autonmi import _placement
    from autonmi._placement import native_backend_kwargs
    from autonmi.population import PopulationConfig

    monkeypatch.setattr(_placement, "native_backend_takes_hosts", lambda: True)
    assert native_backend_kwargs(PopulationConfig(workers=4, gpu_slots=2)) == {
        "workers_per_node": 4,
        "gpu_workers_per_set": 2,
    }
    placed = native_backend_kwargs(PopulationConfig(workers=4, host="n1"))  # this process is on n1
    assert placed["hosts"] == ["n1"] and placed["workers_per_node"] == 4
    with pytest.raises(RuntimeError, match="placed on 'n2' runs on 'n1'"):
        native_backend_kwargs(PopulationConfig(host="n2"))
    monkeypatch.setattr(_placement, "native_backend_takes_hosts", lambda: False)
    with pytest.raises(RuntimeError, match="hosts="):
        native_backend_kwargs(PopulationConfig(workers=4, host="n1"))
    assert "hosts" not in native_backend_kwargs(PopulationConfig(workers=0, host="n1"))


def test_a_gpu_pin_names_the_population_s_node_and_its_gpu(dragon):
    """GPU ids are each node's own numbering: the pin names the node as well as the GPU, and the id
    is checked against what Dragon lists on that node."""
    from recovery_toy import Toy

    from autonmi._placement import on_dragon_gpu
    from autonmi.agent import PopulationContext

    dragon.gpus = {"n1": [0, 1], "n2": [0]}
    agent = Toy(1).build(PopulationContext(index=0, agent_ids=["a0"], store=None, store_spec="", run_dir=".", knobs={}))
    pinned = on_dragon_gpu(agent, [1], "n1").simulate
    policy = pinned.task["task_backend_specific_kwargs"]["process_template"]["policy"]
    assert (policy.host_name, policy.gpu_affinity) == ("n1", [1])
    pinned = on_dragon_gpu(agent, [0], "n2").simulate  # another node than this process's
    policy = pinned.task["task_backend_specific_kwargs"]["process_template"]["policy"]
    assert (policy.host_name, policy.gpu_affinity) == ("n2", [0])
    with pytest.raises(ValueError, match="GPU 1 is not on Dragon node 'n2'"):
        on_dragon_gpu(agent, [1], "n2")
    with pytest.raises(ValueError, match="one GPU for now"):
        on_dragon_gpu(agent, [0, 1], "n1")


def test_a_task_tool_with_its_own_process_template_is_not_pinned(dragon):
    import dataclasses

    from recovery_toy import Toy

    from autonmi._placement import pinned
    from autonmi.agent import PopulationContext

    agent = Toy(1).build(PopulationContext(index=0, agent_ids=["a0"], store=None, store_spec="", run_dir=".", knobs={}))
    tool = agent.simulate
    task = {**tool.task, "task_backend_specific_kwargs": {"process_template": {}}}
    with pytest.raises(ValueError, match="cannot be pinned to a GPU"):
        pinned(dataclasses.replace(tool, task=task), "n1", 0)


# --- under Dragon, by hand ------------------------------------------------------------------------------

# several nodes: AUTONMI_DRAGON_LAUNCH="-w slurm -t tcp --network-prefix RE", in a job of several nodes
DRAGON_LAUNCH = os.environ.get("AUTONMI_DRAGON_LAUNCH", "-s")


def _nodes_run(dragon_report, mode: str, *args: str) -> dict:
    """`dragon_nodes.py`'s report, run from this directory, which every node of the job sees."""
    launch = shlex.split(DRAGON_LAUNCH)
    return dragon_report("dragon_nodes.py", mode, *args, launch=launch, cwd=Path(__file__).parent, timeout_s=1200)


def _short(host: str | None) -> str | None:
    return None if host is None else host.split(".")[0]


@pytest.mark.dragon
def test_under_dragon_each_population_s_simulations_run_on_its_node(dragon_report):
    from recovery_toy import total

    populations = int(os.environ.get("AUTONMI_DRAGON_POPULATIONS", "4"))
    report = _nodes_run(dragon_report, "cpu", str(populations))
    nodes = report["nodes"]
    assert report["ok"], report["checks"]
    pops = report["populations"]
    assert len(pops) == populations
    if len(nodes) > 1:
        from autonmi._placement import assign_hosts

        assert [p["host"] for p in sorted(pops, key=lambda p: p["index"])] == assign_hosts(populations, nodes)
        for p in pops:  # every simulation on its population's node, none seeing a GPU
            assert {_short(s["host"]) for s in p["sims"]} == {_short(p["host"])}, p
    for p in pops:
        assert {s["gpu"] for s in p["sims"]} <= {""}
        assert all(t == total(int(a[1:])) for a, t in p["totals"].items())


@pytest.mark.dragon
@pytest.mark.gpu
@pytest.mark.skipif(
    not os.environ.get("AUTONMI_DRAGON_NODE_GPUS"), reason="set AUTONMI_DRAGON_NODE_GPUS=1 on GPU nodes"
)
def test_under_dragon_each_population_s_simulations_run_on_its_node_s_gpu(dragon_report):
    from recovery_toy import total

    populations = int(os.environ.get("AUTONMI_DRAGON_POPULATIONS", "2"))
    report = _nodes_run(dragon_report, "gpu", str(populations))
    assert report["ok"], report["checks"]
    for p in report["populations"]:
        sims = p["sims"]
        if p["host"] is not None:
            assert {_short(s["host"]) for s in sims} == {_short(p["host"])}, p
        assert {s["gpu"] for s in sims} <= {str(g) for g in p["gpus"]} and None not in {s["gpu"] for s in sims}
        if sims and sims[0].get("devices") is not None:  # through PyTorch: one device each
            assert {s["devices"] for s in sims} == {1}
        assert all(t == total(int(a[1:])) for a, t in p["totals"].items())


def test_placed_populations_start_no_node_samplers_unless_asked(monkeypatch):
    """Across nodes (a population with a host) RHAPSODY's Dragon resource adapter is left out of the
    population's telemetry by default; on one node it stays, and either can be asked for. Left out,
    the adapter starts nothing."""
    from rhapsody.telemetry.adapters.dragon import DragonTelemetryAdapter

    from autonmi._placement import node_samplers, without_node_samplers
    from autonmi.population import PopulationConfig

    assert node_samplers(PopulationConfig(backend="dragon"))
    assert not node_samplers(PopulationConfig(backend="dragon", host="n1"))
    assert node_samplers(PopulationConfig(backend="dragon", host="n1", node_samplers=True))
    assert not node_samplers(PopulationConfig(backend="dragon", node_samplers=False))
    monkeypatch.setattr(DragonTelemetryAdapter, "start", DragonTelemetryAdapter.start)  # restored after
    without_node_samplers()
    adapter = DragonTelemetryAdapter(session_id="s", backend_name="b")
    adapter.start()
    assert adapter._thread is None and not adapter._running
    adapter.stop()


def test_the_example_s_kill_grace_and_node_samplers_reach_rhapsody_and_the_populations(monkeypatch):
    """The example's `--kill-grace` goes to the mini-app's native backend under Dragon (none
    given: RHAPSODY's default), and `--node-samplers` to the populations' `node_samplers`."""
    import importlib.util

    from rhapsody import backends

    path = Path(__file__).resolve().parents[1] / "examples" / "miniapp.py"
    spec = importlib.util.spec_from_file_location("miniapp", path)
    miniapp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(miniapp)
    made: list = []

    class Native:
        def __init__(self, **kwargs) -> None:
            made.append(kwargs)

        def __await__(self):
            if False:
                yield
            return self

    monkeypatch.setattr(backends, "DragonNativeExecutionBackend", Native)
    asyncio.run(miniapp.make_backend(miniapp.parse(["--runtime", "dragon", "--kill-grace", "7.5"])))
    asyncio.run(miniapp.make_backend(miniapp.parse(["--runtime", "dragon"])))
    assert made == [{"workers_per_node": 2, "kill_grace": 7.5}, {"workers_per_node": 2}]
    chosen = {
        flag: miniapp.NODE_SAMPLERS[miniapp.parse(["--node-samplers", flag]).node_samplers] for flag in ("on", "off")
    }
    assert chosen == {"on": True, "off": False}
    assert miniapp.NODE_SAMPLERS[miniapp.parse([]).node_samplers] is None  # auto: the population decides
    with pytest.raises(SystemExit):
        miniapp.parse(["--node-samplers", "never"])

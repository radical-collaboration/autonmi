"""The fleet waits out a model server that went away: restarted in place, or its job requeued."""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import pytest
from flowgentic import _agents
from flowgentic.fleet import AgentAffinity, ReplicaLoad
from flowgentic.fleet import Fleet as FlowgenticFleet
from flowgentic.fleet import Recovery as FlowgenticRecovery
from langchain_core.messages import AIMessage, HumanMessage

from autonmi.demo.config import ModelConfig
from autonmi.demo.fleet import Fleet, Recovery, make_fleet
from autonmi.demo.telemetry import HOST, AgentStates


class APIConnectionError(Exception):
    """Named as the OpenAI client's: `transient` goes by the class names."""


class Down:
    """A chat model whose server is down while `server["up"]` is False."""

    def __init__(self, server: dict, url: str = "http://a:1", key: str = "k1"):
        self.server, self.url, self.key, self.calls = server, url, key, 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        await asyncio.sleep(0.001)
        if not self.server["up"] or (self.url, self.key) != self.server.get("at", (self.url, self.key)):
            raise APIConnectionError("Connection error.")
        return AIMessage("DONE")


def cfg_for(tmp_path=None, outage_s=5.0, url="http://a:1", key="k1") -> ModelConfig:
    cfg = ModelConfig(kind="openai", endpoints=[url], api_key=key, outage_s=outage_s)
    if tmp_path is not None:
        cfg.endpoints_file, cfg.api_key_file = str(tmp_path / "endpoints"), str(tmp_path / "api-key")
        (tmp_path / "endpoints").write_text(url + "\n")
        (tmp_path / "api-key").write_text(key + "\n")
    return cfg


def waited_out(exc_cls: type) -> bool:
    """Whether Flowgentic's fleet waits out a call that failed once with `exc_cls`."""
    exc = exc_cls.__new__(exc_cls)  # the class's own __init__ wants a request or a response
    exc.args = ("failed",)

    class FailsOnce:
        calls = 0

        async def ainvoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise exc
            return AIMessage("DONE")

    model = FailsOnce()

    async def back(i):
        return model

    fleet = FlowgenticFleet([model], recovery=FlowgenticRecovery(back, outage_s=5, poll_s=0.01))
    try:
        asyncio.run(fleet.ainvoke("mat-000001", [HumanMessage("hi")]))
    except exc_cls:
        return False
    return True


def test_the_openai_clients_server_errors_are_waited_out():
    for name in ("APIConnectionError", "APITimeoutError", "InternalServerError", "AuthenticationError"):
        assert waited_out(getattr(openai, name)), name
    for name in ("BadRequestError", "NotFoundError"):
        assert not waited_out(getattr(openai, name)), name


def test_which_errors_of_langchain_openai_are_waited_out():
    from langchain_openai.chat_models import base

    for name in ("OpenAIConnectionError", "OpenAITimeoutError", "OpenAIAPIError", "OpenAIAuthenticationError"):
        assert waited_out(getattr(base, name)), name
    for name in ("OpenAIInvalidRequestError", "OpenAIContextOverflowError", "OpenAIModelNotFoundError"):
        assert not waited_out(getattr(base, name)), name


def test_calls_wait_for_a_server_restarted_in_place():
    server = {"up": True}
    model = Down(server)
    recovery = Recovery(cfg_for(), build=lambda u, k: Down(server, u, k), health=lambda url: server["up"], poll_s=0.02)
    agents = [f"mat-{i:06d}" for i in range(20)]
    states = AgentStates(agents)
    fleet = Fleet([model], cap=4, states=states, recovery=recovery)

    async def one(agent):
        _agents.set_current_agent(agent, states)  # as Flowgentic's agent host does
        states.enter(agent, HOST)
        return await fleet.ainvoke(agent, [HumanMessage("hi")])

    async def go():
        server["up"] = False
        calls = asyncio.gather(*(asyncio.create_task(one(a)) for a in agents))
        await asyncio.sleep(0.3)
        server["up"] = True
        return await calls

    replies = asyncio.run(go())
    assert len(replies) == 20
    m = fleet.metrics()
    assert m["retried_calls"] >= 4 and m["errors"] == {"APIConnectionError": m["retried_calls"]}
    rec = m["recovery"]
    assert rec["outages"][0] >= 1 and rec["down_s"][0] >= 0.2 and rec["gave_up"] == [0]
    assert rec["endpoint_changes"] == [0] and fleet.models[0] is model  # same URL and key: same model
    assert m["recovery_s"]["max"] >= 0.2  # the outage counts as recovery, not admission
    assert m["admission_wait_s"]["max"] < 0.1  # admission took none of the outage
    assert max(v[1] for v in fleet.per_agent.values()) >= 0.2  # and as the agent's wait for the model
    raw = fleet.raw()  # what the host writes, and the summary reads
    assert len(raw["recovery"]) == len(raw["wait"]) == 20
    assert raw["recovery"] == list(fleet.recoveries) and max(raw["recovery"]) >= 0.2
    assert m["recovery_s"]["count"] == sum(1 for x in raw["recovery"] if x > 0)  # only calls that met it
    assert states.counts()[HOST] == 20  # all back in the host


def test_the_summary_reads_each_calls_recovery_from_the_hosts_records(tmp_path):
    """`results.model_recovery_s` is over the raw `recovery` column of every agent process, and only
    over the calls that met an outage; the summary also says which Flowgentic counted the waits."""
    from importlib import metadata

    from autonmi.demo.fleet import CALL_FIELDS, outage_percentiles
    from autonmi.demo.launch.campaign import load_calls, versions

    n = 6
    rec = {f: [0.0] * n for f in CALL_FIELDS}
    rec["wait"] = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    rec["recovery"] = [0.0, 0.0, 0.5, 0.0, 1.5, 0.0]
    (tmp_path / "fleet-0.json").write_text(json.dumps(rec))
    (tmp_path / "fleet-1.json").write_text(json.dumps({**rec, "recovery": [0.0] * n}))
    calls = load_calls(tmp_path, 2)
    assert calls["recovery"] == rec["recovery"] + [0.0] * n and calls["wait"] == rec["wait"] * 2
    p = outage_percentiles(calls["recovery"])
    assert p["count"] == 2 and p["mean"] == 1.0 and p["max"] == 1.5
    assert outage_percentiles([0.0, 0.0]) is None  # a campaign without outages
    assert versions()["flowgentic"] == metadata.version("flowgentic")


def test_a_call_fails_once_the_outage_lasts_too_long():
    server = {"up": False}
    recovery = Recovery(
        cfg_for(outage_s=0.2), build=lambda u, k: Down(server, u, k), health=lambda url: False, poll_s=0.02
    )
    fleet = Fleet([Down(server)], cap=2, recovery=recovery)

    async def go() -> float:
        t0 = time.monotonic()
        with pytest.raises(APIConnectionError):
            await fleet.ainvoke("mat-000001", [HumanMessage("hi")])
        failed_after = time.monotonic() - t0
        # The call stops waiting `outage_s` after its first failure; the replica's watch, which
        # other calls may share, gives up at its own next poll.
        await asyncio.sleep(0.1)
        return failed_after

    assert 0.2 <= asyncio.run(go()) < 2
    assert recovery.gave_up == [1]


def test_without_recovery_or_for_a_bad_request_a_call_fails_at_once():
    class BadRequestError(Exception):
        pass

    class Bad(Down):
        async def ainvoke(self, messages):
            raise BadRequestError("no")

    server = {"up": False}
    with pytest.raises(APIConnectionError):
        asyncio.run(Fleet([Down(server)], cap=1).ainvoke("mat-000001", [HumanMessage("hi")]))
    recovery = Recovery(cfg_for(), build=lambda u, k: Down(server, u, k), health=lambda url: True, poll_s=0.02)
    with pytest.raises(BadRequestError):
        asyncio.run(Fleet([Bad(server)], cap=1, recovery=recovery).ainvoke("mat-000001", [HumanMessage("hi")]))
    assert recovery.outages == [0]


def test_a_requeued_model_job_comes_back_on_a_new_port_with_a_new_key(tmp_path):
    server = {"up": True, "at": ("http://a:1", "k1")}
    built = []

    def build(url, key):
        built.append((url, key))
        return Down(server, url, key)

    cfg = cfg_for(tmp_path)
    recovery = Recovery(cfg, build=build, health=lambda url: url == server["at"][0] and server["up"], poll_s=0.02)
    fleet = Fleet([Down(server)], cap=4, recovery=recovery)
    fleet.bind_tools([])

    async def go():
        server["up"] = False
        (tmp_path / "endpoints").unlink()  # the requeued job removes it while its servers start
        calls = asyncio.gather(*(fleet.ainvoke(f"mat-{i:06d}", [HumanMessage("hi")]) for i in range(10)))
        await asyncio.sleep(0.2)
        server.update(up=True, at=("http://a:2", "k2"))
        (tmp_path / "api-key").write_text("k2\n")
        (tmp_path / "endpoints").write_text("http://a:2\n")
        return await calls

    assert len(asyncio.run(go())) == 10
    assert built == [("http://a:2", "k2")]  # one new model, however many calls waited
    assert recovery.metrics()["endpoint_changes"] == [1]
    assert fleet.models[0].url == "http://a:2" and fleet.metrics()["retried_calls"] >= 1


def test_a_requeue_that_moves_every_server_rebuilds_each_replica(tmp_path):
    """One model job serves two replicas; requeued, both come back on new ports with a new key.
    Each replica's watch must get a model on its own new URL, not only the first replica's."""
    old = ["http://a:1", "http://b:1"]
    new = ["http://a:2", "http://b:2"]
    servers = [{"up": True, "at": (old[0], "k1")}, {"up": True, "at": (old[1], "k1")}]
    built = []

    def build(url, key):
        built.append((url, key))
        return Down(servers[0 if url.startswith("http://a") else 1], url, key)

    cfg = ModelConfig(kind="openai", endpoints=list(old), api_key="k1", outage_s=5.0)
    cfg.endpoints_file, cfg.api_key_file = str(tmp_path / "endpoints"), str(tmp_path / "api-key")
    (tmp_path / "endpoints").write_text("\n".join(old) + "\n")
    (tmp_path / "api-key").write_text("k1\n")
    up = set()
    recovery = Recovery(cfg, build=build, health=lambda url: url in up, poll_s=0.02)
    fleet = Fleet([Down(servers[0], old[0]), Down(servers[1], old[1])], cap=4, recovery=recovery)
    by_replica = {0: [], 1: []}
    for i in range(20):
        a = f"mat-{i:06d}"
        by_replica[AgentAffinity().choose(a, [ReplicaLoad(0, 0, 0)] * 2)].append(a)
    first = [by_replica[0][0], by_replica[1][0]]

    async def go():
        for s in servers:
            s["up"] = False
        # replica 0's call fails first; its check finds both servers moved
        call0 = asyncio.create_task(fleet.ainvoke(first[0], [HumanMessage("hi")]))
        await asyncio.sleep(0.1)
        for s, url in zip(servers, new):
            s.update(up=True, at=(url, "k2"))
        up.update(new)
        (tmp_path / "api-key").write_text("k2\n")
        (tmp_path / "endpoints").write_text("\n".join(new) + "\n")
        await asyncio.wait_for(call0, 2)
        # replica 1's first call after the requeue fails on its old URL, then gets its new model
        t0 = time.monotonic()
        await asyncio.wait_for(fleet.ainvoke(first[1], [HumanMessage("hi")]), 2)
        return time.monotonic() - t0

    assert asyncio.run(go()) < 1  # not outage_s: replica 1 did not retry its old URL
    assert sorted(built) == [(new[0], "k2"), (new[1], "k2")]
    assert recovery.metrics()["endpoint_changes"] == [1, 1]
    assert [m.url for m in fleet.models] == new


def test_a_check_whose_build_fails_builds_again_at_the_next_check(tmp_path):
    """Building the new model can fail (a client that cannot start yet): the check raises, which
    Flowgentic counts as the replica still down, and the next check must build again, not return
    the model for the old URL."""
    calls = []

    def build(url, key):
        calls.append((url, key))
        if len(calls) == 1:
            raise RuntimeError("the client could not start")
        return Down({"up": True}, url, key)

    cfg = cfg_for(tmp_path)
    recovery = Recovery(cfg, build=build, health=lambda url: True, poll_s=0.02)
    old = Down({"up": True})
    recovery.models = [old]
    (tmp_path / "api-key").write_text("k2\n")
    (tmp_path / "endpoints").write_text("http://a:2\n")

    with pytest.raises(RuntimeError):
        asyncio.run(recovery.check(0))
    model = asyncio.run(recovery.check(0))
    assert model is not old and (model.url, model.key) == ("http://a:2", "k2")
    assert calls == [("http://a:2", "k2")] * 2
    assert recovery.metrics()["endpoint_changes"] == [1]  # one new model, not two


# --- the real client against a stand-in for vLLM's server -------------------------------------


def serve(key: str, port: int = 0) -> ThreadingHTTPServer:
    """`/health` and `/v1/chat/completions` with a bearer key, as vLLM's OpenAI server answers."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {}) if self.path == "/health" else self._send(404, {})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.headers.get("Authorization") != f"Bearer {key}":
                return self._send(401, {"error": {"message": "Unauthorized", "type": "invalid_request_error"}})
            self._send(200, {
                "id": "x", "object": "chat.completion", "created": 0, "model": "Qwen3-8B",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "DONE"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            })  # fmt: skip

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.mark.live
def test_the_launcher_waits_past_a_stale_endpoints_file(tmp_path):
    from autonmi.demo.launch.campaign import LaunchConfig, wait_models

    dead = serve("k1")
    stale = f"http://127.0.0.1:{dead.server_port}"
    dead.shutdown()
    dead.server_close()
    cfg = cfg_for(tmp_path, url=stale)
    cfg.endpoints = []
    lc = LaunchConfig(run_id="t", run_dir=str(tmp_path), model=cfg, endpoints_file=cfg.endpoints_file,
                      api_key_file=cfg.api_key_file, model_wait_s=30)  # fmt: skip
    live = serve("k1")
    try:

        async def go():
            waiting = asyncio.create_task(wait_models(lc))
            await asyncio.sleep(1.0)
            assert not waiting.done()  # the stale server does not answer
            (tmp_path / "endpoints").write_text(f"http://127.0.0.1:{live.server_port}\n")
            return await asyncio.wait_for(waiting, 20)

        info = asyncio.run(go())
        assert cfg.endpoints == [f"http://127.0.0.1:{live.server_port}"] and list(info) == cfg.endpoints
    finally:
        live.shutdown()
        live.server_close()


@pytest.mark.live
def test_the_openai_client_waits_out_a_requeued_server(tmp_path):
    a = serve("k1")
    url_a = f"http://127.0.0.1:{a.server_port}"
    cfg = cfg_for(tmp_path, outage_s=30, url=url_a, key="k1")
    cfg.timeout_s = 5
    fleet = make_fleet(cfg, None)
    fleet.recovery.poll_s = 0.1
    b = None
    try:

        async def go():
            nonlocal b
            first = await fleet.ainvoke("mat-000001", [HumanMessage("hi")])
            a.shutdown()
            a.server_close()  # the model job was preempted
            later = asyncio.create_task(fleet.ainvoke("mat-000002", [HumanMessage("hi")]))
            await asyncio.sleep(1.0)
            assert not later.done()
            b = serve("k2")  # requeued: a new port and a new key
            (tmp_path / "api-key").write_text("k2\n")
            (tmp_path / "endpoints").write_text(f"http://127.0.0.1:{b.server_port}\n")
            return first, await asyncio.wait_for(later, 30)

        first, later = asyncio.run(go())
        assert first.content == later.content == "DONE"
        m = fleet.metrics()
        assert m["retried_calls"] == 1 and m["recovery"]["endpoint_changes"] == [1]
        assert list(m["errors"]) == ["OpenAIConnectionError"]  # langchain-openai's wrapper of APIConnectionError
    finally:
        if b is not None:
            b.shutdown()
            b.server_close()

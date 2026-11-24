"""The reasoning knob: a thinking budget per decision call, its cost and its modeled gain.

Without it (budget 0, the default) everything is as before; with it, the physics, the decision
calls, the fleet's requests and records, the stub and the campaign's summary.
"""

import asyncio
import itertools
import json
import math
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from autonmi.demo.config import Benchmark, ModelConfig
from autonmi.demo.fleet import (
    Fleet,
    make_fleet,
    openai_models,
    openai_think_kwargs,
    reasoning_chat_openai,
    thinking_tokens,
)
from autonmi.demo.launch.cli import parse
from autonmi.demo.workflow import physics, prompts
from autonmi.demo.workflow.graph import decision_call
from autonmi.demo.workflow.stub import WorkflowStub

KNOB = Benchmark(agents=2000, think_budget=1024, think_gain=1.0)


# --- the physics -------------------------------------------------------------------------------


def test_without_the_knob_the_physics_is_unchanged():
    b = Benchmark(agents=2000)
    for i in range(300):
        c = physics.candidate(i, b)
        assert physics.cost_scale(i, b) == 1.0
        assert physics.think_budget(i, b) == 0
        assert physics.contraction(physics.think_budget(i, b), b) == b.contraction
        assert physics.next_point(c, c.t_ref, c.d_ref, b) == physics.next_point(c, c.t_ref, c.d_ref, b, 0)
    # a budget without a gain costs tokens and changes nothing else
    cost_only = Benchmark(agents=2000, think_budget=1024, think_gain=0.0)
    for i in range(300):
        c = physics.candidate(i, b)
        assert physics.expected_sims(c, cost_only) == physics.expected_sims(c, b)
        assert physics.sim_seconds(c, 800.0, 0.1, cost_only) == physics.sim_seconds(c, 800.0, 0.1, b)


def test_contraction_falls_with_the_budget_with_diminishing_returns():
    k = [physics.contraction(b, KNOB) for b in (0, 256, 768, 1792, 3840)]  # log2(1 + b / 256) = 0, 1, 2, 3, 4
    assert k[0] == KNOB.contraction
    assert k == pytest.approx([KNOB.contraction / (1 + n) for n in range(5)])
    gains = [a - b for a, b in itertools.pairwise(k)]
    assert all(g > 0 for g in gains) and gains == sorted(gains, reverse=True)
    assert physics.contraction(1024, Benchmark(think_gain=2.0)) < physics.contraction(1024, Benchmark(think_gain=1.0))


def test_cost_scales_are_seeded_lognormal_with_median_one():
    b = Benchmark(sim_cost_sigma=0.5)
    assert physics.cost_scale(7, b) == physics.cost_scale(7, b)
    assert physics.cost_scale(7, Benchmark(sim_cost_sigma=0.5, seed=1)) != physics.cost_scale(7, b)
    xs = sorted(physics.cost_scale(i, b) for i in range(4000))
    assert 0.95 < xs[len(xs) // 2] < 1.05
    sigma = math.sqrt(sum(math.log(x) ** 2 for x in xs) / len(xs))
    assert 0.45 < sigma < 0.55
    # it multiplies the candidate's simulations
    plain = Benchmark()
    for i in range(50):
        c = physics.candidate(i, b)
        assert physics.sim_seconds(c, 800.0, 0.1, b) == pytest.approx(
            physics.sim_seconds(c, 800.0, 0.1, plain) * physics.cost_scale(i, b)
        )
    fixed = Benchmark(sim_distribution="fixed", sim_median_s=3.0, sim_cost_sigma=0.5)
    assert physics.sim_seconds(physics.candidate(5, fixed), 800.0, 0.1, fixed) == pytest.approx(
        3.0 * physics.cost_scale(5, fixed)
    )
    assert Benchmark(sim_cost_sigma=0.5).sim_mean_s == pytest.approx(Benchmark().sim_mean_s * math.exp(0.125))


def test_budgets_by_policy():
    fixed = Benchmark(think_budget=512, sim_cost_sigma=0.5)
    prop = Benchmark(think_budget=512, sim_cost_sigma=0.5, think_policy="proportional", think_budget_max=900)
    for i in range(200):
        assert physics.think_budget(i, fixed) == 512
        assert physics.think_budget(i, prop) == min(round(512 * physics.cost_scale(i, prop)), 900)
    assert max(physics.think_budget(i, prop) for i in range(200)) == 900  # clipped
    assert physics.think_budget(3, Benchmark(think_budget=512, think_policy="proportional")) == 512  # no spread


def test_with_the_gain_agents_converge_in_fewer_simulations_and_still_verify():
    plain = Benchmark(agents=2000)
    before = [physics.expected_sims(physics.candidate(i, plain), plain) for i in range(2000)]
    after = [physics.expected_sims(physics.candidate(i, KNOB), KNOB) for i in range(2000)]
    assert all(a <= b for a, b in zip(after, before))
    assert sum(after) < sum(before)
    # an agent that follows each analysis ends where the run verifies it
    for i in range(300):
        c = physics.candidate(i, KNOB)
        b = physics.think_budget(i, KNOB)
        t, d = physics.reference(c, KNOB)
        for n in range(1, physics.expected_sims(c, KNOB) + 1):
            _, done, nxt = physics.analysis(c, t, d, n, KNOB, b)
            if done:
                break
            t, d = nxt
        assert done and physics.verifies(c, t, d, KNOB)


def test_knob_parameters_are_checked():
    for bad in ({"think_budget": -1}, {"think_policy": "greedy"}, {"think_gain": -0.5}, {"sim_cost_sigma": -1}):
        with pytest.raises(ValueError):
            Benchmark(**bad)


# --- decision calls ----------------------------------------------------------------------------


def _tool(name: str) -> ToolMessage:
    return ToolMessage("{}", name=name, tool_call_id="c")


def test_decision_calls_follow_a_lookup_or_an_analysis():
    b = Benchmark()
    start = [SystemMessage("s"), HumanMessage("task")]
    asked = AIMessage("", tool_calls=[{"name": "lookup_reference", "args": {}, "id": "c"}])
    assert not decision_call(start, b)  # asks for the lookup
    assert decision_call([*start, asked, _tool("lookup_reference")], b)
    assert not decision_call([*start, asked, _tool("simulate")], b)  # asks for the analysis
    assert decision_call([*start, asked, _tool("analyze")], b)
    assert not decision_call([*start, asked, _tool("report")], b)  # the final answer
    assert not decision_call([*start, AIMessage("DONE"), HumanMessage(prompts.NUDGE)], b)
    # with no lookups, the first call chooses the first simulation
    none = Benchmark(lookup_calls=0)
    assert decision_call(start, none)
    assert not decision_call([*start, AIMessage("DONE"), HumanMessage(prompts.NUDGE)], none)


# --- the requests ------------------------------------------------------------------------------


def _openai(**cfg):
    return openai_models(ModelConfig(kind="openai", endpoints=["http://127.0.0.1:1"], **cfg))[0]


def test_a_call_with_a_budget_turns_thinking_on_and_one_without_is_sent_as_before():
    cfg = ModelConfig(kind="openai", endpoints=["http://127.0.0.1:1"], max_tokens=512)
    model = _openai(max_tokens=512)
    msgs = [HumanMessage("hi")]
    plain = model._get_request_payload(msgs)
    assert plain["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "thinking_token_budget" not in json.dumps(plain)
    think = model._get_request_payload(msgs, **openai_think_kwargs(cfg)(1024))
    assert think["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}, "thinking_token_budget": 1024}
    assert think.get("max_completion_tokens", think.get("max_tokens")) == 512 + 1024
    # the fleet sends nothing extra for a call without a budget, or with 0
    sent = []

    class Rec:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            sent.append(kwargs)
            return AIMessage("DONE")

    fleet = Fleet([Rec()], cap=4, think_kwargs=openai_think_kwargs(cfg))

    async def go():
        await fleet.ainvoke("mat-000001", msgs)
        await fleet.ainvoke("mat-000001", msgs, think_budget=0)
        await fleet.ainvoke("mat-000001", msgs, think_budget=64)

    asyncio.run(go())
    assert sent[0] == sent[1] == {}
    assert sent[2]["extra_body"]["thinking_token_budget"] == 64


def _vllm_response(reasoning: str | None, tool: bool = True, completion: int = 300) -> dict:
    message = {"role": "assistant", "content": None if tool else "DONE"}
    if tool:
        args = json.dumps({"temperature": 812.5, "doping": 0.1})
        message["tool_calls"] = [
            {"id": "chatcmpl-tool-1", "type": "function", "function": {"name": "simulate", "arguments": args}}
        ]
    if reasoning is not None:
        message["reasoning"] = reasoning
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "Qwen3-8B",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool else "stop"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": completion, "total_tokens": 1000 + completion},
    }


def test_thinking_is_counted_and_kept_out_of_the_conversation():
    from langchain_openai.chat_models.base import _convert_message_to_dict

    model = _openai()
    thought = "Let me think about the next conditions. " * 30
    reply = model._create_chat_result(_vllm_response(thought)).generations[0].message
    assert reply.tool_calls[0]["name"] == "simulate"
    assert thought not in json.dumps(reply.model_dump(), default=str)  # not in content, kwargs or metadata
    assert "reasoning" not in json.dumps(_convert_message_to_dict(reply))  # not sent back with the history
    n = reply.usage_metadata["output_token_details"]["reasoning"]
    assert n == thinking_tokens(thought, reply, 300)
    assert 250 < n < 300  # most of the reply's characters are the reasoning's
    # with a tokenizer, its count
    model._tokenizer = type(
        "Tok", (), {"encode": lambda self, text, add_special_tokens: type("E", (), {"ids": text.split()})()}
    )()
    reply = model._create_chat_result(_vllm_response(thought)).generations[0].message
    assert reply.usage_metadata["output_token_details"]["reasoning"] == len(thought.split())
    # thinking off: nothing to count
    reply = model._create_chat_result(_vllm_response(None)).generations[0].message
    assert "reasoning" not in (reply.usage_metadata.get("output_token_details") or {})
    assert reasoning_chat_openai() is reasoning_chat_openai()


# --- the fleet's record and the stub -----------------------------------------------------------


def test_the_stub_thinks_for_its_budget_at_its_decode_rate():
    bench = Benchmark(agents=10)
    stub = WorkflowStub(bench=bench, decode_tps=2000.0, think_median=0)  # the whole budget
    msgs = [
        SystemMessage(prompts.system_prompt(bench)),
        HumanMessage(prompts.task_message(physics.candidate(1, bench), bench)),
    ]

    async def call(**kw):
        t = time.perf_counter()
        r = await stub.ainvoke(msgs, **kw)
        return r, time.perf_counter() - t

    plain, _ = asyncio.run(call())
    thought, took = asyncio.run(call(think_budget=200))
    assert "output_token_details" not in plain.usage_metadata
    assert thought.usage_metadata["output_token_details"] == {"reasoning": 200}
    assert thought.usage_metadata["output_tokens"] == plain.usage_metadata["output_tokens"] + 200
    assert took >= 0.1
    assert thought.tool_calls == plain.tool_calls


def test_the_fleet_records_budgets_and_thinking_per_call():
    fleet = make_fleet(ModelConfig(kind="stub", stub_decode_tps=1e6, stub_think_median=0), None, Benchmark(agents=10))
    bench = Benchmark(agents=10)
    msgs = [
        SystemMessage(prompts.system_prompt(bench)),
        HumanMessage(prompts.task_message(physics.candidate(1, bench), bench)),
    ]

    async def go():
        await fleet.ainvoke("mat-000001", msgs)  # before the knob's first call: recorded as no budget
        for b in (0, 300, 0, 500):
            await fleet.ainvoke("mat-000001", msgs, think_budget=b)

    asyncio.run(go())
    raw = fleet.raw()
    assert raw["budget"] == [0, 0, 300, 0, 500] and raw["thinking"] == [0, 0, 300, 0, 500]
    t = fleet.metrics()["thinking"]
    assert t["thinking_per_decision_call"]["count"] == 2 and t["thinking_tokens"] == 800 and t["over_budget_calls"] == 0
    assert fleet.metrics()["decision_calls"] == 0  # decision calls are the graph's to say (`Fleet.decided`)
    assert t["thinking_per_decision_call"]["max"] == 500 and t["counted_by"] == "stub"
    assert fleet.per_agent["mat-000001"][3] == 800
    # without the knob, no record of it
    plain = make_fleet(ModelConfig(kind="stub"), None, bench)
    asyncio.run(plain.ainvoke("mat-000001", msgs))
    assert "thinking" not in plain.metrics() and "budget" not in plain.raw()


def test_the_flags():
    cfg = parse(
        ["--think-budget", "768", "--think-policy", "proportional", "--think-budget-max", "2048", "--think-gain", "1.5",
         "--sim-cost-sigma", "0.4", "--stub-decode-rate", "45", "--tokenizer", "/models/Qwen3-8B"]
    )  # fmt: skip
    b = cfg.bench
    assert (b.think_budget, b.think_policy, b.think_budget_max, b.think_gain, b.sim_cost_sigma) == (
        768, "proportional", 2048, 1.5, 0.4
    )  # fmt: skip
    assert cfg.model.stub_decode_tps == 45 and cfg.model.tokenizer == "/models/Qwen3-8B"
    d = parse([]).bench
    assert (d.think_budget, d.think_gain, d.sim_cost_sigma) == (0, 0.0, 0.0)


def test_the_tools_schemas_do_not_change():
    from autonmi.demo.host.compute import Compute
    from autonmi.demo.workflow.tools import make_tools

    bench = Benchmark()
    ctx = type("Ctx", (), {"bench": bench, "compute": Compute(None, "memory", bench)})()
    simulate = make_tools(ctx)[0]
    assert set(simulate.tool_call_schema.model_json_schema()["properties"]) == {"temperature", "doping"}


def test_admission_counts_the_thinking_budget_and_the_estimate_leaves_the_thinking_out():
    bench = Benchmark(agents=10)
    fleet = make_fleet(
        ModelConfig(kind="stub", stub_decode_tps=1e6, stub_think_median=0, cap_tokens_per_replica=100_000), None, bench
    )
    msgs = [
        SystemMessage(prompts.system_prompt(bench)),
        HumanMessage(prompts.task_message(physics.candidate(1, bench), bench)),
    ]

    async def go(b):
        await fleet.ainvoke("mat-000001", msgs, think_budget=b)

    asyncio.run(go(0))
    asyncio.run(go(0))  # now the conversation's size is known
    plain = fleet.rec["estimate"][-1]
    asyncio.run(go(4000))
    assert fleet.rec["estimate"][-1] == plain + 4000  # the same conversation, known size, plus the budget
    assert fleet.fleet.stats()["gates"][0]["tokens_in_flight_max"] >= plain + 4000
    kept = fleet.rec["prompt"][-1] + fleet.rec["completion"][-1] - 4000  # without the thinking
    asyncio.run(go(0))  # the same messages again: the agent's learned size, plus the reply's reserve
    assert fleet.rec["estimate"][-1] == kept + fleet.reply_reserve


def test_the_thinking_switch_is_the_models_configuration():
    other = {"thinking_off": {"thinking": False}, "thinking_on": {"thinking": True, "effort": "high"}}
    cfg = ModelConfig(kind="openai", endpoints=["http://127.0.0.1:1"], **other)
    model = openai_models(cfg)[0]
    msgs = [HumanMessage("hi")]
    assert model._get_request_payload(msgs)["extra_body"] == {"chat_template_kwargs": {"thinking": False}}
    on = model._get_request_payload(msgs, **openai_think_kwargs(cfg)(256))["extra_body"]
    assert on == {"chat_template_kwargs": {"thinking": True, "effort": "high"}, "thinking_token_budget": 256}
    flags = parse(["--thinking-off", '{"thinking": false}', "--thinking-on", '{"thinking": true}']).model
    assert (flags.thinking_off, flags.thinking_on) == ({"thinking": False}, {"thinking": True})
    assert (parse([]).model.thinking_off, parse([]).model.thinking_on) == (
        {"enable_thinking": False},
        {"enable_thinking": True},
    )


def test_the_tokenizer_is_loaded_at_start_up(tmp_path, monkeypatch):
    import autonmi.demo.fleet as fleet_mod

    loaded = []
    monkeypatch.setattr(fleet_mod, "load_tokenizer", lambda path: loaded.append(path) or object())
    models = openai_models(
        ModelConfig(kind="openai", endpoints=["http://127.0.0.1:1", "http://127.0.0.1:2"], tokenizer="/models/x")
    )
    assert loaded == ["/models/x"]  # once, shared by the replicas
    assert models[0]._tokenizer is models[1]._tokenizer is not None


def test_the_stub_thinks_min_budget_and_a_natural_length():
    bench = Benchmark(agents=500)
    stub = WorkflowStub(bench=bench, think_median=320.0, think_sigma=0.25)
    convs = [
        [SystemMessage("s"), HumanMessage(prompts.task_message(physics.candidate(i, bench), bench))] for i in range(500)
    ]
    natural = sorted(stub.thinking(c, 100_000) for c in convs)
    assert 300 < natural[250] < 340  # the median
    assert 1.25 < natural[450] / natural[250] < 1.5  # p90 over p50, about Qwen3-8B's 1.37
    assert stub.thinking(convs[0], 100_000) == stub.thinking(convs[0], 100_000)  # seeded
    assert all(stub.thinking(c, 128) == min(128, stub.thinking(c, 100_000)) for c in convs)
    assert stub.thinking(convs[0], 0) == 0
    assert WorkflowStub(bench=bench, think_median=0).thinking(convs[0], 700) == 700


def test_the_gain_counts_the_tokens_used_or_the_budget_asked():
    used = Benchmark(think_budget=512, think_gain=1.0)
    asked = Benchmark(think_budget=512, think_gain=1.0, think_gain_on="asked")
    assert physics.gain_budget(512, 300, used) == 300 and physics.gain_budget(512, 900, used) == 512
    assert physics.gain_budget(512, 300, asked) == 512
    assert physics.gain_budget(512, None, used) == 512  # no count: the budget
    assert not physics.counts_known(used) and physics.counts_known(asked)
    assert physics.counts_known(Benchmark()) and physics.counts_known(Benchmark(think_budget=512, think_gain=0.0))
    # fewer tokens used, less gain: between the counts with the whole budget and with none
    plain = Benchmark()
    for i in range(300):
        c = physics.candidate(i, used)
        assert physics.expected_sims(c, used) <= physics.expected_sims(c, used, 100) <= physics.expected_sims(c, plain)
    assert parse(["--think-gain-on", "asked"]).bench.think_gain_on == "asked"
    assert parse([]).bench.think_gain_on == "used"


def test_a_model_rebuilt_after_an_outage_keeps_the_knobs_settings(monkeypatch):
    import autonmi.demo.fleet as fleet_mod

    tok = object()
    monkeypatch.setattr(fleet_mod, "load_tokenizer", lambda path: tok)
    cfg = ModelConfig(
        kind="openai", endpoints=["http://127.0.0.1:1"], tokenizer="/models/x", outage_s=60.0,
        thinking_off={"thinking": False},
    )  # fmt: skip
    fleet = make_fleet(cfg, None, Benchmark(agents=10))
    assert fleet.recovery is not None and fleet.thinking_counted == "tokenizer"
    rebuilt = fleet.recovery.build("http://127.0.0.1:2", "new-key")  # a requeued model job: new port and key
    assert isinstance(rebuilt, reasoning_chat_openai()) and rebuilt._tokenizer is tok
    payload = rebuilt._get_request_payload([HumanMessage("hi")])
    assert payload["extra_body"] == {"chat_template_kwargs": {"thinking": False}}
    assert str(rebuilt.openai_api_base).startswith("http://127.0.0.1:2")

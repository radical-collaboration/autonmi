"""The stub model asks again for a lookup that failed, as a model reading the error would (MTU-120)."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from autonmi.demo.config import Benchmark
from autonmi.demo.workflow import physics, prompts
from autonmi.demo.workflow.stub import ToolGaveUp, WorkflowStub

BENCH = Benchmark(agents=10)
CID = physics.cid_of(3)


def conversation(*lookups: dict) -> list:
    msgs = [
        SystemMessage(prompts.system_prompt(BENCH)),
        HumanMessage(prompts.task_message(physics.candidate(3, BENCH), BENCH)),
    ]
    for k, data in enumerate(lookups):
        msgs.append(
            AIMessage("", tool_calls=[{"name": "lookup_reference", "args": {"material": CID}, "id": f"call-{k}"}])
        )
        msgs.append(ToolMessage(json.dumps(data), name="lookup_reference", tool_call_id=f"call-{k}"))
    return msgs


FAILED = {"error": "lookup_reference failed: TimeoutError: MCP call 'lookup_reference' took more than 120.0 s"}


def test_a_failed_lookup_is_asked_again():
    stub = WorkflowStub(bench=BENCH, tool_retries=3)
    assert stub.next_call(conversation()) == ("lookup_reference", {"material": CID})
    for failures in range(1, 4):
        assert stub.next_call(conversation(*[FAILED] * failures)) == ("lookup_reference", {"material": CID})


def test_the_agent_goes_on_from_the_lookup_that_answered():
    stub = WorkflowStub(bench=BENCH, tool_retries=3)
    ref = physics.lookup(physics.candidate(3, BENCH), BENCH)
    name, args = stub.next_call(conversation(FAILED, FAILED, ref))
    assert name == "simulate"
    assert args == {"temperature": ref["synthesis_temperature_k"], "doping": ref["dopant_fraction"]}


def test_the_stub_gives_up_after_its_retries():
    stub = WorkflowStub(bench=BENCH, tool_retries=2)
    with pytest.raises(ToolGaveUp, match="failed 3 times in a row: lookup_reference failed: TimeoutError"):
        stub.next_call(conversation(FAILED, FAILED, FAILED))
    with pytest.raises(ToolGaveUp):
        WorkflowStub(bench=BENCH, tool_retries=0).next_call(conversation(FAILED))

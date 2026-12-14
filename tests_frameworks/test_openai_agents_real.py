"""Execlave guardrails and tracing processor against the real openai-agents
package (supported: >=0.18).

A fake Model (the SDK's own Model interface, so it works on every supported
version) asks for one tool call, then answers. No OpenAI API is called.
"""

from __future__ import annotations

import json
import logging

import pytest

pytest.importorskip("agents.tool_guardrails")

from agents import (  # noqa: E402
    Agent,
    InputGuardrailTripwireTriggered,
    Runner,
    function_tool,
    set_trace_processors,
)
from agents.exceptions import ToolInputGuardrailTripwireTriggered  # noqa: E402
from agents.items import ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from agents.usage import Usage  # noqa: E402
from openai.types.responses import (  # noqa: E402
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from execlave.integrations.openai_agents import (  # noqa: E402
    ExeclaveTracingProcessor,
    execlave_input_guardrail,
    execlave_tool_guardrail,
    guard_agent_tools,
)

from .conftest import make_client  # noqa: E402

EXECUTED: list[str] = []


@function_tool
def issue_refund(order_id: str) -> str:
    """Issue a refund for an order."""
    EXECUTED.append(order_id)
    return f"refunded {order_id}"


class FakeModel(Model):
    """Turn 1: call issue_refund. Turn 2: answer "done". Records its inputs."""

    def __init__(self) -> None:
        self.inputs: list = []

    async def get_response(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.inputs.append(kwargs.get("input", args[1] if len(args) > 1 else None))
        if len(self.inputs) == 1:
            output = [
                ResponseFunctionToolCall(
                    id="fc_1",
                    call_id="call_1",
                    type="function_call",
                    name="issue_refund",
                    arguments=json.dumps({"order_id": "A-1"}),
                )
            ]
        else:
            output = [
                ResponseOutputMessage(
                    id="msg_1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(type="output_text", text="done", annotations=[])],
                )
            ]
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):  # noqa: ANN002, ANN003
        raise NotImplementedError

    def tool_output_seen(self) -> str:
        return json.dumps(self.inputs[-1], default=str)


def _agent(**kwargs):
    model = FakeModel()
    return Agent(name="support", instructions="Handle refunds.", tools=[issue_refund], model=model, **kwargs), model


@pytest.fixture(autouse=True)
def _reset():
    EXECUTED.clear()
    issue_refund.tool_input_guardrails = None
    issue_refund.tool_output_guardrails = None
    set_trace_processors([])
    yield
    EXECUTED.clear()
    issue_refund.tool_input_guardrails = None
    issue_refund.tool_output_guardrails = None
    set_trace_processors([])


def _refuse_tools(decision):
    return lambda payload: decision if payload.get("tools") else "allow"


def _run(agent):
    return Runner.run_sync(agent, "Refund order A-1")


def test_allowed_tool_call_runs_after_the_check(exe, policy_server):
    agent, model = _agent()
    guard_agent_tools(agent, exe, agent_id="bot")

    result = _run(agent)

    assert EXECUTED == ["A-1"]
    assert policy_server.tools_enforced() == [["issue_refund"]]
    assert policy_server.enforce_calls[0]["metadata"] == {"toolInput": {"order_id": "A-1"}}
    assert result.final_output == "done"


def test_warn_runs_the_tool_and_logs(exe, policy_server, caplog):
    policy_server.decide = _refuse_tools("warn")
    agent, _ = _agent()
    guard_agent_tools(agent, exe, agent_id="bot")

    with caplog.at_level(logging.WARNING, logger="Execlave.tool_guard"):
        _run(agent)

    assert EXECUTED == ["A-1"]
    assert "Refund tool used" in caplog.text


def test_block_stops_the_tool_and_tells_the_model(exe, policy_server):
    policy_server.decide = _refuse_tools("block")
    agent, model = _agent()
    guard_agent_tools(agent, exe, agent_id="bot")

    result = _run(agent)

    assert EXECUTED == []
    assert "Execlave policy blocked this tool call" in model.tool_output_seen()
    assert result.final_output == "done"


def test_block_can_halt_the_run(exe, policy_server):
    policy_server.decide = _refuse_tools("block")
    agent, _ = _agent()
    guard_agent_tools(agent, exe, agent_id="bot", on_refusal="raise")

    with pytest.raises(ToolInputGuardrailTripwireTriggered):
        _run(agent)

    assert EXECUTED == []


def test_require_approval_approved_runs_the_tool(exe, policy_server):
    policy_server.decide = _refuse_tools("approve")
    agent, _ = _agent()
    guard_agent_tools(agent, exe, agent_id="bot")

    _run(agent)

    assert EXECUTED == ["A-1"]
    assert policy_server.approval_polls()


def test_require_approval_denied_refuses_the_tool(exe, policy_server):
    policy_server.decide = _refuse_tools("deny")
    agent, model = _agent()
    guard_agent_tools(agent, exe, agent_id="bot")

    _run(agent)

    assert EXECUTED == []
    assert "denied" in model.tool_output_seen()


def test_outage_fails_open_by_default(exe, policy_server):
    policy_server.decide = lambda payload: "outage"
    agent, _ = _agent()
    guard_agent_tools(agent, exe, agent_id="bot")

    _run(agent)

    assert EXECUTED == ["A-1"]


def test_outage_fails_closed_when_configured(policy_server):
    policy_server.decide = lambda payload: "outage"
    agent, _ = _agent()
    guard_agent_tools(agent, make_client(enforcement_on_outage="fail_closed"), agent_id="bot")

    _run(agent)

    assert EXECUTED == []


def test_guard_agent_tools_is_idempotent(exe, policy_server):
    agent, _ = _agent()
    guard_agent_tools(agent, exe, agent_id="bot")
    guard_agent_tools(agent, exe, agent_id="bot")

    assert len(issue_refund.tool_input_guardrails) == 1


def test_single_tool_guardrail_can_be_attached_directly(exe, policy_server):
    policy_server.decide = _refuse_tools("block")
    agent, _ = _agent()
    issue_refund.tool_input_guardrails = [execlave_tool_guardrail(exe, agent_id="bot")]

    _run(agent)

    assert EXECUTED == []


def test_input_guardrail_blocks_before_the_model_runs(exe, policy_server):
    policy_server.decide = lambda payload: "block" if not payload.get("tools") else "allow"
    agent, model = _agent(input_guardrails=[execlave_input_guardrail(exe, agent_id="bot")])

    with pytest.raises(InputGuardrailTripwireTriggered) as raised:
        _run(agent)

    assert model.inputs == []
    assert EXECUTED == []
    info = raised.value.guardrail_result.output.output_info
    assert info["message"].startswith("Execlave policy blocked this input")
    assert "Refund order A-1" in policy_server.enforce_calls[0]["input"]


def test_input_guardrail_allows(exe, policy_server):
    agent, _ = _agent(input_guardrails=[execlave_input_guardrail(exe, agent_id="bot")])

    result = _run(agent)

    assert result.final_output == "done"


@pytest.mark.anyio
async def test_async_run_block(exe, policy_server):
    policy_server.decide = _refuse_tools("block")
    agent, model = _agent()
    guard_agent_tools(agent, exe, agent_id="bot")

    await Runner.run(agent, "Refund order A-1")

    assert EXECUTED == []


def test_processor_traces_the_run_without_enforcing(exe, policy_server):
    agent, _ = _agent()
    set_trace_processors([ExeclaveTracingProcessor(exe, agent_id="bot")])

    _run(agent)

    assert EXECUTED == ["A-1"]
    assert policy_server.enforce_calls == []
    kinds = {span.get("metadata", {}).get("spanKind") for span in policy_server.sent_spans()}
    assert {"agent", "tool"} <= kinds


def test_blocked_output_never_reaches_the_model(exe, policy_server):
    policy_server.decide = lambda payload: "block" if payload.get("toolOutputs") else "allow"
    agent, model = _agent()
    guard_agent_tools(agent, exe, agent_id="bot")

    _run(agent)

    assert EXECUTED == ["A-1"]
    assert "Execlave policy blocked this tool output" in model.tool_output_seen()


def test_output_scan_can_be_turned_off(exe, policy_server):
    policy_server.decide = lambda payload: "block" if payload.get("toolOutputs") else "allow"
    agent, model = _agent()
    guard_agent_tools(agent, exe, agent_id="bot", scan_tool_outputs=False)

    _run(agent)

    assert "Execlave policy blocked" not in model.tool_output_seen()

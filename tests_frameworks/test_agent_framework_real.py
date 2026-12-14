"""Execlave middleware in a real Microsoft Agent Framework Agent.

A scripted chat client (the same layers the provider clients compose:
function invocation, chat middleware, telemetry) asks for one function call,
then answers. Each test checks whether the function really ran and what the
model received as its result.
"""

from __future__ import annotations

import json
import logging

import pytest

pytest.importorskip("agent_framework")

from agent_framework import (  # noqa: E402
    Agent,
    BaseChatClient,
    ChatMiddlewareLayer,
    ChatResponse,
    ChatResponseUpdate,
    Content,
    FunctionInvocationLayer,
    Message,
    tool,
)
from agent_framework.observability import ChatTelemetryLayer  # noqa: E402

from execlave.integrations.agent_framework import (  # noqa: E402
    ExeclaveAgentMiddleware,
    ExeclaveFunctionMiddleware,
    execlave_middleware,
)

from .conftest import make_client  # noqa: E402

EXECUTED: list[str] = []


@tool(approval_mode="never_require")
def issue_refund(order_id: str) -> str:
    """Issue a refund for an order."""
    EXECUTED.append(order_id)
    return f"refunded {order_id}"


def _call() -> Content:
    return Content.from_function_call(call_id="call_1", name="issue_refund", arguments={"order_id": "A-1"})


class ScriptedClient(FunctionInvocationLayer, ChatMiddlewareLayer, ChatTelemetryLayer, BaseChatClient):
    """Turn 1: call issue_refund. Turn 2: answer "done"."""

    def __init__(self, **kwargs):  # noqa: ANN003
        super().__init__(**kwargs)
        self.requests: list[list[Message]] = []

    def _inner_get_response(self, *, messages, stream, options, **kwargs):  # noqa: ANN001, ANN003
        self.requests.append(list(messages))
        first = len(self.requests) == 1
        if stream:

            async def updates():
                yield ChatResponseUpdate(
                    role="assistant", contents=[_call()] if first else [Content.from_text("done")]
                )

            return self._build_response_stream(updates())

        async def respond() -> ChatResponse:
            contents = [_call()] if first else ["done"]
            return ChatResponse(messages=[Message(role="assistant", contents=contents)])

        return respond()

    def function_result_seen_by_model(self) -> str:
        for message in reversed(self.requests[-1]):
            for content in message.contents:
                if getattr(content, "type", None) == "function_result":
                    return json.dumps(content.to_dict(), default=str)
        raise AssertionError("no function result was sent to the model")


def _agent(middleware) -> tuple[Agent, ScriptedClient]:
    client = ScriptedClient()
    return Agent(client=client, name="support", tools=[issue_refund], middleware=middleware), client


@pytest.fixture(autouse=True)
def _reset():
    EXECUTED.clear()
    yield
    EXECUTED.clear()


def _refuse_tools(decision):
    return lambda payload: decision if payload.get("tools") else "allow"


pytestmark = pytest.mark.anyio


async def test_allowed_call_runs_after_the_check(exe, policy_server):
    agent, client = _agent(execlave_middleware(exe, agent_id="bot"))

    response = await agent.run("Refund order A-1")

    assert EXECUTED == ["A-1"]
    assert policy_server.tools_enforced() == [["issue_refund"]]
    assert "refunded A-1" in client.function_result_seen_by_model()
    assert response.text == "done"


async def test_warn_runs_the_function_and_logs(exe, policy_server, caplog):
    policy_server.decide = _refuse_tools("warn")
    agent, _ = _agent(execlave_middleware(exe, agent_id="bot"))

    with caplog.at_level(logging.WARNING, logger="Execlave.tool_guard"):
        await agent.run("Refund order A-1")

    assert EXECUTED == ["A-1"]
    assert "Refund tool used" in caplog.text


async def test_block_stops_the_function_and_tells_the_model(exe, policy_server):
    policy_server.decide = _refuse_tools("block")
    agent, client = _agent(execlave_middleware(exe, agent_id="bot"))

    response = await agent.run("Refund order A-1")

    assert EXECUTED == []
    seen = client.function_result_seen_by_model()
    assert "Execlave policy blocked this tool call" in seen
    assert "Tool call refused by policy" in seen
    assert response.text == "done"


async def test_block_can_abort_the_run(exe, policy_server):
    agent_framework = pytest.importorskip("agent_framework")
    if not hasattr(agent_framework, "MiddlewareFailure"):
        pytest.skip("MiddlewareFailure arrived in agent-framework-core 1.15")
    MiddlewareFailure = agent_framework.MiddlewareFailure

    policy_server.decide = _refuse_tools("block")
    agent, _ = _agent(
        [ExeclaveFunctionMiddleware(exe, agent_id="bot", on_refusal="raise")]
    )

    with pytest.raises(MiddlewareFailure):
        await agent.run("Refund order A-1")

    assert EXECUTED == []


async def test_require_approval_approved_runs_the_function(exe, policy_server):
    policy_server.decide = _refuse_tools("approve")
    agent, _ = _agent(execlave_middleware(exe, agent_id="bot"))

    await agent.run("Refund order A-1")

    assert EXECUTED == ["A-1"]
    assert policy_server.approval_polls()


async def test_require_approval_denied_refuses_the_function(exe, policy_server):
    policy_server.decide = _refuse_tools("deny")
    agent, client = _agent(execlave_middleware(exe, agent_id="bot"))

    await agent.run("Refund order A-1")

    assert EXECUTED == []
    assert "denied" in client.function_result_seen_by_model()


async def test_outage_fails_open_by_default(exe, policy_server):
    policy_server.decide = lambda payload: "outage"
    agent, _ = _agent(execlave_middleware(exe, agent_id="bot"))

    await agent.run("Refund order A-1")

    assert EXECUTED == ["A-1"]


async def test_outage_fails_closed_when_configured(policy_server):
    policy_server.decide = lambda payload: "outage"
    agent, _ = _agent(execlave_middleware(make_client(enforcement_on_outage="fail_closed"), agent_id="bot"))

    await agent.run("Refund order A-1")

    assert EXECUTED == []


async def test_run_and_function_are_traced_as_parent_and_child(exe, policy_server):
    agent, _ = _agent(execlave_middleware(exe, agent_id="bot"))

    await agent.run("Refund order A-1")

    spans = {s["metadata"]["spanKind"]: s for s in policy_server.sent_spans()}
    run, call = spans["agent"], spans["tool"]
    assert call["metadata"]["parentSpanId"] == run["metadata"]["spanId"]
    assert call["traceId"] == run["traceId"]
    assert run["output"] == "done"
    assert call["input"] == {"order_id": "A-1"}


async def test_streaming_run_is_enforced_and_traced(exe, policy_server):
    policy_server.decide = _refuse_tools("block")
    agent, _ = _agent(execlave_middleware(exe, agent_id="bot"))

    text = ""
    async for update in agent.run("Refund order A-1", stream=True):
        text += update.text or ""

    assert EXECUTED == []
    assert "done" in text
    runs = [s for s in policy_server.sent_spans() if s["metadata"]["spanKind"] == "agent"]
    assert runs and runs[0]["metadata"]["streaming"] is True


async def test_agent_middleware_alone_only_traces(exe, policy_server):
    policy_server.decide = lambda payload: "block"
    agent, _ = _agent([ExeclaveAgentMiddleware(exe, agent_id="bot")])

    await agent.run("Refund order A-1")

    assert EXECUTED == ["A-1"]
    assert policy_server.enforce_calls == []


def test_raise_mode_needs_middleware_failure(exe):
    import agent_framework

    if hasattr(agent_framework, "MiddlewareFailure"):
        assert ExeclaveFunctionMiddleware(exe, agent_id="bot", on_refusal="raise")
    else:
        with pytest.raises(ValueError, match="1.15"):
            ExeclaveFunctionMiddleware(exe, agent_id="bot", on_refusal="raise")


def test_constructors_validate_arguments(exe):
    with pytest.raises(ValueError):
        ExeclaveFunctionMiddleware(None, agent_id="bot")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ExeclaveFunctionMiddleware(exe, agent_id="")
    with pytest.raises(ValueError):
        ExeclaveFunctionMiddleware(exe, agent_id="bot", on_refusal="ignore")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ExeclaveAgentMiddleware(exe, agent_id="")


async def test_blocked_result_never_reaches_the_model(exe, policy_server):
    policy_server.decide = lambda payload: "block" if payload.get("toolOutputs") else "allow"
    agent, client = _agent(execlave_middleware(exe, agent_id="bot"))

    await agent.run("Refund order A-1")

    assert EXECUTED == ["A-1"]
    seen = client.function_result_seen_by_model()
    assert "Execlave policy blocked this tool output" in seen


async def test_result_scan_can_be_turned_off(exe, policy_server):
    policy_server.decide = lambda payload: "block" if payload.get("toolOutputs") else "allow"
    agent, client = _agent(execlave_middleware(exe, agent_id="bot", scan_tool_outputs=False))

    await agent.run("Refund order A-1")

    assert "Execlave policy blocked" not in client.function_result_seen_by_model()

"""Execlave against the real llama-index-core package: guarded tools
(enforcement) and the dispatcher event handler (tracing).

A real FunctionAgent is driven by LlamaIndex's own MockFunctionCallingLLM with
a scripted response: call issue_refund once, then answer. No model is called.
"""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.instrumentation import get_dispatcher  # noqa: E402
from llama_index.core.llms import MockLLM  # noqa: E402
from llama_index.core.tools import FunctionTool  # noqa: E402

from execlave.integrations.llamaindex import (  # noqa: E402
    ExeclaveLlamaIndexHandler,
    guard_tool,
    guard_tools,
)

from .conftest import make_client  # noqa: E402

EXECUTED: list[str] = []


def issue_refund(order_id: str) -> str:
    """Issue a refund for an order."""
    EXECUTED.append(order_id)
    return f"refunded {order_id}"


REFUND_TOOL = FunctionTool.from_defaults(fn=issue_refund)


@pytest.fixture(autouse=True)
def _reset():
    EXECUTED.clear()
    yield
    EXECUTED.clear()


def _refuse_tools(decision):
    return lambda payload: decision if payload.get("tools") else "allow"


# ---------------------------------------------------------------------------
# Guarded tools, called directly
# ---------------------------------------------------------------------------
def test_guarded_tool_keeps_its_class_and_metadata(exe):
    guarded = guard_tool(REFUND_TOOL, exe, agent_id="bot")

    assert isinstance(guarded, FunctionTool)
    assert guarded.metadata.name == "issue_refund"
    assert guarded is not REFUND_TOOL
    assert type(REFUND_TOOL) is FunctionTool  # the original is not changed
    assert guard_tool(guarded, exe, agent_id="bot") is guarded


def test_allowed_call_runs_after_the_check(exe, policy_server):
    guarded = guard_tool(REFUND_TOOL, exe, agent_id="bot")

    out = guarded.call(order_id="A-1")

    assert EXECUTED == ["A-1"]
    assert not out.is_error
    assert policy_server.tools_enforced() == [["issue_refund"]]
    assert policy_server.enforce_calls[0]["metadata"] == {"toolInput": {"order_id": "A-1"}}


def test_block_returns_an_error_output_and_does_not_run(exe, policy_server):
    policy_server.decide = _refuse_tools("block")
    guarded = guard_tool(REFUND_TOOL, exe, agent_id="bot")

    out = guarded.call(order_id="A-1")

    assert EXECUTED == []
    assert out.is_error
    assert str(out.content).startswith("Execlave policy blocked this tool call:")


def test_warn_runs_and_logs(exe, policy_server, caplog):
    policy_server.decide = _refuse_tools("warn")
    guarded = guard_tool(REFUND_TOOL, exe, agent_id="bot")

    with caplog.at_level(logging.WARNING, logger="Execlave.tool_guard"):
        guarded.call(order_id="A-1")

    assert EXECUTED == ["A-1"]
    assert "Refund tool used" in caplog.text


def test_approval_approved_and_denied(exe, policy_server):
    guarded = guard_tool(REFUND_TOOL, exe, agent_id="bot")

    policy_server.decide = _refuse_tools("approve")
    guarded.call(order_id="A-1")
    policy_server.decide = _refuse_tools("deny")
    denied = guarded.call(order_id="A-2")

    assert EXECUTED == ["A-1"]
    assert denied.is_error and "denied" in str(denied.content)


def test_outage_modes(policy_server):
    policy_server.decide = lambda payload: "outage"

    guard_tool(REFUND_TOOL, make_client(), agent_id="bot").call(order_id="A-1")
    closed = guard_tool(
        REFUND_TOOL, make_client(enforcement_on_outage="fail_closed"), agent_id="bot"
    ).call(order_id="A-2")

    assert EXECUTED == ["A-1"]
    assert closed.is_error


@pytest.mark.anyio
async def test_async_call_is_checked_once(exe, policy_server):
    guarded = guard_tool(REFUND_TOOL, exe, agent_id="bot")

    await guarded.acall(order_id="A-1")

    assert EXECUTED == ["A-1"]
    assert policy_server.tools_enforced() == [["issue_refund"]]


# ---------------------------------------------------------------------------
# Guarded tools inside a real FunctionAgent
# ---------------------------------------------------------------------------
def _agent(tools):
    workflow = pytest.importorskip("llama_index.core.agent.workflow")
    mock = pytest.importorskip("llama_index.core.llms.mock")
    from llama_index.core.base.llms.types import ChatMessage, MessageRole

    if not hasattr(mock, "MockFunctionCallingLLM"):
        pytest.skip("MockFunctionCallingLLM is not in this llama-index-core")
    from llama_index.core.base.llms.types import ToolCallBlock

    seen: list[str] = []

    def respond(messages, **kwargs):  # noqa: ANN001, ANN003
        tool_messages = [m for m in messages if m.role == MessageRole.TOOL]
        if tool_messages:
            seen.append(str(tool_messages[-1].content))
            return ChatMessage(role=MessageRole.ASSISTANT, content="done")
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[
                ToolCallBlock(
                    tool_call_id="call_1", tool_name="issue_refund", tool_kwargs={"order_id": "A-1"}
                )
            ],
        )

    llm = mock.MockFunctionCallingLLM(response_generator=respond, is_chat_model=True)
    return workflow.FunctionAgent(tools=tools, llm=llm), seen


@pytest.mark.anyio
async def test_function_agent_runs_an_allowed_tool(exe, policy_server):
    agent, seen = _agent(guard_tools([REFUND_TOOL], exe, agent_id="bot"))

    await agent.run(user_msg="Refund order A-1")

    assert EXECUTED == ["A-1"]
    assert seen and "refunded A-1" in seen[0]


@pytest.mark.anyio
async def test_function_agent_block_tells_the_model(exe, policy_server):
    policy_server.decide = _refuse_tools("block")
    agent, seen = _agent(guard_tools([REFUND_TOOL], exe, agent_id="bot"))

    await agent.run(user_msg="Refund order A-1")

    assert EXECUTED == []
    assert seen and "Execlave policy blocked this tool call" in seen[0]


# ---------------------------------------------------------------------------
# Tracing handler
# ---------------------------------------------------------------------------
@pytest.fixture()
def handler(exe):
    dispatcher = get_dispatcher()
    h = ExeclaveLlamaIndexHandler(exe, agent_id="bot")
    dispatcher.add_event_handler(h)
    yield h
    dispatcher.event_handlers.remove(h)


def test_llm_call_is_traced_with_a_json_payload(handler, policy_server):
    MockLLM().complete("Where is my order?")

    spans = policy_server.sent_spans()
    llm_spans = [s for s in spans if s.get("metadata", {}).get("spanKind") == "llm"]
    assert llm_spans, spans
    assert llm_spans[0]["input"] == "Where is my order?"
    # The CompletionResponse object arrives as JSON, not as a failed batch.
    assert llm_spans[0]["output"]["text"] == "Where is my order?"
    assert policy_server.enforce_calls == []


# ---------------------------------------------------------------------------
# Span handler registration
# ---------------------------------------------------------------------------
def test_span_handler_is_a_real_span_handler(exe):
    from llama_index.core.instrumentation.span_handlers import BaseSpanHandler

    span_handler = ExeclaveLlamaIndexHandler(exe, agent_id="bot").span_handler()
    # Every method the installed dispatcher may call exists (newer releases
    # added capture/restore_propagation_context; a stub without them made the
    # dispatcher log a traceback for every span).
    assert isinstance(span_handler, BaseSpanHandler)
    for name in ("span_enter", "span_exit", "span_drop"):
        assert callable(getattr(span_handler, name))


def test_registered_span_handler_logs_no_dispatcher_errors(exe, caplog):
    dispatcher = get_dispatcher()
    events, spans = list(dispatcher.event_handlers), list(dispatcher.span_handlers)
    handler = ExeclaveLlamaIndexHandler(exe, agent_id="bot")
    dispatcher.add_event_handler(handler)
    dispatcher.add_span_handler(handler.span_handler())
    try:
        with caplog.at_level(logging.ERROR):
            guard_tool(REFUND_TOOL, exe, agent_id="bot").call(order_id="A-1")
            if hasattr(dispatcher, "capture_propagation_context"):
                dispatcher.restore_propagation_context(dispatcher.capture_propagation_context())
    finally:
        dispatcher.event_handlers, dispatcher.span_handlers = events, spans
    assert "propagation context" not in caplog.text
    assert "has no attribute" not in caplog.text


def test_blocked_output_becomes_an_error_output(exe, policy_server):
    policy_server.decide = lambda payload: "block" if payload.get("toolOutputs") else "allow"
    guarded = guard_tool(REFUND_TOOL, exe, agent_id="bot")

    out = guarded.call(order_id="A-1")

    assert EXECUTED == ["A-1"]
    assert out.is_error
    assert str(out.content).startswith("Execlave policy blocked this tool output:")


@pytest.mark.anyio
async def test_async_output_is_scanned_once(exe, policy_server):
    guarded = guard_tool(REFUND_TOOL, exe, agent_id="bot")

    await guarded.acall(order_id="A-1")

    assert len(policy_server.output_scans()) == 1

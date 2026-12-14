"""ExeclaveMiddleware in a real LangChain 1.x agent (create_agent).

A fake chat model asks for one tool call, then answers. Each test checks
whether the tool really ran and what the model was told.
"""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("langchain.agents.middleware")

from langchain.agents import create_agent  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from execlave.errors import PolicyBlockedError  # noqa: E402
from execlave.integrations.langchain import ExeclaveMiddleware  # noqa: E402

from .conftest import make_client  # noqa: E402

EXECUTED: list[str] = []


@tool
def issue_refund(order_id: str) -> str:
    """Issue a refund for an order."""
    EXECUTED.append(order_id)
    return f"refunded {order_id}"


class _ToolCallingFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        return self


def _agent(middleware):
    model = _ToolCallingFake(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "issue_refund", "args": {"order_id": "A-1"}, "id": "call_1"}],
                ),
                AIMessage(content="done"),
            ]
        )
    )
    return create_agent(model=model, tools=[issue_refund], middleware=[middleware])


def _tool_message(result) -> ToolMessage:
    return next(m for m in result["messages"] if isinstance(m, ToolMessage))


INPUT = {"messages": [{"role": "user", "content": "Refund order A-1"}]}


@pytest.fixture(autouse=True)
def _reset():
    EXECUTED.clear()
    yield
    EXECUTED.clear()


def _refuse_tools(decision):
    return lambda payload: decision if payload.get("tools") else "allow"


def test_allowed_tool_call_runs_after_the_check(exe, policy_server):
    result = _agent(ExeclaveMiddleware(exe, agent_id="bot")).invoke(INPUT)

    assert EXECUTED == ["A-1"]
    assert policy_server.tools_enforced() == [["issue_refund"]]
    assert _tool_message(result).content == "refunded A-1"
    assert result["messages"][-1].content == "done"


def test_warn_runs_the_tool_and_logs(exe, policy_server, caplog):
    policy_server.decide = _refuse_tools("warn")

    with caplog.at_level(logging.WARNING, logger="Execlave.tool_guard"):
        _agent(ExeclaveMiddleware(exe, agent_id="bot")).invoke(INPUT)

    assert EXECUTED == ["A-1"]
    assert "Refund tool used" in caplog.text


def test_block_stops_the_tool_and_tells_the_model(exe, policy_server):
    policy_server.decide = _refuse_tools("block")

    result = _agent(ExeclaveMiddleware(exe, agent_id="bot")).invoke(INPUT)

    assert EXECUTED == []
    message = _tool_message(result)
    assert message.status == "error"
    assert message.content.startswith("Execlave policy blocked this tool call:")
    assert "Tool call refused by policy" in message.content
    # The agent carried on and answered.
    assert result["messages"][-1].content == "done"


def test_block_can_stop_the_run(exe, policy_server):
    policy_server.decide = _refuse_tools("block")

    with pytest.raises(PolicyBlockedError):
        _agent(ExeclaveMiddleware(exe, agent_id="bot", on_refusal="raise")).invoke(INPUT)

    assert EXECUTED == []


def test_require_approval_approved_runs_the_tool(exe, policy_server):
    policy_server.decide = _refuse_tools("approve")

    _agent(ExeclaveMiddleware(exe, agent_id="bot")).invoke(INPUT)

    assert EXECUTED == ["A-1"]
    assert policy_server.approval_polls()


def test_require_approval_denied_refuses_the_tool(exe, policy_server):
    policy_server.decide = _refuse_tools("deny")

    result = _agent(ExeclaveMiddleware(exe, agent_id="bot")).invoke(INPUT)

    assert EXECUTED == []
    assert "denied" in _tool_message(result).content


def test_outage_fails_open_by_default(exe, policy_server):
    policy_server.decide = lambda payload: "outage"

    _agent(ExeclaveMiddleware(exe, agent_id="bot")).invoke(INPUT)

    assert EXECUTED == ["A-1"]


def test_outage_fails_closed_when_configured(policy_server):
    policy_server.decide = lambda payload: "outage"
    exe = make_client(enforcement_on_outage="fail_closed")

    result = _agent(ExeclaveMiddleware(exe, agent_id="bot")).invoke(INPUT)

    assert EXECUTED == []
    assert _tool_message(result).status == "error"


@pytest.mark.anyio
async def test_async_agent_block(exe, policy_server):
    policy_server.decide = _refuse_tools("block")

    result = await _agent(ExeclaveMiddleware(exe, agent_id="bot")).ainvoke(INPUT)

    assert EXECUTED == []
    assert _tool_message(result).status == "error"


@pytest.mark.anyio
async def test_async_agent_approval(exe, policy_server):
    policy_server.decide = _refuse_tools("approve")

    await _agent(ExeclaveMiddleware(exe, agent_id="bot")).ainvoke(INPUT)

    assert EXECUTED == ["A-1"]


def test_constructor_validates_arguments(exe):
    with pytest.raises(ValueError):
        ExeclaveMiddleware(None, agent_id="bot")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ExeclaveMiddleware(exe, agent_id="")
    with pytest.raises(ValueError):
        ExeclaveMiddleware(exe, agent_id="bot", on_refusal="ignore")  # type: ignore[arg-type]


def test_blocked_output_never_reaches_the_model(exe, policy_server):
    policy_server.decide = lambda payload: "block" if payload.get("toolOutputs") else "allow"

    result = _agent(ExeclaveMiddleware(exe, agent_id="bot", user_id="u1")).invoke(INPUT)

    assert EXECUTED == ["A-1"]
    message = _tool_message(result)
    assert message.status == "error"
    assert message.content.startswith("Execlave policy blocked this tool output:")
    assert "refunded" not in message.content
    scan = next(c for c in policy_server.enforce_calls if c.get("toolOutputs"))
    assert scan["toolOutputs"] == [{"name": "issue_refund", "input": {"order_id": "A-1"}, "output": "refunded A-1"}]
    assert scan["userId"] == "u1"


def test_output_scan_can_be_turned_off(exe, policy_server):
    policy_server.decide = lambda payload: "block" if payload.get("toolOutputs") else "allow"

    result = _agent(ExeclaveMiddleware(exe, agent_id="bot", scan_tool_outputs=False)).invoke(INPUT)

    assert _tool_message(result).content == "refunded A-1"
    assert not any(c.get("toolOutputs") for c in policy_server.enforce_calls)

"""
Every adapter that checks a call before it runs must honour
enforcement_on_outage="fail_closed" for a check that fails without a decision
(an unexpected error inside the check), exactly as the shared tool guard
does: the call is refused. With fail_open an unexpected error is logged and
the call runs. A plan limit under plan_limit_behavior="fail_closed" reaches
every adapter as EnforcementPlanLimitError, a halt decision, and stops it.

Before 1.12.6 the AutoGen, MCP, OpenAI chat, LangChain callback, LlamaIndex
event handler, OpenAI Agents processor, CrewAI step callback and the
instrumentation event helper logged any error that was not a halt decision
and let the call run, whatever the client's settings.
"""

from __future__ import annotations

import asyncio
import types
import warnings
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from execlave.client import Execlave
from execlave.errors import (
    EnforcementCheckFailedError,
    EnforcementHaltError,
    EnforcementPlanLimitError,
    PlanLimitExceededError,
)

from tests.helpers import make_mock_response
from execlave.instrumentation.events import _maybe_enforce
from execlave.instrumentation.spans import get_span_tree
from execlave.integrations import autogen, crewai, mcp, openai_chat
from execlave.integrations._tool_guard import check_input, check_tool_call

# The unit-test job installs no frameworks: use the same stand-in modules as
# the per-adapter tests (a real install, when present, takes precedence).
from tests.integrations.test_langchain import _install_fake_langchain_core  # noqa: E402
from tests.integrations.test_llamaindex import _install_fake_llamaindex  # noqa: E402
from tests.integrations.test_openai_agents import _install_fake_agents  # noqa: E402

_install_fake_langchain_core()
_install_fake_llamaindex()
_install_fake_agents()

from execlave.integrations.langchain import ExeclaveCallbackHandler  # noqa: E402
from execlave.integrations.llamaindex import ExeclaveLlamaIndexHandler  # noqa: E402
from execlave.integrations.openai_agents import ExeclaveTracingProcessor  # noqa: E402


def _client(mode: str, error: BaseException) -> Execlave:
    session = MagicMock()
    session.headers = MagicMock()
    with patch("execlave.client.requests.Session", return_value=session):
        exe = Execlave(
            api_key="exe_test_key_0123456789",
            base_url="http://mock-server:4000",
            async_mode=False,
            enable_control_channel=False,
            enable_injection_scan=False,
            report_bypasses_to_platform=False,
            enforcement_on_outage=mode,
        )

    def failing_check(*args: Any, **kwargs: Any) -> dict:
        raise error

    exe.enforce_policy = failing_check  # type: ignore[method-assign]
    return exe


def _plan_limit() -> EnforcementPlanLimitError:
    return EnforcementPlanLimitError("enforcements", 100, 100)


# --- adapters: each runs one checked call and reports whether it ran -------


def _run_autogen(exe: Execlave) -> bool:
    ran = []

    class Agent:
        name = "a"

        def generate_reply(self, messages=None, **kwargs):
            ran.append(True)
            return {"content": "ok"}

    autogen.instrument_autogen_agent(Agent(), exe, agent_id="bot").generate_reply(
        messages=[{"role": "user", "content": "hello"}]
    )
    return bool(ran)


def _run_mcp(exe: Execlave) -> bool:
    ran = []

    class Session:
        async def call_tool(self, name, arguments=None, **kwargs):
            ran.append(True)
            return types.SimpleNamespace(content=[], isError=False)

    session = mcp.instrument_mcp_session(Session(), exe, agent_id="bot")
    asyncio.run(session.call_tool("search", {"q": "x"}))
    return bool(ran)


def _run_openai_chat(exe: Execlave) -> bool:
    ran = []

    def create(**kwargs):
        ran.append(True)
        return {"choices": [{"message": {"content": "hi"}}]}

    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    openai_chat.instrument_openai(client, exe, agent_id="bot")
    client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hello"}])
    return bool(ran)


def _run_langchain(exe: Execlave) -> bool:
    handler = ExeclaveCallbackHandler(exe, agent_id="bot")
    handler.on_tool_start({"name": "search"}, "query", run_id=uuid4())
    return True  # LangChain runs the tool when the callback returns


def _run_llamaindex(exe: Execlave) -> bool:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        handler = ExeclaveLlamaIndexHandler(exe, agent_id="bot", enforce=True)
    event_type = type("AgentToolCallEvent", (), {})
    event = event_type()
    event.tool_name = "search"
    event.arguments = {"q": "x"}
    event.span_id = "s1"
    event.id_ = "e1"
    handler._open(event, "AgentToolCallEvent", "tool", "s1")
    return True


def _run_openai_agents(exe: Execlave) -> bool:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        processor = ExeclaveTracingProcessor(exe, agent_id="bot", enforce=True)
    processor._enforce_tool("search", {"q": "x"})
    return True


def _run_crewai_step(exe: Execlave) -> bool:
    step = types.SimpleNamespace(tool="search", tool_input={"q": "x"}, result="r", output="r")
    crewai._record_step(get_span_tree(exe), exe, step, "bot", True, None, None)
    return True


def _run_events(exe: Execlave) -> bool:
    _maybe_enforce(exe, agent_id="bot", input_text="hello")
    return True


ADAPTERS = {
    "autogen": _run_autogen,
    "mcp": _run_mcp,
    "openai_chat": _run_openai_chat,
    "langchain_callback": _run_langchain,
    "llamaindex_handler": _run_llamaindex,
    "openai_agents_processor": _run_openai_agents,
    "crewai_step_callback": _run_crewai_step,
    "instrumentation_events": _run_events,
}


@pytest.mark.parametrize("adapter", sorted(ADAPTERS))
def test_fail_closed_refuses_when_the_check_fails_without_a_decision(adapter):
    exe = _client("fail_closed", RuntimeError("unexpected"))
    with pytest.raises(EnforcementCheckFailedError) as caught:
        ADAPTERS[adapter](exe)
    assert isinstance(caught.value, EnforcementHaltError)
    assert isinstance(caught.value.__cause__, RuntimeError)


@pytest.mark.parametrize("adapter", sorted(ADAPTERS))
def test_fail_open_lets_the_call_run_when_the_check_fails(adapter):
    exe = _client("fail_open", RuntimeError("unexpected"))
    assert ADAPTERS[adapter](exe) is True


@pytest.mark.parametrize("adapter", sorted(ADAPTERS))
def test_a_plan_limit_error_stops_the_call_even_with_fail_open(adapter):
    # The client raises it only with plan_limit_behavior="fail_closed"; that
    # choice must not be swallowed as a failed check.
    exe = _client("fail_open", _plan_limit())
    with pytest.raises(PlanLimitExceededError) as caught:
        ADAPTERS[adapter](exe)
    assert isinstance(caught.value, EnforcementHaltError)


def test_shared_guard_refuses_a_plan_limit_error_with_fail_open():
    exe = _client("fail_open", _plan_limit())
    decision = check_tool_call(exe, "bot", "search", {"q": "x"})
    assert not decision.allowed
    assert isinstance(decision.error, EnforcementPlanLimitError)
    assert not check_input(exe, "bot", "hello").allowed


def test_shared_guard_still_allows_an_unexpected_error_with_fail_open():
    exe = _client("fail_open", RuntimeError("unexpected"))
    assert check_tool_call(exe, "bot", "search", {"q": "x"}).allowed


def _quota_client(plan_limit_behavior: str) -> Execlave:
    body = {"error": {"code": "PLAN_LIMIT", "message": "limit", "resource": "maxTracesPerMonth", "current": 100, "max": 100}}
    session = MagicMock()
    session.headers = MagicMock()
    session.request.return_value = make_mock_response(402, body)
    with patch("execlave.client.requests.Session", return_value=session):
        return Execlave(
            api_key="exe_test_key_0123456789",
            base_url="http://mock-server:4000",
            async_mode=False,
            enable_control_channel=False,
            enable_injection_scan=False,
            report_bypasses_to_platform=False,
            plan_limit_behavior=plan_limit_behavior,
        )


def test_client_raises_a_halting_plan_limit_from_a_policy_check():
    exe = _quota_client("fail_closed")
    with pytest.raises(EnforcementPlanLimitError) as caught:
        exe.enforce_policy("bot", "hello")
    assert isinstance(caught.value, EnforcementHaltError)
    assert isinstance(caught.value, PlanLimitExceededError)
    # The cached quota state refuses the next check the same way.
    with pytest.raises(EnforcementPlanLimitError):
        exe.enforce_policy("bot", "hello again")


def test_trace_submission_keeps_the_plain_plan_limit_error():
    exe = _quota_client("fail_closed")
    with pytest.raises(EnforcementPlanLimitError):
        exe.enforce_policy("bot", "hello")
    with pytest.raises(PlanLimitExceededError) as caught:
        exe._buffer_trace({"agentId": "bot"})
    assert not isinstance(caught.value, EnforcementHaltError)


def test_fail_open_plan_limit_still_allows():
    result = _quota_client("fail_open").enforce_policy("bot", "hello")
    assert result["allowed"] is True
    assert result["source"] == "fail_open_plan_limit"

"""G-W5-2: every framework integration that takes a ``session_id`` (used for
trace spans) also sends it with its policy check, so data-flow rules are scoped
by the session. Without a session the field is absent: callers and test fakes
without the ``session_id`` keyword keep working.

Frameworks that are not installed are faked the way the per-integration tests
do (a stand-in base class at collection time); CrewAI and AutoGen are duck-typed
by the adapters, so they need no fake.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from execlave.integrations import crewai as crewai_mod
from execlave.integrations._tool_guard import check_input, check_tool_call
from execlave.integrations.autogen import instrument_autogen_agent
from execlave.integrations.crewai import instrument_crew
from execlave.integrations.openai_chat import instrument_openai
from tests.helpers import make_mock_response


# --- fake framework base classes (same pattern as tests/integrations) ------
def _install_fake_langchain_core() -> None:
    base_mod = types.ModuleType("langchain_core.callbacks.base")

    class BaseCallbackHandler:
        raise_error: bool = False
        run_inline: bool = False

    base_mod.BaseCallbackHandler = BaseCallbackHandler
    callbacks_pkg = types.ModuleType("langchain_core.callbacks")
    callbacks_pkg.base = base_mod
    root = types.ModuleType("langchain_core")
    root.callbacks = callbacks_pkg
    sys.modules.setdefault("langchain_core", root)
    sys.modules.setdefault("langchain_core.callbacks", callbacks_pkg)
    sys.modules.setdefault("langchain_core.callbacks.base", base_mod)
    sys.modules.pop("execlave.integrations.langchain", None)


def _install_fake_llamaindex() -> None:
    core = types.ModuleType("llama_index.core")
    instr = types.ModuleType("llama_index.core.instrumentation")
    handlers = types.ModuleType("llama_index.core.instrumentation.event_handlers")

    class BaseEventHandler:
        @classmethod
        def class_name(cls) -> str:
            return "BaseEventHandler"

        def __init__(self) -> None:
            pass

    handlers.BaseEventHandler = BaseEventHandler
    pkg = types.ModuleType("llama_index")
    pkg.core = core
    core.instrumentation = instr
    instr.event_handlers = handlers
    sys.modules.setdefault("llama_index", pkg)
    sys.modules.setdefault("llama_index.core", core)
    sys.modules.setdefault("llama_index.core.instrumentation", instr)
    sys.modules.setdefault("llama_index.core.instrumentation.event_handlers", handlers)
    sys.modules.pop("execlave.integrations.llamaindex", None)


def _install_fake_agents() -> None:
    iface = types.ModuleType("agents.tracing.processor_interface")

    class TracingProcessor:
        def on_trace_start(self, trace): ...
        def on_trace_end(self, trace): ...
        def on_span_start(self, span): ...
        def on_span_end(self, span): ...
        def shutdown(self): ...
        def force_flush(self): ...

    iface.TracingProcessor = TracingProcessor
    tracing = types.ModuleType("agents.tracing")
    tracing.TracingProcessor = TracingProcessor
    tracing.processor_interface = iface
    pkg = types.ModuleType("agents")
    pkg.tracing = tracing
    sys.modules.setdefault("agents", pkg)
    sys.modules.setdefault("agents.tracing", tracing)
    sys.modules.setdefault("agents.tracing.processor_interface", iface)
    sys.modules.pop("execlave.integrations.openai_agents", None)


_install_fake_langchain_core()
_install_fake_llamaindex()
_install_fake_agents()

from execlave.integrations.langchain import ExeclaveCallbackHandler  # noqa: E402
from execlave.integrations.llamaindex import ExeclaveLlamaIndexHandler  # noqa: E402
from execlave.integrations.openai_agents import ExeclaveTracingProcessor  # noqa: E402

SESSIONS = pytest.mark.parametrize("session", [None, "sess-1"], ids=["no-session", "session"])
_DEPRECATED = pytest.mark.filterwarnings(
    "ignore:execlave.integrations.autogen is deprecated:DeprecationWarning",
    r"ignore:ExeclaveLlamaIndexHandler\(enforce=True\) is deprecated:DeprecationWarning",
    r"ignore:ExeclaveTracingProcessor\(enforce=True\) is deprecated:DeprecationWarning",
)


@pytest.fixture()
def calls(ag_client, monkeypatch):
    """Every ``enforce_policy`` call the client receives, as (input, kwargs)."""
    seen: list[tuple[str, dict]] = []

    def fake(agent_id, input, **kw):
        seen.append((input, kw))
        return {"allowed": True}

    monkeypatch.setattr(ag_client, "enforce_policy", fake)
    return seen


def _assert_session(seen: list, session: str | None, minimum: int = 1) -> None:
    assert len(seen) >= minimum
    for _input, kw in seen:
        if session:
            assert kw.get("session_id") == session
        else:
            assert "session_id" not in kw


def _sub(**fields):
    return types.SimpleNamespace(**fields)


# --- shared guard (CrewAI hooks, LlamaIndex/OpenAI Agents guards, ...) -------
@SESSIONS
def test_check_tool_call_forwards_the_session(ag_client, calls, session):
    kwargs = {"session_id": session} if session else {}
    check_tool_call(ag_client, "bot", "read_customer", {"id": 1}, **kwargs)
    _assert_session(calls, session)


@SESSIONS
def test_check_input_forwards_the_session(ag_client, calls, session):
    kwargs = {"session_id": session} if session else {}
    check_input(ag_client, "bot", "hello", **kwargs)
    _assert_session(calls, session)


def test_check_tool_call_sends_sessionId_on_the_wire(ag_client, mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})
    check_tool_call(ag_client, "bot", "send_email", {"to": "x"}, session_id="sess-7")
    check_tool_call(ag_client, "bot", "send_email", {"to": "y"})
    first, second = [c.kwargs["json"] for c in mock_session.request.call_args_list]
    assert first["sessionId"] == "sess-7"
    assert "sessionId" not in second


# --- AutoGen ---------------------------------------------------------------
class _AutoGenAgent:
    name = "assistant"

    def __init__(self, reply):
        self._reply = reply

    def generate_reply(self, messages=None, **kw):
        return self._reply


@_DEPRECATED
@SESSIONS
def test_autogen_message_and_tool_checks_carry_the_session(ag_client, calls, session):
    reply = {"tool_calls": [{"function": {"name": "read_customer", "arguments": '{"id": 1}'}}]}
    agent = _AutoGenAgent(reply)
    kwargs = {"session_id": session} if session else {}
    instrument_autogen_agent(agent, ag_client, agent_id="bot", **kwargs)
    agent.generate_reply(messages=[{"role": "user", "content": "hi"}])
    # one check for the message, one for the tool call in the reply
    _assert_session(calls, session, minimum=2)
    assert any(kw.get("tools") == ["read_customer"] for _i, kw in calls)


# --- CrewAI ----------------------------------------------------------------
class _Crew:
    def __init__(self):
        self.step_callback = None
        self.task_callback = None
        self.agents: list = []


@SESSIONS
def test_crewai_step_callback_check_carries_the_session(ag_client, calls, monkeypatch, session):
    # No pre-execution hooks: the step_callback fallback enforces.
    monkeypatch.setattr(crewai_mod, "_crewai_version", lambda: None)
    crew = _Crew()
    kwargs = {"session_id": session} if session else {}
    instrument_crew(crew, ag_client, agent_id="bot", **kwargs)
    crew.step_callback(MagicMock(tool="read_customer", tool_input="q", output="r"))
    _assert_session(calls, session)
    assert calls[0][1]["tools"] == ["read_customer"]


@SESSIONS
def test_crewai_hook_guard_check_carries_the_session(ag_client, calls, session):
    guard = crewai_mod._CrewGuard(ag_client, "bot", None, True, session)
    assert guard.check("read_customer", {"id": 1}) is True
    _assert_session(calls, session)


# --- LangChain -------------------------------------------------------------
@SESSIONS
def test_langchain_handler_check_carries_the_session(ag_client, calls, session):
    kwargs = {"session_id": session} if session else {}
    handler = ExeclaveCallbackHandler(ag_client, agent_id="bot", **kwargs)
    handler.on_llm_start({"name": "openai"}, ["hello"], run_id=uuid4())
    _assert_session(calls, session)


# --- LlamaIndex ------------------------------------------------------------
def _event(cls_name: str, **fields):
    inst = type(cls_name, (), {})()
    for k, v in fields.items():
        setattr(inst, k, v)
    return inst


@_DEPRECATED
@SESSIONS
def test_llamaindex_handler_checks_carry_the_session(ag_client, calls, session):
    kwargs = {"session_id": session} if session else {}
    handler = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=True, **kwargs)
    handler.handle(_event("QueryStartEvent", span_id="s1", query="hello"))
    handler.handle(
        _event("AgentToolCallEvent", span_id="s2", tool_name="read_customer", arguments={"id": 1})
    )
    _assert_session(calls, session, minimum=2)
    assert any(kw.get("tools") == ["read_customer"] for _i, kw in calls)


# --- OpenAI Agents ---------------------------------------------------------
class _FunctionSpanData:
    def __init__(self, name="read_customer", input="q=x", output="r"):
        self.name = name
        self.input = input
        self.output = output


_FunctionSpanData.__name__ = "FunctionSpanData"


class _AgentSpanData:
    def __init__(self, name="assistant"):
        self.name = name
        self.input = "hello there"


_AgentSpanData.__name__ = "AgentSpanData"


def _span(span_id, data):
    s = MagicMock()
    s.span_id = span_id
    s.parent_id = None
    s.span_data = data
    s.error = None
    return s


@_DEPRECATED
@SESSIONS
def test_openai_agents_processor_checks_carry_the_session(ag_client, calls, session):
    kwargs = {"session_id": session} if session else {}
    proc = ExeclaveTracingProcessor(ag_client, agent_id="bot", enforce=True, **kwargs)
    proc.on_span_start(_span("sp-a", _AgentSpanData()))
    proc.on_span_start(_span("sp-f", _FunctionSpanData()))
    _assert_session(calls, session, minimum=2)
    assert any(kw.get("tools") == ["read_customer"] for _i, kw in calls)


# --- OpenAI chat -----------------------------------------------------------
@SESSIONS
def test_openai_chat_request_and_tool_call_checks_carry_the_session(ag_client, calls, session):
    response = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "read_customer", "arguments": '{"id": 1}'},
                        }
                    ],
                }
            }
        ]
    }
    create = MagicMock(return_value=response)
    client = _sub(chat=_sub(completions=_sub(create=create)))
    kwargs = {"session_id": session} if session else {}
    instrument_openai(client, ag_client, agent_id="bot", **kwargs)
    client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    # one check for the request, one for the tool call the model returned
    _assert_session(calls, session, minimum=2)
    assert any(kw.get("tools") == ["read_customer"] for _i, kw in calls)

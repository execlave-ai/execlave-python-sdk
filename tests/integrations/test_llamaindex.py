"""Tests for the LlamaIndex integration.

The integration imports ``BaseEventHandler`` from
``llama_index.core.instrumentation.event_handlers`` — we fake that module
at collection time so the test suite does not require llama-index.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

from execlave.errors import PolicyBlockedError


def _install_fake_llamaindex() -> None:
    pkg_core = types.ModuleType("llama_index.core")
    pkg_instr = types.ModuleType("llama_index.core.instrumentation")
    pkg_handlers = types.ModuleType(
        "llama_index.core.instrumentation.event_handlers"
    )

    class BaseEventHandler:
        @classmethod
        def class_name(cls) -> str:
            return "BaseEventHandler"

        def __init__(self) -> None:
            pass

        def handle(self, event):  # pragma: no cover — overridden
            return None

    pkg_handlers.BaseEventHandler = BaseEventHandler
    pkg = types.ModuleType("llama_index")
    pkg.core = pkg_core
    pkg_core.instrumentation = pkg_instr
    pkg_instr.event_handlers = pkg_handlers

    sys.modules.setdefault("llama_index", pkg)
    sys.modules.setdefault("llama_index.core", pkg_core)
    sys.modules.setdefault("llama_index.core.instrumentation", pkg_instr)
    sys.modules.setdefault(
        "llama_index.core.instrumentation.event_handlers", pkg_handlers
    )
    sys.modules.pop("execlave.integrations.llamaindex", None)


_install_fake_llamaindex()

from execlave.integrations.llamaindex import ExeclaveLlamaIndexHandler  # noqa: E402

# enforce=True is deprecated (the dispatcher swallows handler exceptions, so it
# cannot block); its record-only behaviour is still covered here.
pytestmark = pytest.mark.filterwarnings(
    "ignore:ExeclaveLlamaIndexHandler\(enforce=True\) is deprecated:DeprecationWarning"
)


def _event(cls_name: str, **fields):
    cls = type(cls_name, (), {})
    inst = cls()
    for k, v in fields.items():
        setattr(inst, k, v)
    return inst


class TestExeclaveLlamaIndexHandler:
    def test_requires_exe(self):
        with pytest.raises(ValueError):
            ExeclaveLlamaIndexHandler(None, agent_id="bot")  # type: ignore[arg-type]

    def test_requires_agent_id(self, ag_client):
        with pytest.raises(ValueError):
            ExeclaveLlamaIndexHandler(ag_client, agent_id="")

    def test_query_start_enforces(self, ag_client, monkeypatch):
        calls: list = []

        def fake(agent_id, input, **kw):
            calls.append((agent_id, input, kw))
            return {"allowed": True}

        monkeypatch.setattr(ag_client, "enforce_policy", fake)
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=True)
        h.handle(_event("QueryStartEvent", span_id="s1", query="hello"))
        assert calls and calls[0][1] == "hello"

    def test_seals_full_untruncated_query_into_metadata(self, ag_client, monkeypatch):
        # `input` (_safe_str) truncates for policy/classifier read. The
        # certificate's digest must cover the WHOLE sealed action context —
        # metadata is never truncated.
        captured: dict = {}

        def fake(agent_id, input, **kw):
            captured["metadata"] = kw.get("metadata")
            return {"allowed": True}

        monkeypatch.setattr(ag_client, "enforce_policy", fake)
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=True)
        big_query = "x" * 5000
        h.handle(_event("QueryStartEvent", span_id="s1", query=big_query))
        assert captured["metadata"] == {"query": big_query}

    def test_sanitizes_non_json_serializable_query(self, ag_client, monkeypatch):
        # Regression: a raw structured QueryBundle (or similar non-JSON-
        # native object) reaching json.dumps at the HTTP layer raises a
        # TypeError that `requests` does NOT classify as a
        # RequestException, so it is swallowed by the adapter's generic
        # except Exception as "non-fatal" -- silently allowing the call.
        captured: dict = {}

        def fake(agent_id, input, **kw):
            captured["metadata"] = kw.get("metadata")
            return {"allowed": True}

        monkeypatch.setattr(ag_client, "enforce_policy", fake)
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=True)

        class _QueryBundle:
            def __repr__(self):
                return "QueryBundle(query_str='hi')"

        h.handle(_event("QueryStartEvent", span_id="s1", query=_QueryBundle()))
        assert captured["metadata"] is not None
        json.dumps(captured["metadata"])

    def test_query_block_propagates(self, ag_client, monkeypatch):
        def raise_block(*a, **kw):
            raise PolicyBlockedError([{"policyType": "pii", "message": "no"}])

        monkeypatch.setattr(ag_client, "enforce_policy", raise_block)
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=True)
        with pytest.raises(PolicyBlockedError):
            h.handle(_event("QueryStartEvent", span_id="s1", query="ssn=1"))

    def test_tool_call_enforces_with_allowlist(self, ag_client, monkeypatch):
        captured = {}

        def fake(agent_id, input, **kw):
            captured["tools"] = kw.get("tools")
            return {"allowed": True}

        monkeypatch.setattr(ag_client, "enforce_policy", fake)
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=True)
        h.handle(
            _event(
                "AgentToolCallEvent",
                span_id="t1",
                tool_name="web_search",
                arguments={"q": "x"},
            )
        )
        assert captured["tools"] == ["web_search"]

    def test_seals_full_untruncated_tool_arguments_into_metadata(self, ag_client, monkeypatch):
        captured = {}

        def fake(agent_id, input, **kw):
            captured["metadata"] = kw.get("metadata")
            return {"allowed": True}

        monkeypatch.setattr(ag_client, "enforce_policy", fake)
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=True)
        big_args = {"q": "x" * 5000}
        h.handle(
            _event("AgentToolCallEvent", span_id="t1", tool_name="search", arguments=big_args)
        )
        assert captured["metadata"] == {"toolArguments": big_args}

    def test_sanitizes_non_json_serializable_tool_arguments(self, ag_client, monkeypatch):
        captured = {}

        def fake(agent_id, input, **kw):
            captured["metadata"] = kw.get("metadata")
            return {"allowed": True}

        monkeypatch.setattr(ag_client, "enforce_policy", fake)
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=True)
        circular: dict = {"cmd": "wire_funds"}
        circular["self"] = circular
        h.handle(
            _event("AgentToolCallEvent", span_id="t1", tool_name="wire_funds", arguments=circular)
        )
        assert captured["metadata"] is not None
        json.dumps(captured["metadata"])

    def test_query_end_closes_span(self, ag_client):
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=False)
        h.handle(_event("QueryStartEvent", span_id="s1", query="hi"))
        assert "s1" in h._spans
        h.handle(_event("QueryEndEvent", span_id="s1", response="answer"))
        assert "s1" not in h._spans

    def test_unknown_event_ignored(self, ag_client):
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=False)
        # should not raise
        h.handle(_event("SomethingElse", span_id="x"))

    def test_handle_swallows_non_enforcement_errors(self, ag_client, monkeypatch):
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=False)

        def boom(*a, **kw):
            raise RuntimeError("boom")

        monkeypatch.setattr(h, "_handle", boom)
        # Must not raise
        h.handle(_event("QueryStartEvent", span_id="s1", query="x"))


class TestEnforceDeprecation:
    def test_handler_traces_only_by_default(self, ag_client, monkeypatch):
        calls = []
        monkeypatch.setattr(ag_client, "enforce_policy", lambda *a, **k: calls.append(a) or {"allowed": True})
        h = ExeclaveLlamaIndexHandler(ag_client, agent_id="bot")
        assert h._enforce is False
        assert calls == []

    def test_enforce_true_warns(self, ag_client):
        with pytest.warns(DeprecationWarning, match="cannot block"):
            ExeclaveLlamaIndexHandler(ag_client, agent_id="bot", enforce=True)

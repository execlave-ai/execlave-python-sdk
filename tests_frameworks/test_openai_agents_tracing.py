"""ExeclaveTracingProcessor against the real openai-agents package: the
compatibility evidence the Agents SDK's tracing-listing criteria ask for.

Covered, on every supported SDK line nox runs (oldest and newest):

* trace/span relationships: one Agents SDK run, including a handoff, is one
  Execlave trace whose spans form a single tree;
* the advertised span types: agent, generation, function, handoff, guardrail;
* export failure: the run is unaffected when Execlave rejects or cannot
  receive spans, and the loss is reported by flush();
* flush and shutdown: processor.force_flush() / shutdown() send queued
  spans, and a process that exits without calling either still sends them;
* sensitive-data controls: the SDK's trace_include_sensitive_data=False keeps
  model and tool data out of the spans, and the client's privacy scrubbing
  removes personal data from what is sent.

The model is a stand-in written against the SDK's own Model interface. Like
the SDK's model classes, it opens a generation span and records data only
when tracing.include_data() allows it. No OpenAI API is called.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("agents.tool_guardrails")

from agents import (  # noqa: E402
    Agent,
    GuardrailFunctionOutput,
    RunConfig,
    Runner,
    function_tool,
    input_guardrail,
    set_trace_processors,
)
from agents.items import ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from agents.tracing import generation_span  # noqa: E402
from agents.usage import Usage  # noqa: E402
from openai.types.responses import (  # noqa: E402
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

import execlave.client as client_module  # noqa: E402
from execlave.integrations.openai_agents import ExeclaveTracingProcessor  # noqa: E402

from .conftest import make_client  # noqa: E402

SDK_DIR = Path(__file__).resolve().parents[1]


@function_tool
def issue_refund(order_id: str) -> str:
    """Issue a refund for an order."""
    return f"refunded {order_id}"


def _message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg_1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


def _call(name: str, arguments: dict[str, Any]) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(
        id=f"fc_{name}", call_id=f"call_{name}", type="function_call", name=name,
        arguments=json.dumps(arguments),
    )


class ScriptedModel(Model):
    """Answers from a script of outputs, one per model call, and traces each
    call the way the SDK's own models do."""

    def __init__(self, script: list) -> None:
        self.script = list(script)

    async def get_response(self, system_instructions, input, model_settings, tools,  # noqa: A002, ANN001
                           output_schema, handoffs, tracing, **kwargs):  # noqa: ANN001, ANN003
        output = [self.script.pop(0)]
        with generation_span(model="scripted-model", disabled=tracing.is_disabled()) as span:
            if tracing.include_data():
                span.span_data.input = input if isinstance(input, list) else [{"role": "user", "content": input}]
                span.span_data.output = [item.model_dump() for item in output]
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):  # noqa: ANN002, ANN003
        raise NotImplementedError


@input_guardrail
async def allow_everything(context, agent, agent_input) -> GuardrailFunctionOutput:  # noqa: ANN001
    return GuardrailFunctionOutput(output_info="ok", tripwire_triggered=False)


def _agents() -> Agent:
    """A triage agent with an input guardrail hands off to a support agent,
    which calls a tool and answers."""
    support = Agent(
        name="support",
        instructions="Refund orders.",
        tools=[issue_refund],
        model=ScriptedModel([_call("issue_refund", {"order_id": "A-1"}), _message("done")]),
    )
    return Agent(
        name="triage",
        instructions="Route refunds to support.",
        handoffs=[support],
        input_guardrails=[allow_everything],
        model=ScriptedModel([_call("transfer_to_support", {})]),
    )


@pytest.fixture(autouse=True)
def _no_processors():
    set_trace_processors([])
    yield
    set_trace_processors([])


def _run(text: str = "Refund order A-1", **run_config: Any):
    config = RunConfig(**run_config) if run_config else None
    return Runner.run_sync(_agents(), text, run_config=config)


def _meta(span: dict) -> dict:
    return span.get("metadata") or {}


def test_one_run_is_one_trace_with_a_single_tree(exe, policy_server):
    set_trace_processors([ExeclaveTracingProcessor(exe, agent_id="bot")])

    assert _run().final_output == "done"

    spans = policy_server.sent_spans()
    assert len({s["traceId"] for s in spans}) == 1, "the run was split across several traces"
    ids = {_meta(s)["spanId"] for s in spans}
    roots = [s for s in spans if not _meta(s).get("parentSpanId")]
    assert len(roots) == 1, [(_meta(s)["spanKind"], _meta(s)["spanName"]) for s in roots]
    for span in spans:
        parent = _meta(span).get("parentSpanId")
        assert parent is None or parent in ids, f"{_meta(span)['spanName']} has a parent that was never sent"


def test_every_advertised_span_type_is_recorded(exe, policy_server):
    set_trace_processors([ExeclaveTracingProcessor(exe, agent_id="bot")])
    _run()

    by_kind: dict[str, list[str]] = {}
    for span in policy_server.sent_spans():
        by_kind.setdefault(_meta(span)["spanKind"], []).append(_meta(span)["spanName"])
    assert {"agent", "llm", "tool", "handoff", "guardrail"} <= set(by_kind), by_kind
    assert {"triage", "support"} <= set(by_kind["agent"])
    assert "issue_refund" in by_kind["tool"]
    assert "allow_everything" in by_kind["guardrail"]
    llm = [s for s in policy_server.sent_spans() if _meta(s)["spanKind"] == "llm"]
    assert all(s.get("modelName") == "scripted-model" for s in llm)


def test_tool_spans_carry_the_call_and_its_result(exe, policy_server):
    set_trace_processors([ExeclaveTracingProcessor(exe, agent_id="bot")])
    _run()

    (tool,) = [s for s in policy_server.sent_spans() if _meta(s)["spanKind"] == "tool"]
    assert "A-1" in str(tool.get("input"))
    assert "refunded A-1" in str(tool.get("output"))
    assert tool.get("status") == "success"


@pytest.mark.parametrize("failure", ["http_503", "unreachable"])
def test_an_export_failure_does_not_affect_the_run(policy_server, monkeypatch, failure):
    import requests

    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)  # skip retry backoff
    handle = policy_server.handle

    def failing(method: str, url: str, **kwargs: Any):
        if "/traces/ingest" in url:
            if failure == "unreachable":
                raise requests.ConnectionError("collector down (test)")
            from tests.helpers import make_mock_response

            return make_mock_response(503, {"error": {"message": "unavailable"}})
        return handle(method, url, **kwargs)

    session = MagicMock()
    session.headers = MagicMock()
    session.request.side_effect = failing
    with patch("execlave.client.requests.Session", return_value=session):
        exe = make_client(async_mode=True, flush_interval_seconds=3600)
    processor = ExeclaveTracingProcessor(exe, agent_id="bot")
    set_trace_processors([processor])
    try:
        assert _run().final_output == "done"
        result = exe.flush()
        assert result["sent"] == 0
        assert result["undelivered"] > 0
        processor.force_flush()  # must not raise either
    finally:
        exe.shutdown()


def test_spans_wait_for_force_flush_and_shutdown(policy_server):
    exe = make_client(async_mode=True, flush_interval_seconds=3600)
    processor = ExeclaveTracingProcessor(exe, agent_id="bot")
    set_trace_processors([processor])
    try:
        _run()
        assert policy_server.sent_spans() == [], "spans were sent before a flush"
        processor.force_flush()
        after_flush = len(policy_server.sent_spans())
        assert after_flush > 0

        _run()
        processor.shutdown()
        assert len(policy_server.sent_spans()) > after_flush
    finally:
        exe.shutdown()


class _Collector(BaseHTTPRequestHandler):
    received: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if self.path.endswith("/traces/ingest"):
            _Collector.received.extend(body.get("traces", []))
        if self.path.endswith("/agents"):
            payload = {"data": {"id": "agt_1", "agentId": body.get("agentId"), "status": "active"}}
        else:
            payload = {"allowed": True}
        data = json.dumps(payload).encode()
        self.send_response(201 if self.path.endswith("/agents") else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


def test_spans_are_sent_when_the_process_exits_without_a_flush(tmp_path):
    """A real process with a real HTTP endpoint: the script registers the
    processor, runs the agent and exits without flush() or shutdown()."""
    _Collector.received = []
    server = HTTPServer(("127.0.0.1", 0), _Collector)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    script = tmp_path / "exit_without_flush.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(SDK_DIR)!r})
        from agents import Runner, set_trace_processors
        from execlave import Execlave
        from execlave.integrations.openai_agents import ExeclaveTracingProcessor
        from tests_frameworks.test_openai_agents_tracing import _agents

        exe = Execlave(api_key="exe_test_key_0123456789", base_url="http://127.0.0.1:{server.server_port}",
                       flush_interval_seconds=3600, enable_control_channel=False,
                       report_bypasses_to_platform=False)
        set_trace_processors([ExeclaveTracingProcessor(exe, agent_id="bot")])
        print(Runner.run_sync(_agents(), "Refund order A-1").final_output)
        # no flush(), no shutdown()
    """), encoding="utf-8")
    try:
        result = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, timeout=120,
            cwd=str(SDK_DIR),
        )
    finally:
        server.shutdown()
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("done")
    kinds = {(s.get("metadata") or {}).get("spanKind") for s in _Collector.received}
    assert {"agent", "llm", "tool"} <= kinds, kinds


def test_trace_include_sensitive_data_false_keeps_data_out(exe, policy_server):
    set_trace_processors([ExeclaveTracingProcessor(exe, agent_id="bot")])
    _run(trace_include_sensitive_data=False)

    spans = policy_server.sent_spans()
    for span in spans:
        if _meta(span)["spanKind"] in ("llm", "tool"):
            assert not span.get("input") and not span.get("output"), _meta(span)["spanName"]
    assert "A-1" not in json.dumps([s.get("input") for s in spans] + [s.get("output") for s in spans])


def test_privacy_scrubbing_removes_personal_data_from_spans(policy_server):
    exe = make_client(privacy={"enabled": True})
    set_trace_processors([ExeclaveTracingProcessor(exe, agent_id="bot")])
    try:
        _run("Refund order A-1 for jane.doe@example.com")
    finally:
        exe.shutdown()

    sent = json.dumps(policy_server.sent_spans())
    assert "jane.doe@example.com" not in sent
    assert "[EMAIL_REDACTED]" in sent

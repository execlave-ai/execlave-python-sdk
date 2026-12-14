"""
Trace delivery: where spans are sent from, how long shutdown may take, the
exit hook, Retry-After, the OTLP exporter's headers and the User-Agent.
"""

from __future__ import annotations

import threading
import time
import weakref
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import MagicMock, patch

import pytest
import requests

import execlave.client as client_module
import execlave.otel as otel_module
from execlave.client import Execlave, _retry_after_seconds, _sdk_version, _shutdown_at_exit

from tests.helpers import make_mock_response


def _client(**kwargs) -> Execlave:
    options = dict(
        api_key="exe_test_key_0123456789",
        base_url="http://mock-server:4000",
        enable_control_channel=False,
        enable_injection_scan=False,
        report_bypasses_to_platform=False,
    )
    options.update(kwargs)
    return Execlave(**options)


def _ingest_calls(mock_session: MagicMock) -> list:
    return [c for c in mock_session.request.call_args_list if "/traces/ingest" in str(c)]


class TestFullBatchIsSentInTheBackground:
    def test_the_thread_that_fills_the_batch_does_not_send_it(self, mock_session):
        sent_from: list[str] = []
        sent = threading.Event()

        def record(*args, **kwargs):
            sent_from.append(threading.current_thread().name)
            sent.set()
            return make_mock_response(200, {})

        mock_session.request.side_effect = record
        exe = _client(async_mode=True, batch_size=2, flush_interval_seconds=3600)
        try:
            exe._buffer_trace({"traceId": "tr_1"})
            exe._buffer_trace({"traceId": "tr_2"})
            assert sent.wait(5), "a full batch was never sent"
            assert sent_from == ["Execlave-flush"]
        finally:
            exe.shutdown()

    def test_recording_a_span_does_not_wait_for_a_slow_api(self, mock_session):
        release = threading.Event()

        def slow(*args, **kwargs):
            release.wait(5)
            return make_mock_response(200, {})

        mock_session.request.side_effect = slow
        exe = _client(async_mode=True, batch_size=1, flush_interval_seconds=3600)
        try:
            started = time.monotonic()
            exe._buffer_trace({"traceId": "tr_1"})
            assert time.monotonic() - started < 1.0
        finally:
            release.set()
            exe.shutdown()

    def test_sync_mode_still_sends_in_the_calling_thread(self, mock_session):
        exe = _client(async_mode=False)
        exe._buffer_trace({"traceId": "tr_1"})
        assert len(_ingest_calls(mock_session)) == 1

    def test_a_full_buffer_drops_the_oldest_trace_and_says_so(self, mock_session, monkeypatch, caplog):
        monkeypatch.setattr(client_module, "_BUFFER_MAX_TRACES", 2)
        exe = _client(async_mode=True, batch_size=100, flush_interval_seconds=3600)
        try:
            with caplog.at_level("WARNING", logger="Execlave"):
                for n in range(3):
                    exe._buffer_trace({"traceId": f"tr_{n}"})
            assert [t["traceId"] for t in exe._buffer] == ["tr_1", "tr_2"]
            assert "dropped the oldest trace" in caplog.text
        finally:
            exe.shutdown()


class TestShutdownIsBounded:
    def test_an_unreachable_api_does_not_hold_up_shutdown(self, mock_session):
        timeouts: list[float] = []

        def unreachable(*args, **kwargs):
            timeouts.append(kwargs["timeout"])
            raise requests.ConnectionError("connection refused")

        mock_session.request.side_effect = unreachable
        exe = _client(async_mode=True, flush_interval_seconds=3600, shutdown_timeout_seconds=0.5)
        exe._buffer_trace({"traceId": "tr_1"})

        started = time.monotonic()
        exe.shutdown()
        assert time.monotonic() - started < 2.0
        # The 1-second backoff does not fit in 0.5 s: one attempt, then give up.
        assert len(timeouts) == 1
        assert timeouts[0] <= 0.5

    def test_requests_are_shortened_to_fit_the_time_left(self, mock_session):
        exe = _client(async_mode=False)
        exe._buffer.append({"traceId": "tr_1"})
        exe.flush(timeout=2.0)
        (call,) = _ingest_calls(mock_session)
        assert call.kwargs["timeout"] <= 2.0

    def test_batches_past_the_deadline_count_as_undelivered(self, mock_session):
        exe = _client(async_mode=False, batch_size=1)
        exe._buffer.extend([{"traceId": "tr_1"}, {"traceId": "tr_2"}])
        result = exe.flush(timeout=0)
        assert result == {"sent": 0, "rejected": [], "undelivered": 2}
        assert _ingest_calls(mock_session) == []

    def test_shutdown_does_not_wait_out_the_status_poll_interval(self, mock_session):
        exe = _client(async_mode=True, enable_control_channel=True)
        started = time.monotonic()
        exe.shutdown()
        # The poll thread sleeps 15 s between polls; shutdown wakes it.
        assert time.monotonic() - started < 2.0
        assert not exe._poll_thread.is_alive()

    def test_a_second_shutdown_does_nothing(self, mock_session):
        exe = _client(async_mode=True, flush_interval_seconds=3600)
        exe.shutdown()
        mock_session.request.reset_mock()
        exe.shutdown()
        assert mock_session.request.call_count == 0

    def test_a_span_recorded_after_shutdown_is_sent_at_once(self, mock_session):
        exe = _client(async_mode=True, flush_interval_seconds=3600)
        exe.shutdown()
        exe._buffer_trace({"traceId": "tr_late"})
        assert len(_ingest_calls(mock_session)) == 1


class TestExitHook:
    def test_the_client_registers_an_exit_hook_holding_a_weak_reference(self, mock_session):
        with patch.object(client_module.atexit, "register") as register:
            exe = _client(async_mode=False)
        hook, ref = register.call_args.args
        assert hook is _shutdown_at_exit
        assert isinstance(ref, weakref.ReferenceType) and ref() is exe

    def test_the_exit_hook_sends_what_is_queued(self, mock_session):
        exe = _client(async_mode=True, flush_interval_seconds=3600)
        exe._buffer.append({"traceId": "tr_queued"})
        _shutdown_at_exit(weakref.ref(exe))
        (call,) = _ingest_calls(mock_session)
        assert call.kwargs["json"]["traces"][0]["traceId"] == "tr_queued"

    def test_the_exit_hook_ignores_a_collected_client(self):
        class Gone:
            pass

        obj = Gone()
        ref = weakref.ref(obj)
        del obj
        _shutdown_at_exit(ref)  # must not raise


class TestRetryAfter:
    def test_delta_seconds(self):
        assert _retry_after_seconds("7") == 7.0

    def test_http_date(self):
        when = datetime.now(timezone.utc) + timedelta(seconds=20)
        assert 15.0 <= _retry_after_seconds(format_datetime(when, usegmt=True)) <= 20.0

    @pytest.mark.parametrize("value", [None, "", "soon", 5])
    def test_unreadable_values_are_ignored(self, value):
        assert _retry_after_seconds(value) is None

    def _rate_limited(self, retry_after: str) -> MagicMock:
        resp = make_mock_response(429, {"error": {"message": "slow down"}})
        resp.headers = {"Retry-After": retry_after}
        return resp

    def test_a_429_waits_as_long_as_retry_after_asks(self, mock_session):
        mock_session.request.side_effect = [self._rate_limited("7"), make_mock_response(200, {})]
        exe = _client(async_mode=False)
        with patch.object(client_module.time, "sleep") as sleep:
            exe._buffer_trace({"traceId": "tr_1"})
        sleep.assert_called_once_with(7.0)
        assert len(_ingest_calls(mock_session)) == 2

    def test_retry_after_is_capped(self, mock_session):
        mock_session.request.side_effect = [self._rate_limited("600"), make_mock_response(200, {})]
        exe = _client(async_mode=False)
        with patch.object(client_module.time, "sleep") as sleep:
            exe._buffer_trace({"traceId": "tr_1"})
        sleep.assert_called_once_with(client_module._MAX_RETRY_AFTER_SECONDS)

    def test_without_retry_after_the_backoff_is_unchanged(self, mock_session):
        mock_session.request.side_effect = [
            make_mock_response(503, {}),
            make_mock_response(503, {}),
            make_mock_response(200, {}),
        ]
        exe = _client(async_mode=False)
        with patch.object(client_module.time, "sleep") as sleep:
            exe._buffer_trace({"traceId": "tr_1"})
        assert [c.args[0] for c in sleep.call_args_list] == [1.0, 2.0]


class TestOtlpExport:
    def test_the_client_passes_only_the_given_headers(self, mock_session):
        with patch("execlave.otel.OTelExporter") as exporter:
            _client(
                async_mode=False,
                mode="otlp",
                otlp_endpoint="https://collector.example.com",
                otlp_headers={"Authorization": "Bearer collector-token"},
            )
        kwargs = exporter.call_args.kwargs
        assert kwargs["headers"] == {"Authorization": "Bearer collector-token"}
        assert "api_key" not in kwargs

    def test_the_exporter_never_sends_the_execlave_api_key(self, monkeypatch):
        span_exporter = MagicMock()
        resource = MagicMock()
        monkeypatch.setattr(otel_module, "_Resource", resource)
        monkeypatch.setattr(otel_module, "_OTLPSpanExporter", span_exporter)
        monkeypatch.setattr(otel_module, "_TracerProvider", MagicMock())
        monkeypatch.setattr(otel_module, "_BatchSpanProcessor", MagicMock())
        monkeypatch.setattr(otel_module, "_SpanKind", MagicMock())

        otel_module.OTelExporter(endpoint="https://collector.example.com/")

        assert span_exporter.call_args.kwargs == {
            "endpoint": "https://collector.example.com/v1/traces",
            "headers": {},
        }
        # No part of the key in the resource either.
        assert resource.create.call_args.args[0] == {"service.name": "Execlave-sdk"}


def test_user_agent_names_the_installed_sdk_version(mock_session):
    _client(async_mode=False)
    headers = mock_session.headers.update.call_args.args[0]
    assert headers["User-Agent"] == f"execlave-python-sdk/{_sdk_version()}"

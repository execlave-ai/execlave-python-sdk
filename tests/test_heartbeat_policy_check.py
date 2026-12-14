"""
The heartbeat reports when the server last returned a policy decision for
each agent (lastPolicyCheckAt), so the dashboard shows whether enforcement is
actually running, not only that the process is alive. It was always null.
"""

from __future__ import annotations

import types
from datetime import datetime
from unittest.mock import MagicMock, patch

from execlave.client import Execlave

from tests.helpers import make_mock_response


def _client(status: int = 200, body: dict | None = None):
    session = MagicMock()
    session.headers = MagicMock()
    session.request.return_value = make_mock_response(status, body or {"allowed": True})
    with patch("execlave.client.requests.Session", return_value=session):
        exe = Execlave(
            api_key="exe_test_key_0123456789",
            base_url="http://mock-server:4000",
            async_mode=False,
            enable_control_channel=False,
            enable_injection_scan=False,
            report_bypasses_to_platform=False,
        )
    exe._agents["bot"] = types.SimpleNamespace(id="00000000-0000-0000-0000-000000000001")
    return exe, session


def _heartbeat_body(session) -> dict:
    [call] = [c for c in session.post.call_args_list if "/heartbeat" in c.args[0]]
    return call.kwargs["json"]


def test_heartbeat_is_null_before_any_check():
    exe, session = _client()
    exe._send_heartbeats()
    assert _heartbeat_body(session) == {"lastPolicyCheckAt": None}


def test_heartbeat_reports_the_last_server_decision():
    exe, session = _client()
    exe.enforce_policy("bot", "hello")
    exe._send_heartbeats()
    sent = _heartbeat_body(session)["lastPolicyCheckAt"]
    assert sent.endswith("Z")
    datetime.fromisoformat(sent.replace("Z", "+00:00"))


def test_a_block_counts_as_a_decision():
    body = {"allowed": False, "violations": [{"policyName": "P", "message": "no", "enforcementMode": "block"}]}
    exe, session = _client(403, body)
    try:
        exe.enforce_policy("bot", "hello")
    except Exception:
        pass
    exe._send_heartbeats()
    assert _heartbeat_body(session)["lastPolicyCheckAt"] is not None


def test_a_fail_open_outage_is_not_a_decision():
    exe, session = _client()
    session.request.side_effect = __import__("requests").ConnectionError("down")
    exe.enforce_policy("bot", "hello")  # fail_open: allowed without a decision
    exe._send_heartbeats()
    assert _heartbeat_body(session)["lastPolicyCheckAt"] is None

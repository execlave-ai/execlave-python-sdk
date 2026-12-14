"""
enforcement_on_outage="fail_closed" refuses a call that could not be checked,
not only when Execlave is unreachable: a 400, 401, non-decision 403 or 404
from the enforcement endpoint, or any unexpected error in an integration's
check, must not let the call run. fail_open keeps the previous behaviour.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from execlave.client import Execlave
from execlave.errors import (
    EnforcementAuthError,
    EnforcementCheckFailedError,
    EnforcementHaltError,
    ExeclaveAuthError,
    ExeclaveError,
)
from execlave.integrations._tool_guard import REFUSAL_PREFIX, check_input, check_tool_call

from tests.helpers import make_mock_response


def _client(mode: str, response) -> Execlave:
    session = MagicMock()
    session.headers = MagicMock()
    session.request.return_value = response
    with patch("execlave.client.requests.Session", return_value=session):
        return Execlave(
            api_key="exe_test_key_0123456789",
            base_url="http://mock-server:4000",
            async_mode=False,
            enable_control_channel=False,
            enable_injection_scan=False,
            report_bypasses_to_platform=False,
            enforcement_on_outage=mode,
        )


def _error(status: int, body: dict | None = None):
    return make_mock_response(status, body or {"error": {"message": "nope"}})


@pytest.mark.parametrize("status", [400, 404, 409, 422])
def test_fail_closed_refuses_on_an_error_that_is_not_a_decision(status):
    exe = _client("fail_closed", _error(status))
    with pytest.raises(EnforcementCheckFailedError) as caught:
        exe.enforce_policy("support-bot", "hello")
    assert isinstance(caught.value, EnforcementHaltError)
    assert caught.value.status_code == status


@pytest.mark.parametrize(
    "status, body",
    [(401, {"error": {"message": "bad key"}}), (403, {"allowed": True})],
)
def test_fail_closed_auth_errors_refuse_and_stay_auth_errors(status, body):
    exe = _client("fail_closed", _error(status, body))
    with pytest.raises(EnforcementAuthError) as caught:
        exe.enforce_policy("support-bot", "hello")
    assert isinstance(caught.value, EnforcementHaltError)
    assert isinstance(caught.value, ExeclaveAuthError)


def test_a_policy_block_is_still_a_policy_block():
    body = {"allowed": False, "violations": [{"policyName": "P", "message": "no", "enforcementMode": "block"}]}
    exe = _client("fail_closed", _error(403, body))
    with pytest.raises(EnforcementHaltError) as caught:
        exe.enforce_policy("support-bot", "hello")
    assert not isinstance(caught.value, EnforcementCheckFailedError)


@pytest.mark.parametrize("status", [400, 404])
def test_fail_open_keeps_the_plain_error(status):
    exe = _client("fail_open", _error(status))
    with pytest.raises(ExeclaveError) as caught:
        exe.enforce_policy("support-bot", "hello")
    assert not isinstance(caught.value, EnforcementHaltError)


def test_fail_open_keeps_the_plain_auth_error():
    exe = _client("fail_open", _error(401))
    with pytest.raises(ExeclaveAuthError) as caught:
        exe.enforce_policy("support-bot", "hello")
    assert not isinstance(caught.value, EnforcementHaltError)


@pytest.mark.parametrize("status", [400, 401, 404])
def test_tool_guard_refuses_under_fail_closed(status):
    exe = _client("fail_closed", _error(status))
    decision = check_tool_call(exe, "support-bot", "issue_refund", {"order_id": "A-1001"})
    assert decision.allowed is False
    assert decision.message.startswith(REFUSAL_PREFIX)


@pytest.mark.parametrize("status", [400, 401, 404])
def test_tool_guard_lets_the_call_run_under_fail_open(status):
    exe = _client("fail_open", _error(status))
    assert check_tool_call(exe, "support-bot", "issue_refund", {"order_id": "A-1001"}).allowed is True


@pytest.mark.parametrize("mode, allowed", [("fail_closed", False), ("fail_open", True)])
def test_an_unexpected_error_in_the_check_follows_the_setting(mode, allowed):
    exe = MagicMock()
    exe.enforcement_on_outage = mode
    exe.enforce_policy.side_effect = RuntimeError("bug")
    assert check_tool_call(exe, "support-bot", "issue_refund", {}).allowed is allowed
    assert check_input(exe, "support-bot", "hello").allowed is allowed

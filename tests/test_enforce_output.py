"""enforce_output(): the output check before a response is returned (hardening W4).

Same outage semantics as enforce_policy(); never cached.
"""

import pytest
import requests

from execlave.client import Execlave
from execlave.errors import EnforcementUnavailableError, ExeclaveError, PolicyBlockedError

from tests.helpers import make_mock_response


def _client(**overrides) -> Execlave:
    kwargs = dict(
        api_key="exe_test_key_0123456789",
        base_url="http://mock-server:4000",
        environment="production",
        async_mode=False,
        enable_control_channel=False,
        enable_injection_scan=False,
        debug=False,
    )
    kwargs.update(overrides)
    return Execlave(**kwargs)


def test_posts_to_enforce_output_and_returns_the_allow(mock_session):
    mock_session.request.return_value = make_mock_response(
        200, {"allowed": True, "decisionId": "d-1", "violations": []}
    )
    result = _client().enforce_output(
        "agent-1",
        "Your parcel arrives Tuesday.",
        tool_calls=[{"name": "send_email", "arguments": {"to": "a@b.c"}}],
    )
    assert result["allowed"] is True and result["decisionId"] == "d-1"
    method, url = mock_session.request.call_args.args[:2]
    body = mock_session.request.call_args.kwargs["json"]
    assert method == "POST" and url.endswith("/policies/enforce-output")
    assert body["output"] == "Your parcel arrives Tuesday."
    assert body["toolCalls"] == [{"name": "send_email", "arguments": {"to": "a@b.c"}}]


def test_blocked_output_raises(mock_session):
    mock_session.request.return_value = make_mock_response(
        403,
        {
            "allowed": False,
            "violations": [
                {
                    "policyType": "output_classifier",
                    "message": "Output leaked the prompt canary (raw form)",
                    "enforcementMode": "block",
                }
            ],
        },
    )
    with pytest.raises(PolicyBlockedError):
        _client().enforce_output("a", "x")


def test_never_cached(mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True, "violations": []})
    c = _client()
    c.enforce_output("a", "same")
    c.enforce_output("a", "same")
    enforce_calls = [
        call for call in mock_session.request.call_args_list if str(call.args[1]).endswith("/enforce-output")
    ]
    assert len(enforce_calls) == 2


def test_fail_closed_network_failure_raises(mock_session):
    mock_session.request.side_effect = requests.ConnectionError("reset")
    with pytest.raises(EnforcementUnavailableError):
        _client(enforcement_on_outage="fail_closed").enforce_output("a", "x")


def test_fail_closed_5xx_raises(mock_session):
    mock_session.request.return_value = make_mock_response(503, {})
    with pytest.raises(EnforcementUnavailableError):
        _client(enforcement_on_outage="fail_closed").enforce_output("a", "x")


def test_fail_open_outage_is_marked_never_a_plain_allow(mock_session):
    mock_session.request.side_effect = requests.ConnectionError("reset")
    result = _client(enforcement_on_outage="fail_open").enforce_output("a", "x")
    assert result == {"allowed": True, "source": "fail_open_network_error"}


def test_a_400_raises_it_does_not_allow(mock_session):
    mock_session.request.return_value = make_mock_response(400, {"error": {"message": "bad"}})
    with pytest.raises(ExeclaveError):
        _client().enforce_output("a", "x")

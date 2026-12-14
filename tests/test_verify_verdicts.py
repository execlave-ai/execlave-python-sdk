"""verify_verdicts (hardening W1): framework integrations verify each allow's
verdict token with the action about to run before running it."""

import pytest
import requests

from execlave.client import Execlave
from execlave.errors import EnforcementCheckFailedError, VerdictRejectedError
from execlave.integrations._action_binding import enforce_policy_bound, seal_metadata_entry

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


def _call(exe: Execlave) -> dict:
    return enforce_policy_bound(
        exe,
        "agent-1",
        "send the invoice",
        tools=["send_email"],
        metadata=seal_metadata_entry("toolArguments", {"to": "bob@example.com"}),
    )


def _urls(mock_session) -> list[str]:
    return [c.args[1] for c in mock_session.request.call_args_list]


ALLOW_WITH_TOKEN = {"allowed": True, "verdictToken": "tok.sig"}


def test_verifies_the_token_with_the_same_action_before_returning(mock_session):
    mock_session.request.side_effect = [
        make_mock_response(200, ALLOW_WITH_TOKEN),
        make_mock_response(200, {"data": {"valid": True, "decisionId": "d"}}),
    ]
    assert _call(_client(verify_verdicts=True))["allowed"] is True
    assert _urls(mock_session)[1].endswith("/policies/verdicts/verify")
    body = mock_session.request.call_args_list[1].kwargs["json"]
    assert body["token"] == "tok.sig"
    assert body["agentId"] == "agent-1"
    assert body["input"] == "send the invoice"
    assert body["tools"] == ["send_email"]
    assert body["metadata"] == {"toolArguments": {"to": "bob@example.com"}}


def test_refused_token_raises_verdict_rejected(mock_session):
    mock_session.request.side_effect = [
        make_mock_response(200, ALLOW_WITH_TOKEN),
        make_mock_response(200, {"data": {"valid": False, "reason": "replayed"}}),
    ]
    with pytest.raises(VerdictRejectedError) as exc:
        _call(_client(verify_verdicts=True))
    assert exc.value.reason == "replayed"


def test_never_caches_an_allow(mock_session):
    def respond(method, url, **_kwargs):
        if url.endswith("/verify"):
            return make_mock_response(200, {"data": {"valid": True}})
        return make_mock_response(200, ALLOW_WITH_TOKEN)

    mock_session.request.side_effect = respond
    exe = _client(verify_verdicts=True)
    _call(exe)
    _call(exe)
    assert len([u for u in _urls(mock_session) if u.endswith("/policies/enforce")]) == 2


def test_allow_without_token_is_refused_under_fail_closed(mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})
    with pytest.raises(EnforcementCheckFailedError):
        _call(_client(verify_verdicts=True, enforcement_on_outage="fail_closed"))


def test_allow_without_token_under_fail_open_is_reported_as_bypass(mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})
    events: list[dict] = []
    result = _call(
        _client(
            verify_verdicts=True,
            enforcement_on_outage="fail_open",
            on_enforcement_bypassed=events.append,
        )
    )
    assert result == {"allowed": True, "source": "fail_open_verdict_check"}
    assert len(_urls(mock_session)) == 1
    assert events[0]["reason"] == "server_error"
    assert events[0]["source"] == "fail_open_verdict_check"


def test_verification_that_cannot_run_is_refused_under_fail_closed(mock_session):
    mock_session.request.side_effect = [
        make_mock_response(200, ALLOW_WITH_TOKEN),
        make_mock_response(503, {"error": {"message": "unavailable"}}),
    ]
    with pytest.raises(EnforcementCheckFailedError) as exc:
        _call(_client(verify_verdicts=True, enforcement_on_outage="fail_closed"))
    assert exc.value.status_code == 503


def test_verification_that_cannot_run_under_fail_open_is_reported_not_silent(mock_session):
    mock_session.request.side_effect = [
        make_mock_response(200, ALLOW_WITH_TOKEN),
        requests.ConnectionError("reset"),
    ]
    events: list[dict] = []
    result = _call(
        _client(
            verify_verdicts=True,
            enforcement_on_outage="fail_open",
            on_enforcement_bypassed=events.append,
        )
    )
    assert result == {"allowed": True, "source": "fail_open_verdict_check"}
    assert events[0]["reason"] == "network_error"
    assert events[0]["source"] == "fail_open_verdict_check"


def test_fail_open_outage_allow_is_not_verified(mock_session):
    mock_session.request.side_effect = requests.ConnectionError("reset")
    result = _call(_client(verify_verdicts=True, enforcement_on_outage="fail_open"))
    assert result["allowed"] is True and result["source"] == "fail_open_network_error"
    assert all(not u.endswith("/verify") for u in _urls(mock_session))


def test_off_by_default_no_verification_and_allows_cached(mock_session):
    mock_session.request.return_value = make_mock_response(200, ALLOW_WITH_TOKEN)
    exe = _client()
    _call(exe)
    _call(exe)
    assert len(_urls(mock_session)) == 1

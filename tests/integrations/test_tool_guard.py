"""Tests for the shared single-tool-call check (_tool_guard.check_tool_call)."""

from __future__ import annotations

import logging

import requests

from execlave.integrations._tool_guard import REFUSAL_PREFIX, check_tool_call
from tests.helpers import make_mock_response

BLOCK = {
    "allowed": False,
    "violations": [
        {
            "policyId": "p1",
            "policyName": "No refunds",
            "policyType": "tool_restriction",
            "message": "Refunds need a human",
            "enforcementMode": "block",
        }
    ],
}
WARN = {
    "allowed": True,
    "warnings": [{"policyName": "Watch refunds", "message": "Refund tool used", "enforcementMode": "warn"}],
}


def _payload(mock_session) -> dict:
    return mock_session.request.call_args.kwargs["json"]


def test_allowed_call_sends_tool_name_and_sealed_input(ag_client, mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})

    decision = check_tool_call(ag_client, "bot", "issue_refund", {"order_id": "A-1"}, user_id="u-1")

    assert decision.allowed and decision.message is None and decision.warnings == []
    payload = _payload(mock_session)
    assert payload["tools"] == ["issue_refund"]
    assert payload["metadata"] == {"toolInput": {"order_id": "A-1"}}
    assert payload["userId"] == "u-1"


def test_empty_input_falls_back_to_the_tool_name(ag_client, mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})

    check_tool_call(ag_client, "bot", "list_orders", None)

    assert _payload(mock_session)["input"] == "tool:list_orders"


def test_warn_allows_and_returns_and_logs_the_warnings(ag_client, mock_session, caplog):
    mock_session.request.return_value = make_mock_response(200, WARN)

    with caplog.at_level(logging.WARNING, logger="Execlave.tool_guard"):
        decision = check_tool_call(ag_client, "bot", "issue_refund", "A-1")

    assert decision.allowed
    assert decision.warnings == WARN["warnings"]
    assert "Refund tool used" in caplog.text


def test_block_refuses_with_a_message_for_the_agent(ag_client, mock_session):
    mock_session.request.return_value = make_mock_response(403, BLOCK)

    decision = check_tool_call(ag_client, "bot", "issue_refund", "A-1")

    assert not decision.allowed
    # The model reads this: each violation's message and the policy's name,
    # not the exception's "[tool_restriction] ..." developer text.
    assert decision.message == f"{REFUSAL_PREFIX}: Refunds need a human (policy: No refunds)"
    assert decision.error is not None


def test_block_message_joins_every_violation(ag_client, mock_session):
    second = {"policyType": "tool_invocation", "message": "Tool invocation denied for: issue_refund"}
    mock_session.request.return_value = make_mock_response(
        403, {"allowed": False, "violations": [*BLOCK["violations"], second, {"policyName": "empty"}]}
    )

    decision = check_tool_call(ag_client, "bot", "issue_refund", "A-1")

    # A violation without a policy name gives its message alone; one without
    # a message adds nothing.
    assert decision.message == (
        f"{REFUSAL_PREFIX}: Refunds need a human (policy: No refunds); "
        "Tool invocation denied for: issue_refund"
    )


def test_refusal_without_violations_uses_the_error_text(ag_client, mock_session):
    ag_client.enforcement_on_outage = "fail_closed"
    mock_session.request.side_effect = requests.ConnectionError("down")

    decision = check_tool_call(ag_client, "bot", "issue_refund", "A-1")

    assert decision.message == f"{REFUSAL_PREFIX}: {decision.error}"


def test_outage_fail_open_allows(ag_client, mock_session):
    mock_session.request.side_effect = requests.ConnectionError("down")

    assert check_tool_call(ag_client, "bot", "issue_refund", "A-1").allowed


def test_outage_fail_closed_refuses(ag_client, mock_session):
    ag_client.enforcement_on_outage = "fail_closed"
    mock_session.request.side_effect = requests.ConnectionError("down")

    decision = check_tool_call(ag_client, "bot", "issue_refund", "A-1")

    assert not decision.allowed
    assert decision.message.startswith(REFUSAL_PREFIX)


def test_unexpected_sdk_error_fails_open(ag_client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(ag_client, "enforce_policy", broken)

    assert check_tool_call(ag_client, "bot", "issue_refund", "A-1").allowed

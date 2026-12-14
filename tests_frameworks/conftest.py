"""
Fixtures for the real-framework test suite.

``tests/`` runs every integration against fake framework modules, so CI
never needs LangChain, CrewAI or the others installed. That proves our own
logic but not that the integrations still fit the frameworks people install
today. The tests in this directory import the REAL framework packages and
skip when one is not installed. They run in a separate pytest invocation
(``nox -s frameworks``), never in the same process as ``tests/``: the fake
modules ``tests/`` puts into ``sys.modules`` would otherwise replace the real
ones.

The Execlave API is a scripted stand-in (``policy_server``): every call the
SDK makes goes through the mocked ``requests.Session``, and the enforce
endpoint answers according to ``policy_server.decide``.
"""

from __future__ import annotations

from typing import Any, Callable
from unittest.mock import MagicMock, patch

import pytest

from execlave.client import Execlave
from tests.helpers import make_mock_response


class PolicyServer:
    """Scripted Execlave API. ``decide(payload)`` returns one of:

    * ``"allow"`` -- 200 ``{"allowed": true}``
    * ``"warn"`` -- 200 with a warn-mode violation in ``warnings``
    * ``"block"`` -- 403 with a block-mode violation
    * ``"approve"`` / ``"deny"`` -- 202 with an approval request; the
      approval poll then answers approved (and the certificate verify call
      answers valid) or denied, the client's real require_approval flow
    * ``"outage"`` -- the request raises a network error
    """

    def __init__(self) -> None:
        self.enforce_calls: list[dict[str, Any]] = []
        # Every other request: (method, url, json body).
        self.other_calls: list[tuple[str, str, Any]] = []
        self.decide: Callable[[dict[str, Any]], str] = lambda payload: "allow"
        self._approvals: dict[str, str] = {}
        # The violation a "block" decision answers with. The docs-example tests
        # replace it with what a real tool_invocation policy returns.
        self.block_violation: dict[str, Any] = {
            "policyId": "p-block",
            "policyName": "No refunds over 100 EUR",
            "policyType": "tool_restriction",
            "message": "Tool call refused by policy",
            "enforcementMode": "block",
        }

    def approval_polls(self) -> list[str]:
        return [url for method, url, _ in self.other_calls if method == "GET" and "/approvals/" in url]

    def tools_enforced(self) -> list[list[str] | None]:
        """The tools of each check, leaving out tool-output scans (those carry
        toolOutputs and no tools)."""
        return [call.get("tools") for call in self.enforce_calls if not call.get("toolOutputs")]

    def output_scans(self) -> list[dict[str, Any]]:
        return [call for call in self.enforce_calls if call.get("toolOutputs")]

    def handle(self, method: str, url: str, **kwargs: Any) -> Any:
        import json

        import requests

        if kwargs.get("json") is not None:
            # requests serialises `json=` with json.dumps(allow_nan=False) and
            # raises TypeError on anything that is not JSON; do the same, so a
            # payload a real session could not send fails here too.
            json.dumps(kwargs["json"], allow_nan=False)

        if url.endswith("/policies/enforce"):
            payload = kwargs.get("json") or {}
            self.enforce_calls.append(payload)
            decision = self.decide(payload)
            if decision == "outage":
                raise requests.ConnectionError("Execlave API unreachable (test)")
            if decision == "block":
                return make_mock_response(403, {"allowed": False, "violations": [self.block_violation]})
            if decision == "warn":
                return make_mock_response(
                    200,
                    {
                        "allowed": True,
                        "warnings": [
                            {
                                "policyId": "p-warn",
                                "policyName": "Watch refunds",
                                "policyType": "tool_restriction",
                                "message": "Refund tool used",
                                "enforcementMode": "warn",
                            }
                        ],
                    },
                )
            if decision in ("approve", "deny"):
                approval_id = f"apr_{len(self.enforce_calls)}"
                self._approvals[approval_id] = "approved" if decision == "approve" else "denied"
                return make_mock_response(
                    202,
                    {"allowed": False, "requiresApproval": True, "approvalRequestId": approval_id},
                )
            return make_mock_response(200, {"allowed": True})
        # Traces, registrations, approvals, bypass reports.
        self.other_calls.append((method, url, kwargs.get("json")))
        if method == "POST" and url.endswith("/agents"):
            body = kwargs.get("json") or {}
            return make_mock_response(
                201,
                {
                    "data": {
                        "id": "agt_1",
                        "agentId": body.get("agentId"),
                        "name": body.get("name"),
                        "environment": body.get("environment"),
                        "status": "active",
                    }
                },
            )
        if "/approvals/" in url:
            approval_id = url.split("/approvals/", 1)[1].split("/", 1)[0]
            status = self._approvals.get(approval_id, "pending")
            if url.endswith("/verify"):
                return make_mock_response(
                    200,
                    {"data": {"valid": True, "certificate": {"action_context_hash": "h"}}},
                )
            return make_mock_response(
                200, {"data": {"id": approval_id, "status": status, "decisionReason": "Not today"}}
            )
        return make_mock_response(200, {})

    def sent_spans(self) -> list[dict[str, Any]]:
        """Trace payloads the SDK sent, flattened to a list of dicts."""
        out: list[dict[str, Any]] = []
        for method, url, body in self.other_calls:
            if method != "POST" or "/traces" not in url or body is None:
                continue
            items = body.get("traces") if isinstance(body, dict) and "traces" in body else body
            out.extend(items if isinstance(items, list) else [items])
        return out


@pytest.fixture()
def anyio_backend() -> str:
    # Async tests use anyio's pytest plugin (anyio ships with every framework
    # here), on asyncio only: that is the loop the frameworks run on.
    return "asyncio"


@pytest.fixture()
def policy_server() -> Any:
    server = PolicyServer()
    with patch("execlave.client.requests.Session") as session_class:
        session = MagicMock()
        session.headers = MagicMock()
        session.request.side_effect = server.handle
        session_class.return_value = session
        yield server


def make_client(**overrides: Any) -> Execlave:
    options: dict[str, Any] = dict(
        api_key="exe_test_key_0123456789",
        base_url="http://mock-server:4000",
        environment="test",
        async_mode=False,
        enable_control_channel=False,
        enable_injection_scan=False,
        debug=False,
        policy_cache_ttl_seconds=0,
        report_bypasses_to_platform=False,
    )
    options.update(overrides)
    return Execlave(**options)


@pytest.fixture()
def exe(policy_server: PolicyServer) -> Execlave:
    return make_client()

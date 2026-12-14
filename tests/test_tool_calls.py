"""W5: tool calls with their arguments reach /policies/enforce (argument rules
run before the tool) and the verdict-token verify call, and are part of the
allow-cache key."""

import json

from execlave.client import Execlave
from execlave.integrations._action_binding import (
    enforce_policy_bound,
    seal_metadata_entry,
    tool_call_of,
)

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


def _bodies(mock_session) -> list[dict]:
    return [c.kwargs["json"] for c in mock_session.request.call_args_list]


def test_sends_tool_calls_to_enforce_and_verify(mock_session):
    mock_session.request.side_effect = [
        make_mock_response(200, {"allowed": True, "verdictToken": "tok.sig"}),
        make_mock_response(200, {"data": {"valid": True}}),
    ]
    args = {"amount": 120, "currency": "EUR"}
    enforce_policy_bound(
        _client(verify_verdicts=True),
        "agent-1",
        "pay",
        tools=["transfer_funds"],
        tool_calls=[tool_call_of("transfer_funds", args)],
        metadata=seal_metadata_entry("toolArguments", args),
    )
    bodies = _bodies(mock_session)
    assert bodies[0]["toolCalls"] == [{"name": "transfer_funds", "arguments": args}]
    assert bodies[1]["toolCalls"] == [{"name": "transfer_funds", "arguments": args}]


def test_omits_tool_calls_when_none_given(mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})
    _client().enforce_policy("agent-1", "hi", tools=["search"])
    assert "toolCalls" not in _bodies(mock_session)[0]


def test_never_serves_a_cached_allow_for_different_arguments(mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})
    exe = _client()

    def call(amount):
        return exe.enforce_policy(
            "agent-1",
            "pay",
            tools=["transfer_funds"],
            tool_calls=[{"name": "transfer_funds", "arguments": {"amount": amount}}],
        )

    call(120)
    call(98765)
    assert mock_session.request.call_count == 2
    call(120)
    assert mock_session.request.call_count == 2  # same arguments: cache hit


def test_tool_call_of_parses_json_object_strings():
    assert tool_call_of("t", '{"a": 1}') == {"name": "t", "arguments": {"a": 1}}


def test_tool_call_of_keeps_plain_strings_and_maps_none_to_null():
    assert tool_call_of("t", "just text") == {"name": "t", "arguments": "just text"}
    assert tool_call_of("t", None) == {"name": "t", "arguments": None}


def test_tool_call_of_makes_values_json_safe():
    class Odd:
        pass

    value = tool_call_of("t", {"o": Odd(), "s": {1, 2}})["arguments"]
    json.dumps(value)

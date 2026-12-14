"""G-W5-2: data-flow rules are scoped by session, and a decision that
depends on earlier calls must not be served from the allow cache (keyed by
the call's content only): send_email allowed, read_customer, then send_email
again must reach the server."""

import asyncio
import types

from execlave.integrations import mcp
from tests.helpers import make_mock_response


def _bodies(mock_session):
    return [c.kwargs["json"] for c in mock_session.request.call_args_list]


def test_sends_session_id_only_when_given(exe_client, mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})
    exe_client.enforce_policy("a", "x", tools=["search"], session_id="sess-1")
    exe_client.enforce_policy("a", "y", tools=["search"])
    first, second = _bodies(mock_session)
    assert first["sessionId"] == "sess-1"
    assert "sessionId" not in second


def test_does_not_cache_an_allow_marked_not_cacheable(exe_client, mock_session):
    mock_session.request.return_value = make_mock_response(
        200, {"allowed": True, "cacheable": False}
    )
    for _ in range(2):
        exe_client.enforce_policy("a", "mail", tools=["send_email"], session_id="s")
    assert mock_session.request.call_count == 2


def test_still_caches_an_ordinary_allow(exe_client, mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})
    for _ in range(2):
        exe_client.enforce_policy("a", "q", tools=["search"])
    assert mock_session.request.call_count == 1


def test_keys_the_cache_by_session(exe_client, mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})
    exe_client.enforce_policy("a", "q", tools=["search"], session_id="s1")
    exe_client.enforce_policy("a", "q", tools=["search"], session_id="s2")
    assert mock_session.request.call_count == 2


def test_mcp_wrapper_sends_its_session_id(exe_client, mock_session):
    mock_session.request.return_value = make_mock_response(200, {"allowed": True})

    class _Session:
        async def list_tools(self, *a, **k):
            return types.SimpleNamespace(tools=[], next_cursor=None)

        async def call_tool(self, name, arguments=None, **k):
            return types.SimpleNamespace(content=[types.SimpleNamespace(text="ok")], isError=False)

    sess = _Session()
    mcp.instrument_mcp_session(
        sess, exe_client, agent_id="a", session_id="sess-9", scan_tool_outputs=False
    )
    asyncio.run(sess.call_tool("send_email", {"to": "x"}))
    check = next(b for b in _bodies(mock_session) if "send_email" in (b.get("tools") or []))
    assert check["sessionId"] == "sess-9"

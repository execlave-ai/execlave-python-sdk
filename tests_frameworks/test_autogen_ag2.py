"""instrument_autogen_agent against a real ConversableAgent (the ag2 package).

The ``autogen`` extra installs ag2, which keeps the ConversableAgent API and
imports as ``autogen``. A registered reply function stands in for the model,
so no LLM is called.
"""

from __future__ import annotations

import pytest

autogen = pytest.importorskip("autogen")
if not hasattr(autogen, "ConversableAgent"):  # pragma: no cover
    pytest.skip("installed 'autogen' has no ConversableAgent", allow_module_level=True)

from execlave.errors import PolicyBlockedError  # noqa: E402
from execlave.integrations.autogen import instrument_autogen_agent  # noqa: E402

TOOL_CALL_REPLY = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "issue_refund", "arguments": '{"order_id": "A-1"}'},
        }
    ],
}


def _agent():
    agent = autogen.ConversableAgent(
        "assistant", llm_config=False, human_input_mode="NEVER", code_execution_config=False
    )

    def scripted_reply(recipient, messages=None, sender=None, config=None):  # noqa: ANN001
        return True, TOOL_CALL_REPLY

    agent.register_reply([autogen.Agent, None], scripted_reply, position=0)
    return agent


def _instrument(agent, exe):
    with pytest.warns(DeprecationWarning):
        return instrument_autogen_agent(agent, exe, agent_id="bot")


def test_message_and_tool_call_are_enforced(exe, policy_server):
    agent = _instrument(_agent(), exe)

    reply = agent.generate_reply(messages=[{"role": "user", "content": "Refund A-1"}])

    assert reply == TOOL_CALL_REPLY
    assert policy_server.tools_enforced() == [None, ["issue_refund"]]
    assert "Refund A-1" in policy_server.enforce_calls[0]["input"]


def test_blocked_tool_call_raises_before_it_is_executed(exe, policy_server):
    policy_server.decide = lambda payload: "block" if payload.get("tools") else "allow"
    agent = _instrument(_agent(), exe)

    with pytest.raises(PolicyBlockedError):
        agent.generate_reply(messages=[{"role": "user", "content": "Refund A-1"}])

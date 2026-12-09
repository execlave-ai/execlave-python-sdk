"""instrument_crew against the real crewai package (supported: >=1.10,<2).

A scripted LLM drives a real Crew through both of CrewAI's tool paths: the
ReAct text protocol and native function calling. A refused tool call must not
run at all.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

crewai = pytest.importorskip("crewai")

from crewai import Agent, Crew, Task  # noqa: E402
from crewai.tools import tool  # noqa: E402

from execlave.integrations import crewai as crewai_integration  # noqa: E402
from execlave.integrations.crewai import instrument_crew  # noqa: E402

if (crewai_integration._crewai_version() or (0,)) < crewai_integration._PRE_EXECUTION_MIN_VERSION:
    pytest.skip("crewai < 1.10 is not supported", allow_module_level=True)

# What the agent may be told in place of a refused tool's result: our reason
# where CrewAI passes refused calls to after-hooks, else CrewAI's own text.
REFUSAL_TEXTS = ("Execlave policy blocked this tool call", "Tool execution blocked by hook")

EXECUTED: list[str] = []


@tool("issue_refund")
def issue_refund(order_id: str) -> str:
    """Issue a refund for an order."""
    EXECUTED.append(order_id)
    return f"refunded {order_id}"


def _scripted_llm(native: bool) -> Any:
    from crewai.llms.base_llm import BaseLLM

    class ScriptedLLM(BaseLLM):
        """Asks for issue_refund once, then gives a final answer. Records
        what it was told, so a test can see the message a refusal produced."""

        seen: list[Any] = []

        def call(self, messages, tools=None, callbacks=None, available_functions=None,
                 from_task=None, from_agent=None, response_model=None):  # noqa: ANN001
            type(self).seen.append(messages)
            first = len(type(self).seen) == 1
            if native and first:
                return [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "issue_refund",
                            "arguments": json.dumps({"order_id": "A-1"}),
                        },
                    }
                ]
            if first:
                return (
                    "Thought: I should refund the order.\n"
                    "Action: issue_refund\n"
                    'Action Input: {"order_id": "A-1"}'
                )
            return "Thought: I am done.\nFinal Answer: done"

        def supports_function_calling(self) -> bool:
            return native

        def supports_stop_words(self) -> bool:
            return not native

        def get_context_window_size(self) -> int:
            return 8192

    ScriptedLLM.seen = []
    return ScriptedLLM(model="scripted")


def _crew(native: bool) -> tuple[Crew, Any]:
    llm = _scripted_llm(native)
    agent = Agent(
        role="Support agent",
        goal="Handle refunds",
        backstory="Test agent.",
        tools=[issue_refund],
        llm=llm,
        max_iter=3,
        verbose=False,
    )
    task = Task(description="Refund order A-1.", expected_output="done", agent=agent)
    return Crew(agents=[agent], tasks=[task], verbose=False), llm


@pytest.fixture(autouse=True)
def _reset():
    EXECUTED.clear()
    yield
    EXECUTED.clear()


@pytest.mark.parametrize("native", [False, True], ids=["react", "native"])
def test_allowed_tool_call_runs_and_is_checked_first(exe, policy_server, native):
    crew, _ = _crew(native)
    instrument_crew(crew, exe, agent_id="bot")

    crew.kickoff()

    assert EXECUTED == ["A-1"]
    assert ["issue_refund"] in policy_server.tools_enforced()


@pytest.mark.parametrize("native", [False, True], ids=["react", "native"])
def test_blocked_tool_call_does_not_run_and_agent_is_told(exe, policy_server, native):
    policy_server.decide = lambda payload: "block" if payload.get("tools") else "allow"
    crew, llm = _crew(native)
    instrument_crew(crew, exe, agent_id="bot")

    crew.kickoff()

    assert EXECUTED == []
    told = json.dumps(type(llm).seen[-1], default=str)
    assert any(text in told for text in REFUSAL_TEXTS), told


def test_outage_fails_open_by_default(exe, policy_server):
    policy_server.decide = lambda payload: "outage"
    crew, _ = _crew(True)
    instrument_crew(crew, exe, agent_id="bot")

    crew.kickoff()

    assert EXECUTED == ["A-1"]


def test_outage_fails_closed_when_configured(policy_server):
    from .conftest import make_client

    policy_server.decide = lambda payload: "outage"
    crew, _ = _crew(True)
    instrument_crew(crew, make_client(enforcement_on_outage="fail_closed"), agent_id="bot")

    crew.kickoff()

    assert EXECUTED == []


def test_crew_that_was_not_instrumented_is_untouched(exe, policy_server):
    policy_server.decide = lambda payload: "block"
    instrumented, _ = _crew(False)
    instrument_crew(instrumented, exe, agent_id="bot")
    other, _ = _crew(False)

    other.kickoff()

    assert EXECUTED == ["A-1"]


@pytest.mark.parametrize("native", [False, True], ids=["react", "native"])
def test_blocked_output_is_replaced_before_the_agent_sees_it(exe, policy_server, native):
    policy_server.decide = lambda payload: "block" if payload.get("toolOutputs") else "allow"
    crew, llm = _crew(native)
    instrument_crew(crew, exe, agent_id="bot")

    crew.kickoff()

    assert EXECUTED == ["A-1"]
    told = json.dumps(type(llm).seen[-1], default=str)
    assert "Execlave policy blocked this tool output" in told, told

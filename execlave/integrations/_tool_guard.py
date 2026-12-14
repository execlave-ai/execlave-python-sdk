"""
One policy check for a single tool call, shared by every adapter that can
stop a tool before it runs (CrewAI's before_tool_call hook, LangChain agent
middleware, Microsoft Agent Framework function middleware, ...).

``check_tool_call`` asks Execlave whether the call may run and turns the
answer into a :class:`ToolDecision`. It never raises for a policy outcome, so
each adapter decides how a refusal reaches the agent (a returned message, a
hook's ``False``, a terminated middleware context). The three enforcement
modes arrive here as the client already implements them:

* ``warn`` / ``monitor``: the server answers allowed with ``warnings``. The
  call runs; the warnings are logged and returned.
* ``block`` (including the kill switch): the client raises
  ``PolicyBlockedError``. The call is refused.
* ``require_approval``: the client waits for the reviewer's decision through
  the existing approval flow (Slack, dashboard) and returns when approved, or
  raises ``PolicyDeniedError`` / ``ApprovalTimeoutError``. The call runs or is
  refused accordingly.

Outages follow the client's ``enforcement_on_outage`` setting:
``fail_open`` (the default) allows the call and reports the bypass;
``fail_closed`` raises ``EnforcementUnavailableError``, a refusal here. A
check that reaches Execlave but fails without a decision (an invalid key, a
400 or 404) follows the same setting: with ``fail_closed`` the client raises
``EnforcementCheckFailedError`` and any other unexpected error is refused
here too, because a call that could not be checked must not run; with
``fail_open`` both let the call run and are logged. A plan limit with
``plan_limit_behavior="fail_closed"`` arrives as ``EnforcementPlanLimitError``,
a halt decision, and is refused like a block.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..errors import EnforcementHaltError
from ._conversation import conversation_history, latest_user_text
from ._action_binding import (
    check_failure_stops,
    enforce_policy_bound,
    seal_metadata_entry,
    tool_call_of,
    truncate_for_classifier,
)

if TYPE_CHECKING:
    from ..client import Execlave

logger = logging.getLogger("Execlave.tool_guard")

REFUSAL_PREFIX = "Execlave policy blocked this tool call"


@dataclass(frozen=True)
class ToolDecision:
    """The outcome of checking one tool call."""

    allowed: bool
    #: Text for the agent when refused: "<REFUSAL_PREFIX>: <reason>".
    message: str | None = None
    #: The refusal itself, for adapters that re-raise or inspect it: a halt
    #: decision, or the error of a check that failed and must stop the call.
    error: Exception | None = None
    #: Warn/monitor-mode findings on an allowed call.
    warnings: list[dict[str, Any]] = field(default_factory=list)


def check_tool_call(
    exe: Execlave,
    agent_id: str,
    tool_name: str,
    tool_input: Any,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
) -> ToolDecision:
    """Check one tool call against Execlave policy. Blocks for as long as an
    approval is pending; call it from a worker thread in async code."""
    try:
        result = enforce_policy_bound(
            exe,
            agent_id,
            truncate_for_classifier(tool_input) or f"tool:{tool_name}",
            tools=[tool_name],
            tool_calls=[tool_call_of(tool_name, tool_input)],
            metadata=seal_metadata_entry("toolInput", tool_input),
            user_id=user_id,
            # Data-flow rules are scoped by session (G-W5-2).
            **({"session_id": session_id} if session_id else {}),
        )
    except EnforcementHaltError as err:
        logger.info("Execlave refused tool call %s: %s", tool_name, err)
        return ToolDecision(allowed=False, message=f"{REFUSAL_PREFIX}: {_reason(err)}", error=err)
    except Exception as err:
        if check_failure_stops(exe, err):
            logger.warning("Policy check failed for tool %s; refused", tool_name, exc_info=True)
            return ToolDecision(allowed=False, message=f"{REFUSAL_PREFIX}: {_check_failed(err)}", error=err)
        logger.warning("enforce_policy failed for tool %s (non-fatal)", tool_name, exc_info=True)
        return ToolDecision(allowed=True)

    return ToolDecision(allowed=True, warnings=_log_warnings(result, f"tool {tool_name}"))


INPUT_REFUSAL_PREFIX = "Execlave policy blocked this input"
OUTPUT_REFUSAL_PREFIX = "Execlave policy blocked this tool output"


def check_tool_output(
    exe: Execlave,
    agent_id: str,
    tool_name: str,
    tool_input: Any,
    output: Any,
    *,
    user_id: str | None = None,
) -> ToolDecision:
    """Scan a tool's output against Execlave policy (``tool_output_scan``)
    before the model sees it: the preventive side of indirect prompt injection
    and data leaks through tool results. Same outcomes as
    :func:`check_tool_call`."""
    try:
        result = exe.enforce_tool_output(
            agent_id, tool_name, _json_safe(output), input=_json_safe(tool_input), user_id=user_id
        )
    except EnforcementHaltError as err:
        logger.info("Execlave refused the output of tool %s: %s", tool_name, err)
        return ToolDecision(allowed=False, message=f"{OUTPUT_REFUSAL_PREFIX}: {_reason(err)}", error=err)
    except Exception as err:
        if check_failure_stops(exe, err):
            logger.warning("Output scan failed for tool %s; refused", tool_name, exc_info=True)
            return ToolDecision(allowed=False, message=f"{OUTPUT_REFUSAL_PREFIX}: {_check_failed(err)}", error=err)
        logger.warning("Output scan failed for tool %s (non-fatal)", tool_name, exc_info=True)
        return ToolDecision(allowed=True)
    return ToolDecision(allowed=True, warnings=_log_warnings(result, f"output of tool {tool_name}"))


def _json_safe(value: Any) -> Any:
    """A value the enforce request can carry: JSON types as they are,
    anything else (a framework object, bytes) as its string form."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def check_input(
    exe: Execlave,
    agent_id: str,
    agent_input: Any,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
) -> ToolDecision:
    """Check an agent's input (the user's message, or a message list) against
    Execlave policy before the agent acts on it. For a message list the latest
    user message is the input and the turns before it go as
    ``conversation_history`` (multi-turn injection is only visible across
    turns). Same outcomes as :func:`check_tool_call`; an input with no text is
    allowed unchecked."""
    text = truncate_for_classifier(_input_text(agent_input))
    if not text:
        return ToolDecision(allowed=True)
    try:
        result = enforce_policy_bound(
            exe,
            agent_id,
            text,
            metadata=seal_metadata_entry("agentInput", agent_input),
            user_id=user_id,
            conversation_history=conversation_history(agent_input),
            # Data-flow rules are scoped by session (G-W5-2).
            **({"session_id": session_id} if session_id else {}),
        )
    except EnforcementHaltError as err:
        logger.info("Execlave refused agent input: %s", err)
        return ToolDecision(allowed=False, message=f"{INPUT_REFUSAL_PREFIX}: {_reason(err)}", error=err)
    except Exception as err:
        if check_failure_stops(exe, err):
            logger.warning("Policy check failed for agent input; refused", exc_info=True)
            return ToolDecision(allowed=False, message=f"{INPUT_REFUSAL_PREFIX}: {_check_failed(err)}", error=err)
        logger.warning("enforce_policy failed for agent input (non-fatal)", exc_info=True)
        return ToolDecision(allowed=True)
    return ToolDecision(allowed=True, warnings=_log_warnings(result, "agent input"))


def _input_text(agent_input: Any) -> Any:
    """The text of an input: a string as is; for a message list, the latest
    user message's text (the earlier turns go as conversation_history), or
    every message's text when there is no user message."""
    if not isinstance(agent_input, (list, tuple)):
        return agent_input
    latest = latest_user_text(agent_input)
    if latest:
        return latest
    parts: list[str] = []
    for item in agent_input:
        content = item.get("content") if isinstance(item, dict) else getattr(item, "content", item)
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, (list, tuple)):
            for part in content:
                text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
                if isinstance(text, str):
                    parts.append(text)
    return "\n".join(parts)


def _check_failed(err: BaseException) -> str:
    return f"the policy check failed and the client is fail_closed ({type(err).__name__}: {err})"


def _reason(err: EnforcementHaltError) -> str:
    """The refusal in words the model (and a person reading the transcript)
    can act on: each violated policy's message and name when the server sent
    them, else the error text (denied or expired approval, outage, ...)."""
    violations = getattr(err, "violations", None)
    if isinstance(violations, list):
        parts = []
        for v in violations:
            if not isinstance(v, dict) or not v.get("message"):
                continue
            name = v.get("policyName")
            parts.append(f"{v['message']} (policy: {name})" if name else str(v["message"]))
        if parts:
            return "; ".join(parts)
    return str(err)


def _log_warnings(result: Any, subject: str) -> list[dict[str, Any]]:
    warnings = [w for w in (result or {}).get("warnings") or [] if isinstance(w, dict)]
    for warning in warnings:
        logger.warning(
            "Execlave policy warning for %s: %s",
            subject,
            warning.get("message") or warning.get("policyName") or warning,
        )
    return warnings

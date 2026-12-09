"""
LangChain agent middleware that enforces Execlave policy on every tool call
— :class:`ExeclaveMiddleware`. Needs ``langchain>=1.2`` (agent middleware
lives in the ``langchain`` package, not ``langchain-core``).

Usage::

    from langchain.agents import create_agent
    from execlave import Execlave
    from execlave.integrations.langchain import ExeclaveMiddleware

    exe = Execlave()  # reads EXECLAVE_API_KEY
    agent = create_agent(
        model="openai:gpt-4.1",
        tools=[issue_refund],
        middleware=[ExeclaveMiddleware(exe, agent_id="support-bot")],
    )

Before each tool call the middleware asks Execlave whether it may run
(``wrap_tool_call`` / ``awrap_tool_call``):

* **warn** (or monitor): the tool runs; the warning is logged.
* **block** (including the kill switch): the tool does not run. The agent
  receives a ``ToolMessage`` with ``status="error"`` and the content
  "Execlave policy blocked this tool call: <reason>", so the model can tell
  the user or choose another action. Pass ``on_refusal="raise"`` to stop the
  run instead: the refusal (``PolicyBlockedError`` and friends) propagates
  out of ``invoke``.
* **require_approval**: the call waits for the reviewer's decision through
  the client's existing approval flow (Slack or the dashboard), then runs or
  is refused as above. In async agents the wait runs in a worker thread, so
  the event loop is never blocked.

After the tool runs, its output is scanned (``tool_output_scan`` policies)
before the model sees it. A blocked output is replaced by an error
``ToolMessage`` "Execlave policy blocked this tool output: <reason>" (or the
run stops with ``on_refusal="raise"``). Pass ``scan_tool_outputs=False`` to
skip the scan.

Outages follow the client's ``enforcement_on_outage``: ``fail_open`` (the
default) lets the call run and reports the bypass to Execlave; ``fail_closed``
refuses it.

The middleware enforces; it does not trace. Add
:class:`~execlave.integrations.langchain.ExeclaveCallbackHandler` to the
run's callbacks for spans (it also enforces, so pass ``enforce=False`` to it
when both are used, to avoid checking each tool call twice).
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal

from ._tool_guard import ToolDecision, check_tool_call, check_tool_output

if TYPE_CHECKING:
    from ..client import Execlave

logger = logging.getLogger("Execlave.langchain")


def _import_middleware_base() -> type:
    try:
        from langchain.agents.middleware import AgentMiddleware  # type: ignore

        return AgentMiddleware
    except ImportError as exc:
        raise ImportError(
            "ExeclaveMiddleware needs LangChain 1.x agent middleware. Install it with: "
            "pip install 'execlave-sdk[langchain]' (or: pip install 'langchain>=1.2')"
        ) from exc


_AgentMiddleware = _import_middleware_base()


class ExeclaveMiddleware(_AgentMiddleware):  # type: ignore[misc,valid-type]
    """Enforce Execlave policy before every tool call of a LangChain agent.

    :param exe: An :class:`~execlave.Execlave` client. Required.
    :param agent_id: The agent id registered with Execlave.
    :param user_id: Optional end-user id the calls act for (recorded on
        refusals and approval requests).
    :param on_refusal: ``"message"`` (default) returns the refusal to the
        model as an error ``ToolMessage``; ``"raise"`` stops the run with
        the refusal exception.
    :param scan_tool_outputs: scan each tool's output against
        ``tool_output_scan`` policies before the model sees it. Default True.
    """

    def __init__(
        self,
        exe: Execlave,
        *,
        agent_id: str,
        user_id: str | None = None,
        on_refusal: Literal["message", "raise"] = "message",
        scan_tool_outputs: bool = True,
    ) -> None:
        super().__init__()
        if exe is None:
            raise ValueError("ExeclaveMiddleware requires an Execlave client")
        if not agent_id:
            raise ValueError("ExeclaveMiddleware requires an agent_id")
        if on_refusal not in ("message", "raise"):
            raise ValueError("on_refusal must be 'message' or 'raise'")
        self._exe = exe
        self._agent_id = agent_id
        self._user_id = user_id
        self._on_refusal = on_refusal
        self._scan_tool_outputs = scan_tool_outputs

    def _check(self, request: Any) -> ToolDecision:
        call = request.tool_call
        return check_tool_call(
            self._exe,
            self._agent_id,
            str(call.get("name") or "tool"),
            call.get("args"),
            user_id=self._user_id,
        )

    def _scan(self, request: Any, result: Any) -> ToolDecision | None:
        """The output scan's decision for a ToolMessage result, or None when
        there is nothing to scan (scanning off, or a Command)."""
        if not self._scan_tool_outputs or getattr(result, "type", None) != "tool":
            return None
        call = request.tool_call
        return check_tool_output(
            self._exe,
            self._agent_id,
            str(call.get("name") or "tool"),
            call.get("args"),
            getattr(result, "content", None),
            user_id=self._user_id,
        )

    def _refuse(self, request: Any, decision: ToolDecision) -> Any:
        if self._on_refusal == "raise" and decision.error is not None:
            raise decision.error
        from langchain_core.messages import ToolMessage

        call = request.tool_call
        return ToolMessage(
            content=decision.message or "Execlave policy blocked this tool call",
            tool_call_id=call.get("id") or "",
            name=call.get("name"),
            status="error",
        )

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        decision = self._check(request)
        if not decision.allowed:
            return self._refuse(request, decision)
        result = handler(request)
        scan = self._scan(request, result)
        return self._refuse(request, scan) if scan is not None and not scan.allowed else result

    async def awrap_tool_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        # The check is a blocking HTTP call, and a require_approval decision
        # waits for a human: keep it off the event loop.
        decision = await asyncio.to_thread(self._check, request)
        if not decision.allowed:
            return self._refuse(request, decision)
        result = await handler(request)
        scan = await asyncio.to_thread(self._scan, request, result)
        return self._refuse(request, scan) if scan is not None and not scan.allowed else result


__all__ = ["ExeclaveMiddleware"]

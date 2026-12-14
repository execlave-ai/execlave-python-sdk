"""
Microsoft Agent Framework integration: policy enforcement on every tool
(function) call, and a span per agent run.

Usage::

    from agent_framework import Agent
    from execlave import Execlave
    from execlave.integrations.agent_framework import execlave_middleware

    exe = Execlave()  # reads EXECLAVE_API_KEY
    agent = Agent(
        client=client,                      # any Agent Framework chat client
        name="support",
        tools=[issue_refund],
        middleware=execlave_middleware(exe, agent_id="support-bot"),
    )

``execlave_middleware`` returns the two middleware below; use them
separately if you need only one.

:class:`ExeclaveFunctionMiddleware` (function middleware) runs before every
function call and asks Execlave whether it may run:

* **warn** (or monitor): the function runs; the warning is logged.
* **block** (including the kill switch): the function does not run. Its
  result becomes "Execlave policy blocked this tool call: <reason>", which
  the model receives in place of the output, so it can tell the user or try
  something else. Pass ``on_refusal="raise"`` to abort the whole run instead
  (``MiddlewareFailure``, chained to the refusal; needs
  agent-framework-core>=1.15).
* **require_approval**: the call waits for the reviewer's decision through
  the client's existing approval flow (Slack or the dashboard), then runs or
  is refused. The wait runs in a worker thread; the event loop stays free.

Outages follow the client's ``enforcement_on_outage``: ``fail_open`` (the
default) lets the call run and reports the bypass to Execlave; ``fail_closed``
refuses it. Allowed calls are recorded as tool spans.

Agent Framework applies argument-repair middleware before security
middleware and fails closed when arguments change after a policy check, so
register Execlave's middleware after any middleware that rewrites arguments.

:class:`ExeclaveAgentMiddleware` (agent middleware) records each agent run
as an agent span: the input messages, the response text, and errors.
Function spans of a non-streaming run are its children. For a streaming run
the span ends when the stream's final response is assembled.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal

from ..instrumentation.spans import SPAN_KIND_AGENT, SPAN_KIND_TOOL, Span, get_span_tree
from ._tool_guard import ToolDecision, check_tool_call, check_tool_output

if TYPE_CHECKING:
    from ..client import Execlave

logger = logging.getLogger("Execlave.agent_framework")


def _import_bases() -> tuple[type, type]:
    try:
        from agent_framework import AgentMiddleware, FunctionMiddleware  # type: ignore

        return AgentMiddleware, FunctionMiddleware
    except ImportError as exc:
        raise ImportError(
            "Microsoft Agent Framework is not installed. Install it with: "
            "pip install 'execlave-sdk[agent-framework]' "
            "(or: pip install 'agent-framework-core>=1.0')"
        ) from exc


_AgentMiddleware, _FunctionMiddleware = _import_bases()

# The agent span of the run in progress, so function spans nest under it even
# when several runs share one event loop.
_RUN_SPAN: contextvars.ContextVar[Span | None] = contextvars.ContextVar(
    "execlave_agent_framework_run_span", default=None
)


def _plain_arguments(arguments: Any) -> Any:
    """Function arguments arrive as a mapping or a Pydantic model."""
    dump = getattr(arguments, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json")
        except Exception:
            pass
    if hasattr(arguments, "items"):
        return dict(arguments)
    return arguments


def _messages_text(messages: Any) -> Any:
    if not isinstance(messages, (list, tuple)):
        return messages
    out = []
    for message in messages:
        text = getattr(message, "text", None)
        role = getattr(message, "role", None)
        out.append({"role": str(role) if role is not None else "message", "content": text if text is not None else str(message)})
    return out


class ExeclaveFunctionMiddleware(_FunctionMiddleware):  # type: ignore[misc,valid-type]
    """Enforce Execlave policy before every function (tool) call.

    :param exe: An :class:`~execlave.Execlave` client. Required.
    :param agent_id: The agent id registered with Execlave.
    :param user_id: Optional end-user id the calls act for.
    :param on_refusal: ``"message"`` (default) gives the model the refusal as
        the function result; ``"raise"`` aborts the run with
        ``MiddlewareFailure`` (agent-framework-core>=1.15).
    :param trace: Record allowed calls as tool spans. Default True.
    :param scan_tool_outputs: Scan each function's result against
        ``tool_output_scan`` policies before the model sees it; a blocked
        result is replaced by the refusal (or the run aborts with
        ``on_refusal="raise"``). Default True.
    """

    def __init__(
        self,
        exe: Execlave,
        *,
        agent_id: str,
        user_id: str | None = None,
        on_refusal: Literal["message", "raise"] = "message",
        trace: bool = True,
        scan_tool_outputs: bool = True,
    ) -> None:
        if exe is None:
            raise ValueError("ExeclaveFunctionMiddleware requires an Execlave client")
        if not agent_id:
            raise ValueError("ExeclaveFunctionMiddleware requires an agent_id")
        if on_refusal not in ("message", "raise"):
            raise ValueError("on_refusal must be 'message' or 'raise'")
        self._failure_type: type | None = None
        if on_refusal == "raise":
            try:
                from agent_framework import MiddlewareFailure  # type: ignore

                self._failure_type = MiddlewareFailure
            except ImportError as exc:
                raise ValueError(
                    "on_refusal='raise' needs agent-framework-core>=1.15 (MiddlewareFailure)"
                ) from exc
        self._exe = exe
        self._agent_id = agent_id
        self._user_id = user_id
        self._trace = trace
        self._scan_tool_outputs = scan_tool_outputs

    async def _scan_result(self, context: Any, name: str, arguments: Any) -> bool:
        """Scan the function's result; replace it (or raise) when blocked.
        Returns True when the result was blocked."""
        if not self._scan_tool_outputs:
            return False
        decision: ToolDecision = await asyncio.to_thread(
            check_tool_output,
            self._exe,
            self._agent_id,
            name,
            arguments,
            context.result,
            user_id=self._user_id,
        )
        if decision.allowed:
            return False
        if self._failure_type is not None:
            raise self._failure_type(decision.message or "Execlave policy blocked this tool output") from decision.error
        context.result = decision.message
        return True

    async def process(self, context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        name = str(getattr(context.function, "name", None) or "tool")
        arguments = _plain_arguments(context.arguments)
        # A blocking HTTP call, and a require_approval decision waits for a
        # human: keep it off the event loop.
        decision: ToolDecision = await asyncio.to_thread(
            check_tool_call, self._exe, self._agent_id, name, arguments, user_id=self._user_id
        )
        if not decision.allowed:
            if self._failure_type is not None:
                raise self._failure_type(decision.message or "Execlave policy blocked this tool call") from decision.error
            # Short-circuit: without call_next() the function never runs and
            # the model receives this text as its result.
            context.result = decision.message
            return

        if not self._trace:
            await call_next()
            await self._scan_result(context, name, arguments)
            return

        span = get_span_tree(self._exe).start(
            kind=SPAN_KIND_TOOL,
            name=name,
            parent=_RUN_SPAN.get(),
            agent_id=self._agent_id,
            user_id=self._user_id,
            metadata={"toolName": name, "framework": "agent-framework"},
        )
        span.set_input(arguments)
        try:
            await call_next()
        except BaseException as exc:
            span.finish(status="error", error_message=str(exc), error_type=type(exc).__name__)
            raise
        span.set_output(context.result)
        try:
            blocked = await self._scan_result(context, name, arguments)
        except BaseException as exc:
            span.finish(status="error", error_message=str(exc), error_type=type(exc).__name__)
            raise
        if blocked:
            span.finish(status="error", error_message=str(context.result), error_type="ToolOutputBlocked")
        else:
            span.finish(status="success")


class ExeclaveAgentMiddleware(_AgentMiddleware):  # type: ignore[misc,valid-type]
    """Record every agent run as an Execlave agent span (tracing, audit)."""

    def __init__(self, exe: Execlave, *, agent_id: str, user_id: str | None = None) -> None:
        if exe is None:
            raise ValueError("ExeclaveAgentMiddleware requires an Execlave client")
        if not agent_id:
            raise ValueError("ExeclaveAgentMiddleware requires an agent_id")
        self._exe = exe
        self._agent_id = agent_id
        self._user_id = user_id

    async def process(self, context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        agent_name = getattr(context.agent, "name", None) or "agent"
        streaming = bool(getattr(context, "stream", False))
        span = get_span_tree(self._exe).start(
            kind=SPAN_KIND_AGENT,
            name=str(agent_name),
            agent_id=self._agent_id,
            user_id=self._user_id,
            metadata={"framework": "agent-framework", "streaming": streaming},
        )
        span.set_input(_messages_text(getattr(context, "messages", None)))
        token = _RUN_SPAN.set(span)
        try:
            await call_next()
        except BaseException as exc:
            span.finish(status="error", error_message=str(exc), error_type=type(exc).__name__)
            raise
        finally:
            _RUN_SPAN.reset(token)

        result_hooks = getattr(context, "stream_result_hooks", None)
        if streaming and isinstance(result_hooks, list):
            # The response exists only once the caller has consumed the stream.
            def _on_final(response: Any) -> None:
                span.set_output(getattr(response, "text", None) or response)
                span.finish(status="success")

            # Agent Framework calls result hooks once the stream has been fully
            # consumed; a stream the caller abandons never produces a response,
            # and its span is not sent.
            result_hooks.append(_on_final)
            return
        if streaming:
            # No result hooks on this version: the response is not available here.
            span.finish(status="success")
            return

        result = getattr(context, "result", None)
        span.set_output(getattr(result, "text", None) or result)
        span.finish(status="success")


def execlave_middleware(
    exe: Execlave,
    *,
    agent_id: str,
    user_id: str | None = None,
    on_refusal: Literal["message", "raise"] = "message",
    scan_tool_outputs: bool = True,
) -> list[Any]:
    """Both Execlave middleware for ``Agent(middleware=...)``: run tracing,
    then policy enforcement on every function call (and its result)."""
    return [
        ExeclaveAgentMiddleware(exe, agent_id=agent_id, user_id=user_id),
        ExeclaveFunctionMiddleware(
            exe,
            agent_id=agent_id,
            user_id=user_id,
            on_refusal=on_refusal,
            scan_tool_outputs=scan_tool_outputs,
        ),
    ]


__all__ = ["ExeclaveAgentMiddleware", "ExeclaveFunctionMiddleware", "execlave_middleware"]

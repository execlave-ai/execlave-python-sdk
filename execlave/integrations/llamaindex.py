"""
LlamaIndex auto-instrumentation — :class:`ExeclaveLlamaIndexHandler`.

Usage::

    from llama_index.core.instrumentation import get_dispatcher
    from execlave import Execlave
    from execlave.integrations.llamaindex import ExeclaveLlamaIndexHandler

    exe = Execlave(api_key="...")
    handler = ExeclaveLlamaIndexHandler(exe, agent_id="my-bot")
    get_dispatcher().add_event_handler(handler)
    get_dispatcher().add_span_handler(handler.span_handler())

The handler subscribes to LlamaIndex's dispatcher events. Each
``QueryStart``/``LLMChat*Start``/``RetrievalStart``/``AgentToolCallEvent``
opens an Execlave span; matching ``*End`` events close it. It traces only.

Enforcement: :func:`guard_tools`. LlamaIndex's dispatcher swallows every
exception an event handler raises (``except BaseException: pass`` in
``llama_index_instrumentation/dispatcher.py``), so the handler cannot stop
anything; its ``enforce`` option is deprecated and off by default. Instead,
wrap the tools you give an agent::

    from llama_index.core.agent.workflow import FunctionAgent
    from execlave.integrations.llamaindex import guard_tools

    agent = FunctionAgent(tools=guard_tools([issue_refund], exe, agent_id="my-bot"), llm=llm)

Each guarded tool asks Execlave before it runs: warn or monitor (it runs,
the warning is logged); block, including the kill switch (it does not run;
the agent receives an error ``ToolOutput`` with "Execlave policy blocked
this tool call: <reason>"); require_approval (it waits for the reviewer
through the client's existing approval flow, in a worker thread for
``acall``, then runs or is refused). Outages follow the client's
``enforcement_on_outage``.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import logging
import warnings
from typing import Any, Iterable

from ..client import Execlave
from ..errors import EnforcementHaltError
from ..instrumentation.spans import (
    SPAN_KIND_AGENT,
    SPAN_KIND_CHAIN,
    SPAN_KIND_LLM,
    SPAN_KIND_RETRIEVER,
    SPAN_KIND_TOOL,
    Span,
    get_span_tree,
)
from ._action_binding import (
    enforce_policy_bound,
    seal_metadata_entry,
    stop_if_check_failed,
    tool_call_of,
    truncate_for_classifier,
)
from ._tool_guard import ToolDecision, check_tool_call, check_tool_output

logger = logging.getLogger("Execlave.llamaindex")


def _import_base_event_handler() -> type:
    """Soft-import LlamaIndex BaseEventHandler."""
    try:
        from llama_index.core.instrumentation.event_handlers import (  # type: ignore
            BaseEventHandler,
        )
        return BaseEventHandler
    except ImportError as exc:
        raise ImportError(
            "llama-index-core is not installed. Install it with: "
            "pip install 'execlave-sdk[llamaindex]' "
            "(or: pip install 'llama-index-core>=0.11')"
        ) from exc


_BaseEventHandler = _import_base_event_handler()


# Event class name → (Execlave span kind, is_start)
_START_EVENTS: dict[str, str] = {
    "QueryStartEvent": SPAN_KIND_CHAIN,
    "LLMChatStartEvent": SPAN_KIND_LLM,
    "LLMCompletionStartEvent": SPAN_KIND_LLM,
    "LLMPredictStartEvent": SPAN_KIND_LLM,
    "RetrievalStartEvent": SPAN_KIND_RETRIEVER,
    "EmbeddingStartEvent": SPAN_KIND_RETRIEVER,
    "AgentToolCallEvent": SPAN_KIND_TOOL,
    "AgentRunStepStartEvent": SPAN_KIND_AGENT,
    "AgentChatWithStepStartEvent": SPAN_KIND_AGENT,
}

_END_EVENTS: dict[str, None] = {
    "QueryEndEvent": None,
    "LLMChatEndEvent": None,
    "LLMCompletionEndEvent": None,
    "LLMPredictEndEvent": None,
    "RetrievalEndEvent": None,
    "EmbeddingEndEvent": None,
    "AgentRunStepEndEvent": None,
    "AgentChatWithStepEndEvent": None,
}


class ExeclaveLlamaIndexHandler(_BaseEventHandler):  # type: ignore[misc,valid-type]
    """LlamaIndex dispatcher event handler that streams into Execlave."""

    @classmethod
    def class_name(cls) -> str:
        return "ExeclaveLlamaIndexHandler"

    def __init__(
        self,
        exe: Execlave,
        *,
        agent_id: str,
        enforce: bool = False,
        session_id: str | None = None,
        user_id: str | None = None,
    ):
        super().__init__()
        if exe is None:
            raise ValueError("ExeclaveLlamaIndexHandler requires an Execlave client")
        if not agent_id:
            raise ValueError("ExeclaveLlamaIndexHandler requires an agent_id")
        if enforce:
            warnings.warn(
                "ExeclaveLlamaIndexHandler(enforce=True) is deprecated and cannot block: "
                "LlamaIndex's dispatcher swallows every exception an event handler raises. "
                "It only records decisions. Use guard_tools "
                "(execlave.integrations.llamaindex) to enforce.",
                DeprecationWarning,
                stacklevel=2,
            )
        self._exe = exe
        self._agent_id = agent_id
        self._enforce = enforce
        self._session_id = session_id
        self._user_id = user_id
        self._tree = get_span_tree(exe)
        # span_id (LlamaIndex's str) → our Span
        self._spans: dict[str, Span] = {}

    # ------------------------------------------------------------------
    # BaseEventHandler interface
    # ------------------------------------------------------------------
    def handle(self, event: Any) -> Any:
        try:
            return self._handle(event)
        except EnforcementHaltError:
            raise
        except Exception:
            logger.warning("llamaindex handle() failed", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _handle(self, event: Any) -> None:
        cls_name = type(event).__name__
        span_id = _get(event, "span_id") or _get(event, "id_")
        if span_id is None:
            return

        if cls_name in _START_EVENTS:
            kind = _START_EVENTS[cls_name]
            self._open(event, cls_name, kind, str(span_id))
        elif cls_name in _END_EVENTS:
            self._close(event, str(span_id), status="success")
        elif cls_name in ("AgentToolCallEvent",):
            # Already opened above; tool calls without an end event get
            # auto-closed when we see the next end-event for the same span.
            pass

    def _open(self, event: Any, cls_name: str, kind: str, span_id: str) -> None:
        # Tool enforcement before span open so block halts pipeline.
        if cls_name == "AgentToolCallEvent" and self._enforce:
            tool_name = _get(event, "tool_name") or _get(event, "name") or "tool"
            tool_input = _get(event, "arguments") or _get(event, "tool_kwargs")
            try:
                # `input` (truncate_for_classifier) truncates at 4000 chars.
                # The certificate's digest must cover the WHOLE sealed
                # action context, so the untruncated tool input goes in
                # metadata too.
                enforce_policy_bound(
                    self._exe,
                    self._agent_id,
                    truncate_for_classifier(tool_input) or f"tool:{tool_name}",
                    tools=[str(tool_name)],
                    tool_calls=[tool_call_of(str(tool_name), tool_input)],
                    metadata=seal_metadata_entry("toolArguments", tool_input),
                    user_id=self._user_id,
                    # Data-flow rules are scoped by session (G-W5-2).
                    **({"session_id": self._session_id} if self._session_id else {}),
                )
            except EnforcementHaltError:
                raise
            except Exception as err:
                stop_if_check_failed(self._exe, err, f"the LlamaIndex tool call {tool_name}")
                logger.warning("enforce_policy(tool) failed", exc_info=True)
        elif cls_name == "QueryStartEvent" and self._enforce:
            query = _get(event, "query") or _get(event, "str_or_query_bundle")
            try:
                # query may be a structured QueryBundle, not just a plain
                # string -- truncate_for_classifier truncates/flattens it;
                # seal the full value into metadata too.
                enforce_policy_bound(
                    self._exe,
                    self._agent_id,
                    truncate_for_classifier(query) or "query",
                    metadata=seal_metadata_entry("query", query),
                    user_id=self._user_id,
                    # Data-flow rules are scoped by session (G-W5-2).
                    **({"session_id": self._session_id} if self._session_id else {}),
                )
            except EnforcementHaltError:
                raise
            except Exception as err:
                stop_if_check_failed(self._exe, err, "the LlamaIndex query")
                logger.warning("enforce_policy(query) failed", exc_info=True)

        name = (
            _get(event, "tool_name")
            or _get(event, "model_dict", {}).get("model")
            if isinstance(_get(event, "model_dict"), dict)
            else None
        ) or kind

        span = self._tree.start(
            kind=kind,
            name=str(name),
            agent_id=self._agent_id,
            session_id=self._session_id,
            user_id=self._user_id,
            metadata={"llamaindexEventClass": cls_name, "llamaindexSpanId": span_id},
        )
        input_ = (
            _get(event, "query")
            or _get(event, "messages")
            or _get(event, "prompt")
            or _get(event, "arguments")
            or _get(event, "tool_kwargs")
        )
        if input_ is not None:
            span.set_input(input_)
        self._spans[span_id] = span

    def _close(self, event: Any, span_id: str, status: str) -> None:
        span = self._spans.pop(span_id, None)
        if span is None:
            return
        output = (
            _get(event, "response")
            or _get(event, "result")
            or _get(event, "nodes")
            or _get(event, "embedding")
        )
        if output is not None:
            try:
                span.set_output(output)
            except Exception:  # pragma: no cover
                logger.debug("set_output failed", exc_info=True)
        # Token usage on LLMChatEndEvent: response.raw.usage
        resp = _get(event, "response")
        usage = _get(resp, "raw", {}).get("usage") if isinstance(_get(resp, "raw"), dict) else None
        if isinstance(usage, dict):
            p = usage.get("prompt_tokens") or usage.get("input_tokens")
            c = usage.get("completion_tokens") or usage.get("output_tokens")
            if isinstance(p, int) and isinstance(c, int):
                span.set_tokens(p, c)
        span.finish(status=status)

    # ------------------------------------------------------------------
    # Span-handler bridge (optional — for tree shape parity)
    # ------------------------------------------------------------------
    def span_handler(self) -> Any:
        """Return a no-op span handler so users can register both with
        ``add_event_handler`` and ``add_span_handler`` in one call. The
        Execlave span tree is built from events, not LlamaIndex span hooks,
        so this handler intentionally does nothing.

        It is LlamaIndex's own ``NullSpanHandler``, so it has every method
        the installed dispatcher calls (newer releases added
        ``capture_propagation_context`` and ``restore_propagation_context``;
        a stub without them made the dispatcher log a traceback per span)."""
        try:
            from llama_index.core.instrumentation.span_handlers import NullSpanHandler
        except ImportError:  # pragma: no cover - only without llama-index-core
            return _NoopSpanHandler()
        return NullSpanHandler()


class _NoopSpanHandler:
    """Fallback with LlamaIndex's BaseSpanHandler methods, used only when
    NullSpanHandler cannot be imported."""

    class_name = "ExeclaveNoopSpanHandler"

    def new_span(self, *args: Any, **kwargs: Any) -> None:
        return None

    def prepare_to_exit_span(self, *args: Any, **kwargs: Any) -> None:
        return None

    def prepare_to_drop_span(self, *args: Any, **kwargs: Any) -> None:
        return None

    def span_enter(self, *args: Any, **kwargs: Any) -> None:
        return None

    def span_exit(self, *args: Any, **kwargs: Any) -> None:
        return None

    def span_drop(self, *args: Any, **kwargs: Any) -> None:
        return None

    def capture_propagation_context(self) -> dict:
        return {}

    def restore_propagation_context(self, context: dict) -> None:
        return None

    def close(self) -> None:
        return None


# ----------------------------------------------------------------------
# Defensive accessors
# ----------------------------------------------------------------------
def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    val = getattr(obj, name, None)
    if val is not None:
        return val
    if isinstance(obj, dict):
        return obj.get(name, default)
    return default




# ----------------------------------------------------------------------
# Enforcement: guarded tools
# ----------------------------------------------------------------------
# Set while a guarded acall() is running, so a tool whose acall() falls back
# to its own call() is not checked twice.
_CHECKED: contextvars.ContextVar[bool] = contextvars.ContextVar("execlave_llamaindex_checked", default=False)
_GUARDED_CLASSES: dict[type, type] = {}
_GUARD_MARKER = "_execlave_guarded"


def _subject(tool: Any, args: tuple, kwargs: dict) -> tuple[str, Any]:
    metadata = getattr(tool, "metadata", None)
    get_name = getattr(metadata, "get_name", None)
    name = get_name() if callable(get_name) else getattr(metadata, "name", None)
    # The workflow Context injected into context-aware FunctionTools is not
    # part of the call's input.
    ctx_param = getattr(tool, "ctx_param_name", None)
    tool_input: Any = {k: v for k, v in kwargs.items() if k != ctx_param}
    if args:
        tool_input = args[0] if len(args) == 1 and not tool_input else {"args": list(args), **tool_input}
    return str(name or "tool"), tool_input


def _scan(self: Any, name: str, tool_input: Any, output: Any) -> Any:
    """The tool's output, or a refusal in its place when the output scan
    (``tool_output_scan``) blocks it."""
    if not getattr(self, "_execlave_scan_outputs", True) or getattr(output, "is_error", False):
        return output
    decision = check_tool_output(
        self._execlave_exe,
        self._execlave_agent_id,
        name,
        tool_input,
        getattr(output, "content", output),
        user_id=self._execlave_user_id,
    )
    return output if decision.allowed else _refusal(name, tool_input, decision)


def _refusal(name: str, tool_input: Any, decision: ToolDecision) -> Any:
    from llama_index.core.tools import ToolOutput  # type: ignore

    message = decision.message or "Execlave policy blocked this tool call"
    return ToolOutput(
        content=message,
        tool_name=name,
        raw_input=tool_input if isinstance(tool_input, dict) else {"input": tool_input},
        raw_output=message,
        is_error=True,
    )


def _guarded_call(self: Any, *args: Any, **kwargs: Any) -> Any:
    if not _CHECKED.get():
        name, tool_input = _subject(self, args, kwargs)
        decision = check_tool_call(
            self._execlave_exe, self._execlave_agent_id, name, tool_input,
            user_id=self._execlave_user_id,
        )
        if not decision.allowed:
            return _refusal(name, tool_input, decision)
        return _scan(self, name, tool_input, self._execlave_base.call(self, *args, **kwargs))
    # Inside a guarded acall(): acall() scans the output.
    return self._execlave_base.call(self, *args, **kwargs)


async def _guarded_acall(self: Any, *args: Any, **kwargs: Any) -> Any:
    name, tool_input = _subject(self, args, kwargs)
    # A blocking HTTP call, and a require_approval decision waits for a human:
    # keep it off the event loop.
    decision = await asyncio.to_thread(
        check_tool_call, self._execlave_exe, self._execlave_agent_id, name, tool_input,
        user_id=self._execlave_user_id,
    )
    if not decision.allowed:
        return _refusal(name, tool_input, decision)
    token = _CHECKED.set(True)
    try:
        output = await self._execlave_base.acall(self, *args, **kwargs)
    finally:
        _CHECKED.reset(token)
    return await asyncio.to_thread(_scan, self, name, tool_input, output)


def _guarded_class(cls: type) -> type:
    # A plain single-base subclass: it keeps the tool class's memory layout,
    # so a copy of the tool can take it on with __class__ assignment (a mixin
    # base breaks that for abc-derived tool classes).
    guarded = _GUARDED_CLASSES.get(cls)
    if guarded is None:
        guarded = type(
            f"ExeclaveGuarded{cls.__name__}",
            (cls,),
            {"call": _guarded_call, "acall": _guarded_acall, "_execlave_base": cls},
        )
        _GUARDED_CLASSES[cls] = guarded
    return guarded


def guard_tool(
    tool: Any,
    exe: Execlave,
    *,
    agent_id: str,
    user_id: str | None = None,
    scan_tool_outputs: bool = True,
) -> Any:
    """Return a copy of ``tool`` that checks every call against Execlave
    policy first and, unless ``scan_tool_outputs=False``, scans its output
    (``tool_output_scan``) before the agent sees it: a blocked call or output
    becomes an error ``ToolOutput`` with the reason. The copy is an instance
    of a subclass of the tool's own class, so ``isinstance`` checks, context
    injection and metadata keep working; the original is not changed.
    Guarding a guarded tool returns it unchanged."""
    if exe is None:
        raise ValueError("guard_tool requires an Execlave client")
    if not agent_id:
        raise ValueError("guard_tool requires an agent_id")
    if getattr(tool, _GUARD_MARKER, False):
        return tool
    guarded = copy.copy(tool)
    guarded.__class__ = _guarded_class(type(tool))
    guarded._execlave_exe = exe
    guarded._execlave_agent_id = agent_id
    guarded._execlave_user_id = user_id
    guarded._execlave_scan_outputs = scan_tool_outputs
    setattr(guarded, _GUARD_MARKER, True)
    return guarded


def guard_tools(
    tools: Iterable[Any],
    exe: Execlave,
    *,
    agent_id: str,
    user_id: str | None = None,
    scan_tool_outputs: bool = True,
) -> list[Any]:
    """:func:`guard_tool` for each tool, e.g. ``FunctionAgent(tools=guard_tools(...))``."""
    return [
        guard_tool(t, exe, agent_id=agent_id, user_id=user_id, scan_tool_outputs=scan_tool_outputs)
        for t in tools
    ]


__all__ = ["ExeclaveLlamaIndexHandler", "guard_tool", "guard_tools"]

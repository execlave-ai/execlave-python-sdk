"""
OpenAI Agents SDK integration (openai-agents >= 0.18).

Enforcement uses the SDK's guardrails, the only hooks whose decision the
Runner obeys::

    from agents import Agent, Runner, set_trace_processors
    from execlave import Execlave
    from execlave.integrations.openai_agents import (
        ExeclaveTracingProcessor,
        execlave_input_guardrail,
        guard_agent_tools,
    )

    exe = Execlave()  # reads EXECLAVE_API_KEY
    agent = Agent(
        name="support",
        tools=[issue_refund],
        input_guardrails=[execlave_input_guardrail(exe, agent_id="support-bot")],
    )
    guard_agent_tools(agent, exe, agent_id="support-bot")
    set_trace_processors([ExeclaveTracingProcessor(exe, agent_id="support-bot")])

* :func:`execlave_tool_guardrail` / :func:`guard_agent_tools`: a tool input
  guardrail on every function tool. Before the tool runs, Execlave decides:
  warn or monitor (the tool runs, the warning is logged); block, including
  the kill switch (the tool does not run, and the model receives
  "Execlave policy blocked this tool call: <reason>" in place of its output;
  ``on_refusal="raise"`` halts the run with
  ``ToolInputGuardrailTripwireTriggered`` instead); require_approval (the
  call waits for the reviewer through the client's existing approval flow,
  in a worker thread, then runs or is refused). Tool guardrails apply to
  function tools only, not to hosted tools (web search, file search,
  computer use) or MCP servers' tools.
* :func:`execlave_input_guardrail`: checks the agent's input before the
  model sees it (``run_in_parallel=False``). A refusal trips the guardrail
  and the run raises ``InputGuardrailTripwireTriggered``.

Outages follow the client's ``enforcement_on_outage``: ``fail_open`` (the
default) lets the call run and reports the bypass; ``fail_closed`` refuses.

:class:`ExeclaveTracingProcessor` maps each ``agent_span``,
``generation_span``, ``function_span``, ``handoff_span`` and
``guardrail_span`` into an Execlave span. It traces only. Its ``enforce``
option is deprecated and off by default: the Agents SDK catches every
exception a tracing processor raises (``agents/tracing/provider.py``), so a
refusal raised from a span callback never stopped anything.
"""

from __future__ import annotations

import asyncio
import json
import logging
import warnings
from typing import Any, Literal

from ..client import Execlave
from ..errors import EnforcementHaltError
from ..instrumentation.spans import (
    SPAN_KIND_AGENT,
    SPAN_KIND_GUARDRAIL,
    SPAN_KIND_HANDOFF,
    SPAN_KIND_LLM,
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
from ._tool_guard import check_input, check_tool_call, check_tool_output

logger = logging.getLogger("Execlave.openai_agents")


def _import_base_processor() -> type:
    """Soft-import ``TracingProcessor`` from the openai-agents SDK."""
    try:
        from agents.tracing.processor_interface import TracingProcessor  # type: ignore
        return TracingProcessor
    except ImportError:
        try:
            from agents.tracing import TracingProcessor  # type: ignore
            return TracingProcessor
        except ImportError as exc:
            raise ImportError(
                "openai-agents is not installed. Install it with: "
                "pip install 'execlave-sdk[openai-agents]' "
                "(or: pip install openai-agents)"
            ) from exc


_BaseTracingProcessor = _import_base_processor()


# Mapping from Agents-SDK span type names to Execlave span kinds.
# Names come from the SDK's public span-data classes; we key on
# ``type(span_data).__name__`` to stay version-tolerant.
_KIND_MAP: dict[str, str] = {
    "AgentSpanData": SPAN_KIND_AGENT,
    "GenerationSpanData": SPAN_KIND_LLM,
    "ResponseSpanData": SPAN_KIND_LLM,
    "FunctionSpanData": SPAN_KIND_TOOL,
    "HandoffSpanData": SPAN_KIND_HANDOFF,
    "GuardrailSpanData": SPAN_KIND_GUARDRAIL,
    "CustomSpanData": SPAN_KIND_AGENT,
}


class ExeclaveTracingProcessor(_BaseTracingProcessor):  # type: ignore[misc,valid-type]
    """Bridges OpenAI Agents SDK spans into the Execlave span tree."""

    def __init__(
        self,
        exe: Execlave,
        *,
        agent_id: str,
        enforce: bool = False,
        session_id: str | None = None,
        user_id: str | None = None,
    ):
        if exe is None:
            raise ValueError("ExeclaveTracingProcessor requires an Execlave client")
        if not agent_id:
            raise ValueError("ExeclaveTracingProcessor requires an agent_id")
        if enforce:
            warnings.warn(
                "ExeclaveTracingProcessor(enforce=True) is deprecated and cannot block: the "
                "Agents SDK catches every exception a tracing processor raises. It only "
                "records decisions. Use execlave_input_guardrail and guard_agent_tools "
                "(execlave.integrations.openai_agents) to enforce.",
                DeprecationWarning,
                stacklevel=2,
            )
        self._exe = exe
        self._agent_id = agent_id
        self._enforce = enforce
        self._session_id = session_id
        self._user_id = user_id
        self._tree = get_span_tree(exe)
        # openai-agents span-id (str) -> our Span
        self._spans: dict[str, Span] = {}
        # Span IDs whose input was already enforced, or that descend from such a
        # span. Prevents double-gating an agent's input when both the agent span
        # and a nested generation span carry the same prompt.
        self._enforced_spans: set[str] = set()

    # ------------------------------------------------------------------
    # Enforcement
    # ------------------------------------------------------------------
    def _enforce_tool(self, tool_name: str, args: Any) -> None:
        if not self._enforce:
            return
        try:
            # `input` (truncate_for_classifier) truncates at 4000 chars. The
            # certificate's digest must cover the WHOLE sealed action context,
            # so the untruncated args go in metadata too.
            enforce_policy_bound(
                self._exe,
                self._agent_id,
                truncate_for_classifier(args) or f"tool:{tool_name}",
                tools=[tool_name],
                tool_calls=[tool_call_of(tool_name, args)],
                metadata=seal_metadata_entry("toolArguments", args),
                user_id=self._user_id,
                # Data-flow rules are scoped by session (G-W5-2).
                **({"session_id": self._session_id} if self._session_id else {}),
            )
        except EnforcementHaltError:
            raise
        except Exception as err:
            stop_if_check_failed(self._exe, err, f"the tool call {tool_name}")
            logger.warning("enforce_policy failed (non-fatal)", exc_info=True)

    def _enforce_input(self, input_: Any) -> None:
        """Enforce policy on an agent/model input span. Without this the agent's
        own prompt -- where injection actually arrives -- is only traced, never
        gated; tool calls alone were enforced before."""
        if not self._enforce:
            return
        text = truncate_for_classifier(input_)
        if not text:
            return
        try:
            enforce_policy_bound(
                self._exe,
                self._agent_id,
                text,
                metadata=seal_metadata_entry("agentInput", input_),
                user_id=self._user_id,
                # Data-flow rules are scoped by session (G-W5-2).
                **({"session_id": self._session_id} if self._session_id else {}),
            )
        except EnforcementHaltError:
            raise
        except Exception as err:
            stop_if_check_failed(self._exe, err, "the agent input")
            logger.warning("enforce_policy failed (non-fatal)", exc_info=True)

    # ------------------------------------------------------------------
    # TracingProcessor interface
    # ------------------------------------------------------------------
    def on_trace_start(self, trace: Any) -> None:  # noqa: D401 — interface
        return None

    def on_trace_end(self, trace: Any) -> None:  # noqa: D401 — interface
        return None

    def on_span_start(self, span: Any) -> None:
        try:
            self._start_span(span)
        except EnforcementHaltError:
            raise
        except Exception:
            logger.warning("on_span_start failed", exc_info=True)

    def on_span_end(self, span: Any) -> None:
        try:
            self._end_span(span)
        except Exception:
            logger.warning("on_span_end failed", exc_info=True)

    def shutdown(self) -> None:  # noqa: D401 — interface
        try:
            self._exe.flush()
        except Exception:  # pragma: no cover
            logger.debug("flush on shutdown failed", exc_info=True)

    def force_flush(self) -> None:  # noqa: D401 — interface
        try:
            self._exe.flush()
        except Exception:  # pragma: no cover
            logger.debug("force_flush failed", exc_info=True)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _start_span(self, span: Any) -> None:
        span_id = _get_attr(span, "span_id") or _get_attr(span, "id")
        if span_id is None:
            return
        parent_id = _get_attr(span, "parent_id")
        span_data = _get_attr(span, "span_data")
        kind = _KIND_MAP.get(type(span_data).__name__ if span_data else "", SPAN_KIND_AGENT)
        name = _span_name(span_data) or kind

        # Enforcement happens before we open the span so a block aborts the SDK
        # run without producing an orphaned span.
        covered = bool(parent_id) and parent_id in self._enforced_spans
        if kind == SPAN_KIND_TOOL:
            # Tool calls are always gated (the specific tool is the subject).
            tool_name = name
            args = _get_attr(span_data, "input") or _get_attr(span_data, "arguments")
            self._enforce_tool(tool_name, args)
        elif kind in (SPAN_KIND_AGENT, SPAN_KIND_LLM):
            # The agent's own input / the model prompt. Gate it once — the first
            # input-bearing span in a run — and mark descendants covered so a
            # nested generation span carrying the same prompt is not re-gated.
            input_ = _get_attr(span_data, "input")
            if input_ is not None and not covered:
                self._enforce_input(input_)
                self._enforced_spans.add(span_id)
        if covered:
            # Propagate coverage down regardless of kind.
            self._enforced_spans.add(span_id)

        parent_span = self._spans.get(parent_id) if parent_id else None
        our_span = self._tree.start(
            kind=kind,
            name=name,
            parent=parent_span,
            agent_id=self._agent_id,
            session_id=self._session_id,
            user_id=self._user_id,
            metadata={"openaiAgentsSpanId": span_id},
        )
        input_ = _get_attr(span_data, "input")
        if input_ is not None:
            our_span.set_input(input_)
        model = _get_attr(span_data, "model")
        if model:
            our_span.set_model(model)
        self._spans[span_id] = our_span

    def _end_span(self, span: Any) -> None:
        span_id = _get_attr(span, "span_id") or _get_attr(span, "id")
        if span_id is None:
            return
        self._enforced_spans.discard(span_id)
        our_span = self._spans.pop(span_id, None)
        if our_span is None:
            return
        span_data = _get_attr(span, "span_data")
        # The SDK fills a span's data while the span is open (a function
        # span's input, a generation span's input and model are set after
        # it starts), so read them again now that it has ended.
        input_ = _get_attr(span_data, "input")
        if input_ is not None:
            try:
                our_span.set_input(input_)
            except Exception:  # pragma: no cover
                logger.debug("set_input failed", exc_info=True)
        model = _get_attr(span_data, "model")
        if model:
            our_span.set_model(model)
        output = _get_attr(span_data, "output")
        if output is not None:
            try:
                our_span.set_output(output)
            except Exception:  # pragma: no cover
                logger.debug("set_output failed", exc_info=True)
        usage = _get_attr(span_data, "usage")
        if isinstance(usage, dict):
            p = usage.get("prompt_tokens") or usage.get("input_tokens")
            c = usage.get("completion_tokens") or usage.get("output_tokens")
            if isinstance(p, int) and isinstance(c, int):
                our_span.set_tokens(p, c)
        error = _get_attr(span, "error")
        if error:
            our_span.finish(
                status="error",
                error_message=truncate_for_classifier(error),
                error_type=type(error).__name__,
            )
        else:
            our_span.finish(status="success")


# ----------------------------------------------------------------------
# Defensive getters — span-data shape varies across SDK versions.
# ----------------------------------------------------------------------
def _get_attr(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    # Pydantic model / dataclass / plain attribute
    val = getattr(obj, name, None)
    if val is not None:
        return val
    # Dict-like
    if isinstance(obj, dict):
        return obj.get(name)
    return None


def _span_name(span_data: Any) -> str | None:
    if span_data is None:
        return None
    for attr in ("name", "tool_name", "function_name", "agent_name", "model"):
        val = _get_attr(span_data, attr)
        if isinstance(val, str) and val:
            return val
    return None




# ----------------------------------------------------------------------
# Enforcement: guardrails (openai-agents >= 0.18)
# ----------------------------------------------------------------------
_GUARDRAIL_MARKER = "_execlave_guardrail"


def _tool_arguments(raw: Any) -> Any:
    """The SDK passes tool arguments as the model's raw JSON string."""
    if isinstance(raw, str) and raw:
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def execlave_tool_guardrail(
    exe: Execlave,
    *,
    agent_id: str,
    user_id: str | None = None,
    on_refusal: Literal["message", "raise"] = "message",
) -> Any:
    """A ``ToolInputGuardrail`` that checks each function tool call against
    Execlave policy before the tool runs. Attach it with
    ``function_tool(..., tool_input_guardrails=[...])`` or to every tool of an
    agent with :func:`guard_agent_tools`.

    ``on_refusal="message"`` (default) rejects the call and gives the model
    the reason in place of the output; ``"raise"`` halts the run with
    ``ToolInputGuardrailTripwireTriggered``.
    """
    if exe is None:
        raise ValueError("execlave_tool_guardrail requires an Execlave client")
    if not agent_id:
        raise ValueError("execlave_tool_guardrail requires an agent_id")
    if on_refusal not in ("message", "raise"):
        raise ValueError("on_refusal must be 'message' or 'raise'")
    try:
        from agents.tool_guardrails import (  # type: ignore
            ToolGuardrailFunctionOutput,
            ToolInputGuardrail,
        )
    except ImportError as exc:
        raise ImportError(
            "Tool guardrails need openai-agents>=0.18: pip install 'execlave-sdk[openai-agents]'"
        ) from exc

    async def execlave_policy(data: Any) -> Any:
        ctx = data.context
        name = str(getattr(ctx, "tool_name", None) or "tool")
        arguments = _tool_arguments(getattr(ctx, "tool_arguments", None))
        # A blocking HTTP call, and a require_approval decision waits for a
        # human: keep it off the event loop.
        decision = await asyncio.to_thread(
            check_tool_call, exe, agent_id, name, arguments, user_id=user_id
        )
        if decision.allowed:
            info = {"warnings": decision.warnings} if decision.warnings else None
            return ToolGuardrailFunctionOutput.allow(output_info=info)
        info = {"message": decision.message}
        if on_refusal == "raise":
            return ToolGuardrailFunctionOutput.raise_exception(output_info=info)
        return ToolGuardrailFunctionOutput.reject_content(decision.message or "", output_info=info)

    guardrail = ToolInputGuardrail(guardrail_function=execlave_policy, name="execlave_policy")
    setattr(guardrail, _GUARDRAIL_MARKER, True)
    return guardrail


def execlave_tool_output_guardrail(
    exe: Execlave,
    *,
    agent_id: str,
    user_id: str | None = None,
    on_refusal: Literal["message", "raise"] = "message",
) -> Any:
    """A ``ToolOutputGuardrail`` that scans each function tool's output
    against Execlave policy (``tool_output_scan``) before the model sees it.
    A blocked output is replaced by the reason (``on_refusal="message"``,
    default) or halts the run with ``ToolOutputGuardrailTripwireTriggered``
    (``"raise"``). Attach it with ``function_tool(...,
    tool_output_guardrails=[...])`` or with :func:`guard_agent_tools`."""
    if exe is None:
        raise ValueError("execlave_tool_output_guardrail requires an Execlave client")
    if not agent_id:
        raise ValueError("execlave_tool_output_guardrail requires an agent_id")
    if on_refusal not in ("message", "raise"):
        raise ValueError("on_refusal must be 'message' or 'raise'")
    try:
        from agents.tool_guardrails import (  # type: ignore
            ToolGuardrailFunctionOutput,
            ToolOutputGuardrail,
        )
    except ImportError as exc:
        raise ImportError(
            "Tool guardrails need openai-agents>=0.18: pip install 'execlave-sdk[openai-agents]'"
        ) from exc

    async def execlave_output_policy(data: Any) -> Any:
        ctx = data.context
        name = str(getattr(ctx, "tool_name", None) or "tool")
        arguments = _tool_arguments(getattr(ctx, "tool_arguments", None))
        decision = await asyncio.to_thread(
            check_tool_output, exe, agent_id, name, arguments, data.output, user_id=user_id
        )
        if decision.allowed:
            info = {"warnings": decision.warnings} if decision.warnings else None
            return ToolGuardrailFunctionOutput.allow(output_info=info)
        info = {"message": decision.message}
        if on_refusal == "raise":
            return ToolGuardrailFunctionOutput.raise_exception(output_info=info)
        return ToolGuardrailFunctionOutput.reject_content(decision.message or "", output_info=info)

    guardrail = ToolOutputGuardrail(guardrail_function=execlave_output_policy, name="execlave_output_policy")
    setattr(guardrail, _GUARDRAIL_MARKER, True)
    return guardrail


def guard_agent_tools(
    agent: Any,
    exe: Execlave,
    *,
    agent_id: str,
    user_id: str | None = None,
    on_refusal: Literal["message", "raise"] = "message",
    scan_tool_outputs: bool = True,
) -> Any:
    """Add :func:`execlave_tool_guardrail` (and, unless
    ``scan_tool_outputs=False``, :func:`execlave_tool_output_guardrail`) to
    every function tool of ``agent`` (its ``tools`` list; handoff targets are
    agents of their own and need their own call). Idempotent per tool.
    Returns the agent.

    Tool objects are shared wherever they are used: a tool already guarded
    for one agent keeps that guardrail (and its ``agent_id``)."""
    from agents import FunctionTool  # type: ignore

    guardrail = execlave_tool_guardrail(exe, agent_id=agent_id, user_id=user_id, on_refusal=on_refusal)
    output_guardrail = (
        execlave_tool_output_guardrail(exe, agent_id=agent_id, user_id=user_id, on_refusal=on_refusal)
        if scan_tool_outputs
        else None
    )
    for tool in getattr(agent, "tools", None) or []:
        if not isinstance(tool, FunctionTool):
            continue
        existing = list(getattr(tool, "tool_input_guardrails", None) or [])
        if not any(getattr(g, _GUARDRAIL_MARKER, False) for g in existing):
            tool.tool_input_guardrails = [*existing, guardrail]
        if output_guardrail is not None:
            outputs = list(getattr(tool, "tool_output_guardrails", None) or [])
            if not any(getattr(g, _GUARDRAIL_MARKER, False) for g in outputs):
                tool.tool_output_guardrails = [*outputs, output_guardrail]
    return agent


def execlave_input_guardrail(
    exe: Execlave,
    *,
    agent_id: str,
    user_id: str | None = None,
) -> Any:
    """An ``InputGuardrail`` that checks the agent's input against Execlave
    policy before the model runs (``run_in_parallel=False``). A refusal trips
    it: ``Runner.run`` raises ``InputGuardrailTripwireTriggered``, whose
    ``guardrail_result.output.output_info["message"]`` holds the reason."""
    if exe is None:
        raise ValueError("execlave_input_guardrail requires an Execlave client")
    if not agent_id:
        raise ValueError("execlave_input_guardrail requires an agent_id")
    from agents import GuardrailFunctionOutput, InputGuardrail  # type: ignore

    async def execlave_input_policy(context: Any, agent: Any, agent_input: Any) -> Any:
        decision = await asyncio.to_thread(
            check_input, exe, agent_id, agent_input, user_id=user_id
        )
        info = {"message": decision.message, "warnings": decision.warnings}
        return GuardrailFunctionOutput(output_info=info, tripwire_triggered=not decision.allowed)

    return InputGuardrail(
        guardrail_function=execlave_input_policy,
        name="execlave_input_policy",
        run_in_parallel=False,
    )


__all__ = [
    "ExeclaveTracingProcessor",
    "execlave_input_guardrail",
    "execlave_tool_guardrail",
    "execlave_tool_output_guardrail",
    "guard_agent_tools",
]

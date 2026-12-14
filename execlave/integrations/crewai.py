"""
CrewAI auto-instrumentation.

Usage::

    from crewai import Crew, Agent, Task
    from execlave import Execlave
    from execlave.integrations.crewai import instrument_crew

    exe = Execlave(api_key="...")
    crew = Crew(agents=[...], tasks=[...])
    instrument_crew(crew, exe, agent_id="my-crew")
    result = crew.kickoff()

Supported: CrewAI 1.10 and later (the ``crewai`` extra pins ``>=1.10,<2``).
``instrument_crew`` registers a ``before_tool_call`` hook (CrewAI's tool-hook
API, present since 1.5.0 and applied to native function calling since
1.10.0), so every tool call of the instrumented crew is checked against
Execlave policy BEFORE it runs:

* allowed, or allowed with warnings: the tool runs;
* refused (block mode, the kill switch, a denied or expired approval, or an
  outage under ``enforcement_on_outage="fail_closed"``): the tool does NOT
  run. The agent receives "Execlave policy blocked this tool call: <reason>"
  in place of the tool's result where CrewAI passes refused calls to
  after-hooks (1.15 does on every path); otherwise it receives CrewAI's own
  "Tool execution blocked by hook. Tool: <name>". Either way it can tell the
  user or try something else;
* held for approval (require_approval): the hook waits for the reviewer's
  decision through the client's existing approval flow, then runs or refuses.

Unsupported: CrewAI below 1.10. There the integration falls back to
``step_callback``, which CrewAI calls AFTER a step's tool has run, so a
refusal cannot stop the call; and CrewAI 0.x catches the raised refusal and
retries the whole task (``max_retry_limit``), so the tool can run again. A
warning is logged once when this fallback is used.

``step_callback`` and ``task_callback`` also record spans (tracing). They are
chained in front of any callbacks the user set, never replacing them.

A ``_execlave_instrumented`` marker is set on the crew the first time
``instrument_crew`` runs so the helper is idempotent.
"""

from __future__ import annotations

import logging
import threading
import weakref
from typing import Any, Callable

from ..client import Execlave
from ..errors import EnforcementHaltError
from ..instrumentation.spans import (
    SPAN_KIND_AGENT,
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
from ._tool_guard import check_tool_call, check_tool_output

logger = logging.getLogger("Execlave.crewai")

# CrewAI applies before_tool_call hooks to every tool path from this version.
_PRE_EXECUTION_MIN_VERSION = (1, 10)

_MARKER = "_execlave_instrumented"


def instrument_crew(
    crew: Any,
    exe: Execlave,
    *,
    agent_id: str,
    enforce: bool = True,
    session_id: str | None = None,
    user_id: str | None = None,
    scan_tool_outputs: bool = True,
) -> Any:
    """Attach Execlave instrumentation to a CrewAI ``Crew`` instance.

    Idempotent: calling twice on the same crew is a no-op.

    With the tool hooks (CrewAI 1.10+), each tool's output is also scanned
    (``tool_output_scan``) before the agent sees it: a blocked output is
    replaced by "Execlave policy blocked this tool output: <reason>". Pass
    ``scan_tool_outputs=False`` to skip the scan.

    Returns the same crew for fluent chaining.
    """
    if crew is None:
        raise ValueError("instrument_crew: crew must not be None")
    if exe is None:
        raise ValueError("instrument_crew: exe must not be None")
    if not agent_id:
        raise ValueError("instrument_crew: agent_id is required")

    if getattr(crew, _MARKER, False):
        logger.debug("crew already instrumented — skipping")
        return crew

    tree = get_span_tree(exe)

    # Pre-execution enforcement through CrewAI's tool hooks when available;
    # otherwise the step_callback below enforces after the step (fallback).
    guard: _CrewGuard | None = None
    if enforce:
        guard = _install_tool_guard(crew, exe, agent_id, user_id, scan_tool_outputs, session_id)
    enforce_after_step = enforce and guard is None

    # --- step_callback: fires after every step in an agent's thought loop.
    def _step_callback(step: Any) -> None:
        try:
            _record_step(tree, exe, step, agent_id, enforce_after_step, session_id, user_id)
        except EnforcementHaltError:
            raise
        except Exception:
            logger.warning("crewai step_callback failed", exc_info=True)

    # --- task_callback: fires after each task completes.
    def _task_callback(task_output: Any) -> None:
        try:
            _record_task(tree, exe, task_output, agent_id, session_id, user_id)
        except Exception:
            logger.warning("crewai task_callback failed", exc_info=True)

    # Chain rather than replace — preserve user-supplied callbacks.
    _chain_callback(crew, "step_callback", _step_callback)
    _chain_callback(crew, "task_callback", _task_callback)

    # Crew also exposes a list of Agent objects each with their own
    # step_callback. Instrument them too so tool calls from sub-agents
    # are captured.
    for inner in getattr(crew, "agents", []) or []:
        _chain_callback(inner, "step_callback", _step_callback)

    try:
        setattr(crew, _MARKER, True)
    except Exception:  # pragma: no cover — pydantic frozen?
        logger.debug("could not set instrumented marker; double-wrap guard inactive")

    return crew


# ----------------------------------------------------------------------
# Internal: pre-execution tool guard (CrewAI >= 1.10)
# ----------------------------------------------------------------------
class _CrewGuard:
    """Policy check for the tool calls of one instrumented crew."""

    def __init__(
        self,
        exe: Execlave,
        agent_id: str,
        user_id: str | None = None,
        scan_tool_outputs: bool = True,
        session_id: str | None = None,
    ) -> None:
        self._exe = exe
        self._agent_id = agent_id
        self._user_id = user_id
        self._session_id = session_id
        self._scan_tool_outputs = scan_tool_outputs
        self._lock = threading.Lock()
        # tool name -> refusal message, handed from the before hook to the
        # after hook that replaces CrewAI's generic "blocked by hook" result.
        self._refusals: dict[str, str] = {}

    def check(self, tool_name: str, tool_input: Any) -> bool:
        """Return True to let the tool run, False to refuse it. Never raises:
        CrewAI ignores (and then runs the tool past) any hook exception other
        than its own abort signal, so a refusal must be a return value."""
        with self._lock:
            self._refusals.pop(tool_name, None)
        decision = check_tool_call(
            self._exe,
            self._agent_id,
            tool_name,
            tool_input,
            user_id=self._user_id,
            session_id=self._session_id,
        )
        if not decision.allowed and decision.message:
            with self._lock:
                self._refusals[tool_name] = decision.message
        return decision.allowed

    def refusal_for(self, tool_name: str) -> str | None:
        with self._lock:
            return self._refusals.pop(tool_name, None)

    def scan_output(self, tool_name: str, tool_input: Any, output: Any) -> str | None:
        """The text to show the agent in place of a blocked tool output, or
        None to keep the output. Never raises (see :meth:`check`)."""
        if not self._scan_tool_outputs:
            return None
        decision = check_tool_output(
            self._exe, self._agent_id, tool_name, tool_input, output, user_id=self._user_id
        )
        return None if decision.allowed else (decision.message or "Execlave policy blocked this tool output")


# id(crew) / id(agent) -> guard. One global CrewAI hook pair serves every
# instrumented crew; a crew that was never instrumented is left alone.
_GUARDS: dict[int, _CrewGuard] = {}
_GUARDS_LOCK = threading.Lock()
_HOOKS_REGISTERED = False
_FALLBACK_WARNED = False


def _crewai_version() -> tuple[int, ...] | None:
    try:
        from importlib.metadata import version

        parts = version("crewai").split(".")[:2]
        return tuple(int("".join(ch for ch in p if ch.isdigit()) or 0) for p in parts)
    except Exception:
        return None


def _guard_for(ctx: Any) -> _CrewGuard | None:
    with _GUARDS_LOCK:
        for owner in (getattr(ctx, "crew", None), getattr(ctx, "agent", None)):
            if owner is not None:
                guard = _GUARDS.get(id(owner))
                if guard is not None:
                    return guard
    return None


def _before_tool_call(ctx: Any) -> bool | None:
    guard = _guard_for(ctx)
    if guard is None:
        return None
    tool_name = str(getattr(ctx, "tool_name", None) or "tool")
    return None if guard.check(tool_name, getattr(ctx, "tool_input", None)) else False


def _after_tool_call(ctx: Any) -> str | None:
    guard = _guard_for(ctx)
    if guard is None:
        return None
    tool_name = str(getattr(ctx, "tool_name", None) or "tool")
    result = getattr(ctx, "tool_result", None)
    # CrewAI runs after-hooks on a refused call too (from 1.10) and shows the
    # agent "Tool execution blocked by hook". Replace exactly that text with
    # the reason.
    if "blocked by hook" in str(result or ""):
        return guard.refusal_for(tool_name)
    # A real tool result: scan it before the agent sees it.
    return guard.scan_output(tool_name, getattr(ctx, "tool_input", None), result)


def _install_tool_guard(
    crew: Any,
    exe: Execlave,
    agent_id: str,
    user_id: str | None = None,
    scan_tool_outputs: bool = True,
    session_id: str | None = None,
) -> _CrewGuard | None:
    """Register the crew (and its agents) with the global tool hooks. Returns
    None when this CrewAI cannot enforce before a tool runs."""
    global _HOOKS_REGISTERED, _FALLBACK_WARNED
    version = _crewai_version()
    hooks: Any = None
    if version is not None and version >= _PRE_EXECUTION_MIN_VERSION:
        try:
            import crewai.hooks as hooks  # type: ignore[no-redef]
        except ImportError:
            hooks = None
    if hooks is None:
        if not _FALLBACK_WARNED:
            _FALLBACK_WARNED = True
            logger.warning(
                "CrewAI %s is not supported by execlave-sdk (needs crewai>=1.10): "
                "it has no pre-execution tool hooks, so Execlave can only check a "
                "tool call after it has run, and CrewAI 0.x retries the task after "
                "a refusal. Upgrade CrewAI to stop tool calls before they run.",
                ".".join(map(str, version)) if version else "(unknown version)",
            )
        return None

    guard = _CrewGuard(exe, agent_id, user_id, scan_tool_outputs, session_id)
    owners = [crew, *(getattr(crew, "agents", []) or [])]
    with _GUARDS_LOCK:
        for owner in owners:
            _GUARDS[id(owner)] = guard
            # Drop the entry when the object is collected, so a later object
            # that reuses the id is never mistaken for an instrumented one.
            try:
                weakref.finalize(owner, _forget, id(owner), guard)
            except TypeError:  # pragma: no cover - object without weakref support
                logger.debug("crew object %r is not weak-referenceable", owner)
        if not _HOOKS_REGISTERED:
            hooks.register_before_tool_call_hook(_before_tool_call)
            hooks.register_after_tool_call_hook(_after_tool_call)
            _HOOKS_REGISTERED = True
    return guard


def _forget(owner_id: int, guard: _CrewGuard) -> None:
    with _GUARDS_LOCK:
        if _GUARDS.get(owner_id) is guard:
            del _GUARDS[owner_id]


def uninstrument_crew(crew: Any) -> None:
    """Stop enforcing on a crew instrumented with :func:`instrument_crew`.
    Tracing callbacks stay attached."""
    with _GUARDS_LOCK:
        _GUARDS.pop(id(crew), None)
        for inner in getattr(crew, "agents", []) or []:
            _GUARDS.pop(id(inner), None)


# ----------------------------------------------------------------------
# Internal: chaining + recording
# ----------------------------------------------------------------------
def _chain_callback(obj: Any, attr: str, new_cb: Callable[[Any], None]) -> None:
    existing = getattr(obj, attr, None)
    if existing is None:
        try:
            setattr(obj, attr, new_cb)
        except Exception:
            logger.debug("could not set %s on %r", attr, obj, exc_info=True)
        return

    def chained(payload: Any) -> None:
        try:
            new_cb(payload)
        except EnforcementHaltError:
            raise
        except Exception:
            logger.debug("execlave %s failed", attr, exc_info=True)
        try:
            existing(payload)
        except Exception:
            logger.debug("user-provided %s raised", attr, exc_info=True)

    try:
        setattr(obj, attr, chained)
    except Exception:
        logger.debug("could not chain %s on %r", attr, obj, exc_info=True)


def _record_step(
    tree: Any,
    exe: Execlave,
    step: Any,
    agent_id: str,
    enforce: bool,
    session_id: str | None,
    user_id: str | None,
) -> None:
    """Record a single step in the agent loop.

    CrewAI step objects vary in shape; we do attribute detection rather
    than structural assumptions."""
    tool = getattr(step, "tool", None)
    tool_input = getattr(step, "tool_input", None)
    kind = SPAN_KIND_TOOL if tool else SPAN_KIND_AGENT
    name = str(tool) if tool else "step"

    if kind == SPAN_KIND_TOOL and enforce and tool:
        try:
            # `input` (truncate_for_classifier) is a bounded view for
            # policy/classifier read. The certificate's digest must cover
            # the WHOLE sealed action context, so the untruncated tool
            # input goes in metadata too -- this adapter previously called
            # exe.enforce_policy directly with no metadata at all, so a
            # require_approval certificate for a CrewAI tool call bound to
            # nothing but a str()'d, unbounded-but-untruncated input string.
            enforce_policy_bound(
                exe,
                agent_id,
                truncate_for_classifier(tool_input) or f"tool:{tool}",
                tools=[str(tool)],
                tool_calls=[tool_call_of(str(tool), tool_input)],
                metadata=seal_metadata_entry("toolInput", tool_input),
                user_id=user_id,
                # Data-flow rules are scoped by session (G-W5-2).
                **({"session_id": session_id} if session_id else {}),
            )
        except EnforcementHaltError:
            raise
        except Exception as err:
            stop_if_check_failed(exe, err, f"the CrewAI tool call {tool}")
            logger.warning("enforce_policy failed (non-fatal)", exc_info=True)

    span: Span = tree.start(
        kind=kind,
        name=name,
        agent_id=agent_id,
        session_id=session_id,
        user_id=user_id,
        metadata={"crewaiStep": True},
    )
    if tool_input is not None:
        span.set_input(tool_input)
    output = getattr(step, "output", None) or getattr(step, "result", None)
    if output is not None:
        span.set_output(output)
    span.finish("success")


def _record_task(
    tree: Any,
    exe: Execlave,
    task_output: Any,
    agent_id: str,
    session_id: str | None,
    user_id: str | None,
) -> None:
    """Record a completed task as an agent-level span."""
    description = (
        getattr(task_output, "description", None)
        or getattr(task_output, "task", None)
        or "task"
    )
    span: Span = tree.start(
        kind=SPAN_KIND_AGENT,
        name=str(description)[:80],
        agent_id=agent_id,
        session_id=session_id,
        user_id=user_id,
        metadata={"crewaiTask": True},
    )
    raw = getattr(task_output, "raw", None) or getattr(task_output, "output", None)
    if raw is not None:
        span.set_output(raw)
    span.finish("success")

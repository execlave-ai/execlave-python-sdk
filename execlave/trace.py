"""Trace object for recording execution details."""

import dataclasses
import json
import time
import uuid
from datetime import date, datetime
from typing import Any, Literal

# Bounds for converting a framework object into JSON for the trace payload.
_JSON_MAX_DEPTH = 20


def _json_safe(value: Any, depth: int = 0, seen: frozenset = frozenset()) -> Any:
    """Return ``value`` as something ``json.dumps`` accepts.

    Framework integrations hand traces their native objects (a LangChain
    ``AIMessage``, a LlamaIndex ``CompletionResponse``, a Pydantic model). The
    trace batch is sent with ``requests``' ``json=``, which raises
    ``TypeError`` on any such object and so fails the WHOLE batch, every
    trace in it. Convert instead: Pydantic models through ``model_dump``,
    dataclasses through their fields, anything else as its string form.
    Cycle-safe and depth-bounded.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        # allow_nan=False in requests: NaN and infinities are not JSON.
        return value if value == value and value not in (float("inf"), float("-inf")) else str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return f"<bytes:{len(value)}>"
    if depth >= _JSON_MAX_DEPTH:
        return str(value)
    marker = id(value)
    if marker in seen:
        return "<circular>"
    branch = seen | {marker}
    if isinstance(value, dict):
        return {
            (k if isinstance(k, str) else str(k)): _json_safe(v, depth + 1, branch)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v, depth + 1, branch) for v in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _json_safe(model_dump(mode="json"), depth + 1, branch)
        except Exception:
            pass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        try:
            return _json_safe(dataclasses.asdict(value), depth + 1, branch)
        except Exception:
            pass
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)

# Python-style keys accepted in effect_evidence, and the names the API uses.
_EFFECT_EVIDENCE_KEYS = {
    "basis": "basis",
    "acknowledgement_id": "acknowledgementId",
    "acknowledgementId": "acknowledgementId",
    "effect_ref": "effectRef",
    "effectRef": "effectRef",
    "confirmed_at": "confirmedAt",
    "confirmedAt": "confirmedAt",
    "detail": "detail",
}


def _wire_effect_evidence(evidence: dict | None) -> dict | None:
    """Convert ``effect_evidence`` to the API's field names.

    An unknown key raises instead of being dropped: evidence that silently
    loses a field would read as weaker than what the caller reported.
    """
    if evidence is None:
        return None
    unknown = [k for k in evidence if k not in _EFFECT_EVIDENCE_KEYS]
    if unknown:
        raise ValueError(
            f"Unknown effect_evidence key(s): {', '.join(sorted(unknown))}. "
            "Allowed: basis, acknowledgement_id, effect_ref, confirmed_at, detail."
        )
    if not evidence.get("basis"):
        raise ValueError("effect_evidence needs a 'basis'")
    return {_EFFECT_EVIDENCE_KEYS[k]: v for k, v in evidence.items() if v is not None}


class Trace:
    """
    Represents a single execution trace.
    
    Used as a context manager or via start_trace() for manual control.
    Collects input, output, model info, tokens, cost, and metadata.
    """

    def __init__(
        self,
        exe: Any,
        agent_id: str | None = None,
        trace_id: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        metadata: dict | None = None,
        tags: list[str] | None = None,
        environment: str | None = None,
        parent_trace_id: str | None = None,
        span_type: str | None = None,
    ):
        self._exe = exe
        self.trace_id = trace_id or f"tr_{uuid.uuid4().hex[:16]}"
        self.agent_id = agent_id
        self.session_id = session_id
        self.user_id = user_id
        self.environment = environment
        self.parent_trace_id = parent_trace_id
        self.span_type = span_type
        self._metadata = metadata or {}
        self._tags = list(tags) if tags else []
        self._input: Any = None
        self._output: Any = None
        self._model_name: str | None = None
        self._input_tokens: int | None = None
        self._output_tokens: int | None = None
        self._cost: float | None = None
        self._status: str = "success"
        self._error_message: str | None = None
        self._error_type: str | None = None
        self._effect_evidence: dict | None = None
        self._start_time: float = time.time()
        self._end_time: float | None = None
        self._duration_ms: int | None = None
        self._finished = False

    def set_input(self, input_data: Any) -> "Trace":
        """Set the input data for this trace."""
        self._input = input_data
        return self

    def set_output(self, output_data: Any) -> "Trace":
        """Set the output data for this trace."""
        self._output = output_data
        return self

    def set_model(self, model_name: str) -> "Trace":
        """Set the model name used in this trace."""
        self._model_name = model_name
        return self

    def set_tokens(
        self,
        input: int | None = None,
        output: int | None = None,
        *,
        prompt: int | None = None,
        completion: int | None = None,
    ) -> "Trace":
        """Set token counts for input/output.

        Accepts either Python-style ``input``/``output`` or JS-SDK-style
        ``prompt``/``completion`` keyword arguments for cross-language parity.
        """
        self._input_tokens = input if input is not None else (prompt if prompt is not None else 0)
        self._output_tokens = output if output is not None else (completion if completion is not None else 0)
        return self

    def set_cost(self, cost_usd: float) -> "Trace":
        """Set the cost in USD for this trace."""
        self._cost = cost_usd
        return self

    def set_duration(self, duration_ms: int) -> "Trace":
        """Override the auto-calculated duration (ms). Chainable."""
        self._duration_ms = duration_ms
        return self

    def add_metadata(self, metadata: dict) -> "Trace":
        """Merge additional metadata into this trace."""
        self._metadata.update(metadata)
        return self

    def add_tags(self, tags: list[str]) -> "Trace":
        """Append tags (deduplicated). Chainable."""
        if not tags:
            return self
        for tag in tags:
            if tag not in self._tags:
                self._tags.append(tag)
        return self

    def finish(
        self,
        status: str = "success",
        error_message: str | None = None,
        error_type: str | None = None,
        effect_evidence: dict | None = None,
    ) -> None:
        """
        Finish the trace and submit it to the buffer.

        ``effect_evidence`` says how you know what you claim about the
        action's effect. ``basis`` is 'read_back' (you read the result back),
        'callback' (the target reported it), 'acknowledgement' (the target
        accepted the request, which is NOT confirmation that it performed it)
        or 'none'. Optional keys: ``acknowledgement_id``, ``effect_ref``,
        ``confirmed_at``, ``detail``; 'read_back' and 'callback' need
        ``effect_ref`` or ``acknowledgement_id``.

        When the target accepted the request but you did not observe the
        effect, report ``status='effect_unconfirmed'`` with the evidence you
        have, and call ``Execlave.resolve_trace`` when you learn more. An agent
        whose outcome strictness is ``strict`` must send 'read_back' or
        'callback' evidence with every ``success``.
        
        Args:
            status: 'success' | 'error' | 'timeout' | 'policy_blocked' |
                    'limit_exceeded' | 'flagged_for_review' |
                    'effect_unconfirmed'
            error_message: Error message if status is 'error'
            error_type: Error type name if status is 'error'
        """
        if self._finished:
            return
        self._finished = True
        self._end_time = time.time()
        self._status = status
        self._error_message = error_message
        self._error_type = error_type
        self._effect_evidence = _wire_effect_evidence(effect_evidence)

        # An error trace must carry a type and message. finish("error", msg) is
        # a documented call and omits the type; older platforms rejected such a
        # trace and, with it, the whole batch. Use the platform's placeholders
        # rather than lose an observed error.
        if self._status == "error":
            self._error_type = (self._error_type or "").strip() or "UnspecifiedError"
            self._error_message = (self._error_message or "").strip() or "No error message provided"

        # Add to the buffer
        self._exe._buffer_trace(self._to_payload())

    def _to_payload(self) -> dict:
        """Convert trace to API payload format, omitting None values."""
        duration_ms = self._duration_ms
        if duration_ms is None and self._end_time:
            duration_ms = int((self._end_time - self._start_time) * 1000)

        total_tokens = None
        if self._input_tokens is not None or self._output_tokens is not None:
            total_tokens = (self._input_tokens or 0) + (self._output_tokens or 0)

        payload = {
            "traceId": self.trace_id,
            "agentId": self.agent_id,
            "sessionId": self.session_id,
            "userId": self.user_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(self._start_time)),
            "durationMs": duration_ms,
            "status": self._status,
            "input": _json_safe(self._input),
            "output": _json_safe(self._output),
            "modelName": self._model_name,
            "promptTokens": self._input_tokens,
            "completionTokens": self._output_tokens,
            "totalTokens": total_tokens,
            "costUsd": self._cost,
            "errorMessage": self._error_message,
            "errorType": self._error_type,
            "environment": self.environment,
            "tags": self._tags if self._tags else None,
            "metadata": _json_safe(self._metadata) if self._metadata else None,
            "parentTraceId": self.parent_trace_id,
            "spanType": self.span_type,
            "effectEvidence": self._effect_evidence,
        }
        # Strip None values to avoid server-side validation issues
        return {k: v for k, v in payload.items() if v is not None}

    def __enter__(self) -> "Trace":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> Literal[False]:
        if exc_type is not None:
            self.finish(
                status="error",
                error_message=str(exc_val),
                error_type=exc_type.__name__,
            )
        elif not self._finished:
            self.finish(status="success")
        return False  # don't suppress exceptions

    def __call__(self, func):
        """
        Allow a Trace to be used as a decorator. ``@exe.trace(session_id=...)``
        returns a Trace; Python then applies it to the decorated function.
        Each invocation gets its own fresh Trace so concurrent calls don't
        clobber each other.
        """
        import functools

        # Capture trace configuration so each invocation gets a fresh Trace.
        exe = self._exe
        agent_id = self.agent_id
        session_id = self.session_id
        user_id = self.user_id
        metadata = self._metadata if self._metadata else None
        tags = list(self._tags) if self._tags else None
        environment = self.environment
        parent_trace_id = self.parent_trace_id
        span_type = self.span_type

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            t = Trace(
                exe,
                agent_id=agent_id,
                session_id=session_id,
                user_id=user_id,
                metadata=metadata,
                tags=tags,
                environment=environment,
                parent_trace_id=parent_trace_id,
                span_type=span_type,
            )
            try:
                result = func(*args, **kwargs)
                t.set_output(result)
                t.finish(status="success")
                return result
            except Exception as e:
                t.finish(
                    status="error",
                    error_message=str(e),
                    error_type=type(e).__name__,
                )
                raise

        # Mark the original Trace as finished so it doesn't get auto-flushed
        # by garbage collection — it was a config carrier, not a real trace.
        self._finished = True
        return wrapper

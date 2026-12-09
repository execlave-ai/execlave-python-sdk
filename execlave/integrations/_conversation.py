"""
Builds the conversation context an enforcement check can carry from a
framework's message list: ``conversation_history`` (multi-turn injection, such
as a crescendo, is only visible across turns) and ``tool_outputs`` (the tool
results about to reach the model, for ``tool_output_scan``). Mirror of the JS
SDK's ``_conversation``.

Understands OpenAI chat messages (dicts or objects with ``role``, ``content``,
``tool_calls``, ``tool_call_id``) and LangChain messages (``type`` human / ai /
system / tool). Trims to the server's limits, because a check the server
refuses (400) fails open, or refuses every call with ``fail_closed``.
"""

from __future__ import annotations

import json
from typing import Any

MAX_TURNS = 50
MAX_CONTENT = 10_000
MAX_OUTPUTS = 100
MAX_NAME = 255

_ROLES = {
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "ai": "assistant",
    "system": "system",
    "developer": "system",
    "tool": "tool",
    "function": "tool",
}


def _get(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _role(message: Any) -> str | None:
    raw = _get(message, "role")
    if not isinstance(raw, str):
        raw = _get(message, "type")
    return _ROLES.get(raw) if isinstance(raw, str) else None


def text_of(content: Any) -> str | None:
    """The text of a message's content: a string, or the text of its parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for part in content:
            text = part if isinstance(part, str) else _get(part, "text")
            if isinstance(text, str) and text:
                parts.append(text)
        return "\n".join(parts) if parts else None
    return None


def last_user_index(messages: Any) -> int:
    """Index of the last user message, or -1."""
    if not isinstance(messages, (list, tuple)):
        return -1
    for i in range(len(messages) - 1, -1, -1):
        if _role(messages[i]) == "user":
            return i
    return -1


def latest_user_text(messages: Any) -> str | None:
    """The text of the last user message, or None."""
    i = last_user_index(messages)
    return text_of(_get(messages[i], "content")) if i >= 0 else None


def conversation_history(messages: Any) -> list[dict] | None:
    """The turns before the last user message (the one a check sends as its
    input): user, assistant and system turns with text, the most recent 50,
    each cut to 10,000 characters. None when there are none."""
    if not isinstance(messages, (list, tuple)):
        return None
    end = last_user_index(messages)
    turns = []
    for message in messages[: end if end >= 0 else len(messages)]:
        role = _role(message)
        text = text_of(_get(message, "content"))
        if not text or role is None or role == "tool":
            continue
        turns.append({"role": role, "content": text[:MAX_CONTENT]})
    recent = turns[-MAX_TURNS:]
    return recent or None


def _parsed(args: Any) -> Any:
    if not isinstance(args, str):
        return args
    try:
        return json.loads(args)
    except ValueError:
        return args


def tool_outputs_from_messages(messages: Any) -> list[dict] | None:
    """The tool results after the last user message (the current turn's tool
    loop, about to reach the model), each named after the call that produced
    it. At most 100. None when there are none."""
    if not isinstance(messages, (list, tuple)):
        return None
    start = last_user_index(messages) + 1
    calls: dict[str, dict] = {}
    outputs: list[dict] = []
    for message in messages[start:]:
        role = _role(message)
        if role == "assistant":
            for call in _get(message, "tool_calls") or []:
                fn = _get(call, "function")
                name = _get(fn, "name") if fn is not None else _get(call, "name")
                call_id = _get(call, "id")
                if isinstance(call_id, str) and isinstance(name, str):
                    args = _get(fn, "arguments") if fn is not None else _get(call, "args")
                    calls[call_id] = {"name": name, "input": _parsed(args)}
        elif role == "tool":
            call = calls.get(_get(message, "tool_call_id"))
            name = str((call or {}).get("name") or _get(message, "name") or "tool")[:MAX_NAME]
            content = _get(message, "content")
            entry: dict[str, Any] = {"name": name, "output": text_of(content) or content}
            if call is not None:
                entry["input"] = call["input"]
            outputs.append(entry)
    recent = outputs[-MAX_OUTPUTS:]
    return recent or None

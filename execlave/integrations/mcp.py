"""
Model Context Protocol (MCP) client auto-instrumentation.

Wraps an ``mcp.ClientSession`` so every ``call_tool`` invocation is
enforced through Execlave (tool allowlist) and recorded as a span.

Usage::

    from mcp import ClientSession
    from execlave import Execlave
    from execlave.integrations.mcp import instrument_mcp_session

    exe = Execlave(api_key="...")
    session = ClientSession(...)
    instrument_mcp_session(session, exe, agent_id="my-bot")

    # Now every ``await session.call_tool(...)`` is governed.
    result = await session.call_tool("search", {"q": "x"})

Each call is checked with the tool's descriptor (``tool_descriptors``), so
``tool_integrity`` policies catch a tool whose description or schema changed
since the approved baseline (a poisoned or rug-pulled tool). Descriptors come
from the session's own ``list_tools`` results; if the app never listed the
tools, the first checked call lists them once. After the tool runs, its
output is scanned (``tool_output_scan``) before it is returned; a blocked
output raises like a blocked call. Pass ``scan_tool_outputs=False`` to skip
the scan.

The wrap is idempotent — a marker attribute prevents double-wrapping.
"""

from __future__ import annotations

import logging
from typing import Any

from ..client import Execlave
from ..errors import EnforcementHaltError
from ..instrumentation.spans import SPAN_KIND_TOOL, get_span_tree
from ..server_identity import server_identity_of
from ._action_binding import (
    enforce_policy_bound,
    seal_metadata_entry,
    stop_if_check_failed,
    tool_call_of,
    truncate_for_classifier,
)

logger = logging.getLogger("Execlave.mcp")

_MARKER = "_execlave_instrumented"


def instrument_mcp_session(
    session: Any,
    exe: Execlave,
    *,
    agent_id: str,
    enforce: bool = True,
    session_id: str | None = None,
    user_id: str | None = None,
    server_name: str | None = None,
    server_endpoint: Any = None,
    scan_tool_outputs: bool = True,
) -> Any:
    """Wrap an MCP ``ClientSession`` so ``call_tool`` is governed by Execlave.

    :param server_name: the MCP server's name in tool descriptors (the
        ``server`` your tool baseline uses). Default: the name the server
        reports, else ``"mcp"``.
    :param server_endpoint: the endpoint this session connects to: the server
        URL, or ``{"command": ..., "args": [...]}`` for stdio. When set, every
        tool descriptor carries the server's identity (SHA-256 of the
        endpoint; the endpoint itself is never sent), so a ``tool_integrity``
        baseline pinned with it refuses a server that only claims the pinned
        name. Without it, the server name is whatever the server reports.
    :param scan_tool_outputs: scan each tool's output (``tool_output_scan``)
        before returning it. Default True.

    Idempotent. Returns the same session for fluent chaining.
    """
    if session is None:
        raise ValueError("instrument_mcp_session: session must not be None")
    if exe is None:
        raise ValueError("instrument_mcp_session: exe must not be None")
    if not agent_id:
        raise ValueError("instrument_mcp_session: agent_id is required")

    if getattr(session, _MARKER, False):
        logger.debug("MCP session already instrumented — skipping")
        return session

    original_call_tool = getattr(session, "call_tool", None)
    if original_call_tool is None or not callable(original_call_tool):
        raise TypeError(
            "instrument_mcp_session: session has no callable 'call_tool' attribute"
        )

    # Computed once, up front: a malformed endpoint is a configuration error
    # the integrator must see, not a silently missing identity.
    server_identity = (
        server_identity_of(server_endpoint) if server_endpoint is not None else None
    )
    tree = get_span_tree(exe)
    descriptors: dict[str, dict] = {}
    listed = False

    def _server() -> str:
        if server_name:
            return server_name
        for info in (
            getattr(session, "server_info", None),
            getattr(getattr(session, "initialize_result", None), "server_info", None),
            getattr(getattr(session, "_initialize_result", None), "serverInfo", None),
        ):
            name = getattr(info, "name", None)
            if isinstance(name, str) and name:
                return name
        return "mcp"

    def _remember(result: Any) -> None:
        for tool in getattr(result, "tools", None) or []:
            name = getattr(tool, "name", None)
            if not isinstance(name, str):
                continue
            dump = getattr(tool, "model_dump", None)
            raw = dump(mode="json", by_alias=True, exclude_none=True) if callable(dump) else tool
            descriptor = exe.tool_descriptor(
                _server(), name, raw, description=getattr(tool, "description", None)
            )
            if server_identity is not None:
                descriptor = {**descriptor, "serverIdentity": server_identity}
            descriptors[name] = descriptor

    original_list_tools = getattr(session, "list_tools", None)
    if callable(original_list_tools):

        async def wrapped_list_tools(*args: Any, **kwargs: Any) -> Any:
            nonlocal listed
            result = await original_list_tools(*args, **kwargs)
            listed = True
            try:
                _remember(result)
            except Exception:  # pragma: no cover - best effort; the call is still checked
                logger.debug("could not record MCP tool descriptors", exc_info=True)
            return result

        try:
            setattr(session, "list_tools", wrapped_list_tools)
        except Exception:  # pragma: no cover — frozen model
            original_list_tools = None

    async def _descriptor_for(name: str) -> dict | None:
        nonlocal listed
        if name not in descriptors and not listed and callable(original_list_tools):
            listed = True
            try:
                cursor = None
                for _ in range(20):
                    result = await _list_page(original_list_tools, cursor)
                    _remember(result)
                    cursor = getattr(result, "next_cursor", None) or getattr(result, "nextCursor", None)
                    if not cursor:
                        break
            except Exception:
                logger.warning("MCP list_tools failed; checking without a tool descriptor", exc_info=True)
        return descriptors.get(name)

    async def wrapped_call_tool(name: str, arguments: dict | None = None, **kwargs: Any) -> Any:
        if enforce:
            try:
                # `input` (truncate_for_classifier) is bounded for policy/
                # classifier read. The certificate's digest covers the WHOLE
                # sealed action context, so the untruncated arguments are
                # sealed into metadata via the shared _action_binding helper
                # too: a change past input's truncation point must still
                # invalidate the certificate.
                descriptor = await _descriptor_for(str(name))
                enforce_policy_bound(
                    exe,
                    agent_id,
                    truncate_for_classifier(arguments) or f"tool:{name}",
                    tools=[str(name)],
                    tool_calls=[tool_call_of(str(name), arguments)],
                    metadata=seal_metadata_entry("toolArguments", arguments),
                    user_id=user_id,
                    tool_descriptors=[descriptor] if descriptor else None,
                    # Data-flow rules are scoped by session (G-W5-2).
                    **({"session_id": session_id} if session_id else {}),
                )
            except EnforcementHaltError:
                raise
            except Exception as err:
                stop_if_check_failed(exe, err, f"the MCP tool call {name}")
                logger.warning("MCP enforce_policy failed (non-fatal)", exc_info=True)

        span = tree.start(
            kind=SPAN_KIND_TOOL,
            name=str(name),
            agent_id=agent_id,
            session_id=session_id,
            user_id=user_id,
            metadata={"mcpTool": True},
        )
        if arguments is not None:
            try:
                span.set_input(arguments)
            except Exception:  # pragma: no cover
                logger.debug("span.set_input failed", exc_info=True)
        try:
            result = await original_call_tool(name, arguments, **kwargs)
        except Exception as exc:
            span.finish(
                status="error",
                error_message=truncate_for_classifier(exc),
                error_type=type(exc).__name__,
            )
            raise
        try:
            output = _extract_result(result)
            if output is not None:
                span.set_output(output)
        except Exception:  # pragma: no cover
            logger.debug("output extraction failed", exc_info=True)
        if enforce and scan_tool_outputs:
            try:
                exe.enforce_tool_output(
                    agent_id,
                    str(name),
                    _content_text(result),
                    input=arguments,
                    user_id=user_id,
                )
            except EnforcementHaltError as exc:
                span.finish(status="error", error_message=str(exc), error_type=type(exc).__name__)
                raise
            except Exception as err:
                try:
                    stop_if_check_failed(exe, err, f"the output of MCP tool {name}")
                except EnforcementHaltError as stop:
                    span.finish(status="error", error_message=str(stop), error_type=type(stop).__name__)
                    raise
                logger.warning("MCP tool output scan failed (non-fatal)", exc_info=True)
        # MCP results carry an isError flag in CallToolResult.
        is_err = getattr(result, "isError", False) or getattr(result, "is_error", False)
        span.finish(status="error" if is_err else "success")
        return result

    try:
        setattr(session, "call_tool", wrapped_call_tool)
        setattr(session, _MARKER, True)
    except Exception as exc:  # pragma: no cover — frozen pydantic model
        logger.warning("could not patch MCP session: %s", exc)
        return session

    return session


# Lower-cased alias for naming consistency with other Python instrumenters.
instrument_mcp_client = instrument_mcp_session


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
async def _list_page(list_tools: Any, cursor: str | None) -> Any:
    """One page of tools: mcp 1.x takes ``cursor=``, 2.x ``params=``."""
    if cursor is None:
        return await list_tools()
    try:
        return await list_tools(cursor=cursor)
    except TypeError:
        from mcp import types  # type: ignore

        return await list_tools(params=types.PaginatedRequestParams(cursor=cursor))


def _content_text(result: Any) -> Any:
    """The full text of an MCP result's content (for the output scan; not
    truncated), or the result's string form."""
    content = getattr(result, "content", None)
    if content is None:
        return str(result)
    parts = [getattr(item, "text", None) for item in content]
    texts = [t for t in parts if isinstance(t, str)]
    return "\n".join(texts) if texts else str(content)


def _extract_result(result: Any) -> Any:
    """Pull a meaningful output out of an MCP CallToolResult."""
    if result is None:
        return None
    content = getattr(result, "content", None)
    if content is None:
        return truncate_for_classifier(result)
    out: list[str] = []
    try:
        for item in content:
            text = getattr(item, "text", None)
            if text is not None:
                out.append(str(text))
            else:
                out.append(truncate_for_classifier(item) or "")
    except TypeError:
        return truncate_for_classifier(content)
    return "\n".join(s for s in out if s) or None

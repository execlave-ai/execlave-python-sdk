"""MCP server identity (G-W5-3).

A server's name is what the server reports about itself, so a malicious
server can claim a trusted name and copy its public tool descriptors; the
descriptor hashes then match. The identity is what the agent actually
connected to: SHA-256 (hex) of the endpoint the integrator configured. A
``tool_integrity`` baseline pinned with an identity refuses a server that
presents another one. Only the digest leaves the process.

The canonical form matches the JavaScript SDK byte for byte, so the same
endpoint gives the same identity in both SDKs:

- URL: ``["url", scheme, hostname, port or None, path]``. Scheme and host are
  lowercased, a default port is dropped, an empty path is ``/``, a trailing
  slash is dropped, and user info, query and fragment are left out (they may
  carry credentials that rotate).
- stdio: ``["stdio", command, *args]``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, Union
from urllib.parse import urlsplit

#: A server URL, or ``{"command": ..., "args": [...]}`` for a stdio server.
McpServerEndpoint = Union[str, Mapping[str, Any]]

_DEFAULT_PORTS = {"http": 80, "https": 443, "ws": 80, "wss": 443}


def canonical_server_endpoint(endpoint: McpServerEndpoint) -> list[Any]:
    """The canonical array hashed into a server identity."""
    if isinstance(endpoint, Mapping):
        command = endpoint.get("command")
        if not isinstance(command, str) or not command:
            raise TypeError("server_endpoint: a stdio endpoint needs a non-empty 'command'")
        args = endpoint.get("args") or []
        if isinstance(args, (str, bytes)) or not isinstance(args, Sequence):
            raise TypeError("server_endpoint: 'args' must be a list of strings")
        return ["stdio", command, *(str(a) for a in args)]
    if not isinstance(endpoint, str):
        raise TypeError(
            "server_endpoint: expected an http(s) or ws(s) URL, or {'command': ..., 'args': [...]}"
        )
    parts = urlsplit(endpoint)
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not parts.hostname:
        raise TypeError(
            "server_endpoint: expected an http(s) or ws(s) URL, or {'command': ..., 'args': [...]}"
        )
    try:
        port = parts.port
    except ValueError as exc:
        raise TypeError(f"server_endpoint: invalid port in {scheme} URL") from exc
    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    return [
        "url",
        scheme,
        parts.hostname.lower(),
        None if port in (None, _DEFAULT_PORTS[scheme]) else port,
        path,
    ]


def server_identity_of(endpoint: McpServerEndpoint) -> str:
    """SHA-256 (hex) of the canonical endpoint: the server identity."""
    canonical = json.dumps(
        canonical_server_endpoint(endpoint), separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

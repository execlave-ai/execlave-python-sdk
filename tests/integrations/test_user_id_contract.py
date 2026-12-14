"""
Every policy check an integration makes must carry the end user it acts for.

Each adapter takes a ``user_id`` and records it on its spans; the check has
to send it too, or the violations and approval requests a refused call
raises cannot be found by an end-user erasure. Several adapters dropped it
(the CrewAI tool hook among them). This test reads the adapters' source and
fails on any check call without a ``user_id`` argument.
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from execlave.integrations import crewai as crewai_integration

INTEGRATIONS = Path(crewai_integration.__file__).parent
CHECKS = {"enforce_policy_bound", "check_tool_call", "check_input"}
# Functions that run a check they are handed: asyncio.to_thread(check_tool_call, ...).
RUNNERS = {"to_thread", "run_in_executor"}


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _check_calls(tree: ast.AST) -> list[ast.Call]:
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _name(node.func)
        if name in CHECKS:
            calls.append(node)
        elif name in RUNNERS and node.args and _name(node.args[0]) in CHECKS:
            calls.append(node)
    return calls


ADAPTERS = sorted(p for p in INTEGRATIONS.glob("*.py") if p.name not in ("__init__.py", "_action_binding.py"))


@pytest.mark.parametrize("path", ADAPTERS, ids=lambda p: p.name)
def test_every_policy_check_passes_user_id(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = [
        call.lineno
        for call in _check_calls(tree)
        if not any(keyword.arg == "user_id" for keyword in call.keywords)
    ]
    assert not missing, f"{path.name}: policy check without user_id at line(s) {missing}"


def test_the_contract_finds_the_checks() -> None:
    # Guards against the test passing because it matched nothing.
    found = sum(len(_check_calls(ast.parse(p.read_text(encoding="utf-8")))) for p in ADAPTERS)
    assert found >= 15, found


def test_crewai_tool_hook_sends_the_end_user() -> None:
    exe = MagicMock()
    exe.enforce_policy.return_value = {"allowed": True}
    guard = crewai_integration._CrewGuard(exe, "support-bot", "customer-42")
    assert guard.check("issue_refund", {"order_id": "A-1001"}) is True
    assert exe.enforce_policy.call_args.kwargs["user_id"] == "customer-42"

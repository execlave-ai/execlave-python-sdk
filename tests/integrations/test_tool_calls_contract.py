"""
A policy check that names a tool must also send that call's arguments (W5).

A ``tool_invocation`` policy's argument rules refuse a governed tool named only
in ``tools`` ("arguments not supplied"), and the verdict token binds the
arguments only when they are sent. This test reads the adapters' source and
fails on any check call that passes ``tools=[...]`` without ``tool_calls``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from execlave.integrations import crewai as crewai_integration

INTEGRATIONS = Path(crewai_integration.__file__).parent
CHECKS = {"enforce_policy_bound", "_enforce_call"}
ADAPTERS = sorted(
    p for p in INTEGRATIONS.glob("*.py") if p.name not in ("__init__.py", "_action_binding.py")
)


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


@pytest.mark.parametrize("path", ADAPTERS, ids=lambda p: p.name)
def test_every_tool_naming_check_sends_tool_calls(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _name(node.func) not in CHECKS:
            continue
        keywords = {k.arg: k.value for k in node.keywords}
        if isinstance(keywords.get("tools"), ast.List) and "tool_calls" not in keywords:
            missing.append(node.lineno)
    assert not missing, f"{path.name}: tool named without tool_calls at line(s) {missing}"


def test_the_contract_sees_the_adapters_it_guards() -> None:
    # Guard against a vacuous pass: the tool-naming adapters are in scope.
    names = {p.name for p in ADAPTERS}
    for expected in ("mcp.py", "openai_chat.py", "crewai.py", "langchain.py", "_tool_guard.py"):
        assert expected in names

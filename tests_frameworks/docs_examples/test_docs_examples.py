"""
Run the Python code published on the docs site's framework integration pages.

Each page under ``frontend/app/[locale]/docs/integrations/<page>/`` takes its
code and its printed output from that directory's ``examples.ts``. This test
extracts the constants from that file, saves ``PY_QUICKSTART`` as a script
and runs it the way a reader would (``python quickstart.py`` with only
``EXECLAVE_API_KEY`` set) against the scripted Execlave API:

* with no policy, it must print ``OUTPUT_ALLOWED``, after a policy check of
  the tool call, and send trace spans;
* under the "Block refunds" tool invocation policy the page tells readers to
  create, it must print ``OUTPUT_BLOCKED``: the tool did not run, and the
  model received the refusal.

So an SDK or framework change that breaks a published example fails here.

The pages' Configuration tables are checked the same way: each page's
``CONFIG`` and the shared ``CLIENT_OPTIONS`` (``_shared/client-options.ts``)
must name every argument of the real component, in order, with its kind,
type annotation and default.

nox runs each page in its framework's sessions (``EXECLAVE_DOCS_EXAMPLES``
names the pages); run directly, it runs every page whose framework is
installed. The examples need a checkout of the whole repository; from an
sdist without ``frontend/`` the test skips.
"""

from __future__ import annotations

import importlib
import inspect
import io
import json
import os
import re
import runpy
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import pytest

import execlave
from tests_frameworks.conftest import PolicyServer, make_client

DOCS_DIR = (
    Path(__file__).resolve().parents[3] / "frontend" / "app" / "[locale]" / "docs" / "integrations"
)

# The violation a real tool_invocation policy named "Block refunds" with
# denied_tools ["issue_refund"] returns (backend toolInvocation evaluator).
BLOCK_REFUNDS = {
    "policyId": "p-block-refunds",
    "policyName": "Block refunds",
    "policyType": "tool_invocation",
    "message": "Tool invocation denied for: issue_refund",
    "enforcementMode": "block",
}


def _reset_openai_agents() -> Callable[[], None]:
    def restore() -> None:
        from agents import set_trace_processors

        # The example installs a processor bound to a client that is now shut
        # down; leave none behind (and nothing exporting to OpenAI).
        set_trace_processors([])

    return restore


def _reset_llamaindex() -> Callable[[], None]:
    from llama_index.core.instrumentation import get_dispatcher

    dispatcher = get_dispatcher()
    events, spans = list(dispatcher.event_handlers), list(dispatcher.span_handlers)

    def restore() -> None:
        dispatcher.event_handlers = events
        dispatcher.span_handlers = spans

    return restore


def _no_reset() -> Callable[[], None]:
    return lambda: None


# page directory -> (module the example needs, global state to restore after a run)
PAGES: dict[str, tuple[str, Callable[[], Callable[[], None]]]] = {
    "langchain": ("langchain.agents", _no_reset),
    "crewai": ("crewai", _no_reset),
    "openai-agents": ("agents", _reset_openai_agents),
    "llamaindex": ("llama_index.core.agent.workflow", _reset_llamaindex),
    "agent-framework": ("agent_framework", _no_reset),
}

_CONSTANT = re.compile(r"^export const ([A-Z_]+) = `(.*?)`;$", re.DOTALL | re.MULTILINE)


def _selected_pages() -> list[str]:
    names = os.environ.get("EXECLAVE_DOCS_EXAMPLES")
    if not names:
        return list(PAGES)
    selected = [name.strip() for name in names.split(",") if name.strip()]
    unknown = sorted(set(selected) - set(PAGES))
    assert not unknown, f"EXECLAVE_DOCS_EXAMPLES names unknown pages: {unknown}"
    return selected


def load_examples(page: str) -> dict[str, str]:
    path = DOCS_DIR / page / "examples.ts"
    if not DOCS_DIR.is_dir():
        pytest.skip("the docs site (frontend/) is not in this checkout")
    assert path.is_file(), f"{path} is missing"
    source = path.read_text(encoding="utf-8")
    constants = dict(_CONSTANT.findall(source))
    for name in ("PY_QUICKSTART", "OUTPUT_ALLOWED", "OUTPUT_BLOCKED", "CONFIG"):
        assert name in constants, f"{path} has no `export const {name} = `...`;`"
    for name, value in constants.items():
        # The page shows the template literal's value; the test runs the raw
        # text. They are the same only without escapes or substitutions.
        assert "\\" not in value and "${" not in value, (
            f"{name} in {path} must not contain a backslash or a dollar-brace sequence"
        )
    return constants


def run_example(code: str, tmp_path: Path, server: PolicyServer) -> str:
    """Run ``code`` as ``python quickstart.py`` would, returning its stdout."""
    script = tmp_path / "quickstart.py"
    script.write_text(code, encoding="utf-8")

    def client_from_environment(*args: Any, **kwargs: Any) -> Any:
        # The page promises the example runs with only EXECLAVE_API_KEY set:
        # it must not pass a key, a URL or any other option itself.
        assert not args and not kwargs, f"the example passes options to Execlave(): {args} {kwargs}"
        return make_client(api_key=os.environ["EXECLAVE_API_KEY"])

    out = io.StringIO()
    with (
        patch.object(execlave, "Execlave", client_from_environment),
        patch.dict(os.environ, {"EXECLAVE_API_KEY": "exe_test_key_0123456789"}),
        redirect_stdout(out),
    ):
        runpy.run_path(str(script), run_name="__main__")
    return out.getvalue()


def _last_line(stdout: str) -> str:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    assert lines, "the example printed nothing"
    return lines[-1]


@pytest.mark.parametrize("decision", ["allowed", "blocked"])
@pytest.mark.parametrize("page", _selected_pages())
def test_docs_example(
    page: str, decision: str, policy_server: PolicyServer, tmp_path: Path
) -> None:
    module, reset = PAGES[page]
    pytest.importorskip(module)
    examples = load_examples(page)

    if decision == "blocked":
        policy_server.block_violation = BLOCK_REFUNDS
        # The policy denies the refund tool; anything else (the OpenAI Agents
        # input guardrail's check of the user's message) is allowed.
        policy_server.decide = lambda payload: (
            "block" if "issue_refund" in (payload.get("tools") or []) else "allow"
        )

    restore = reset()
    try:
        stdout = run_example(examples["PY_QUICKSTART"], tmp_path, policy_server)
    finally:
        restore()

    expected = examples["OUTPUT_ALLOWED" if decision == "allowed" else "OUTPUT_BLOCKED"]
    assert _last_line(stdout) == expected, stdout
    assert ["issue_refund"] in policy_server.tools_enforced(), (
        "the refund tool call was never checked against policy"
    )
    if decision == "allowed":
        assert policy_server.sent_spans(), "the example sent no trace spans"


def signature_rows(obj: Any) -> list[dict[str, Any]]:
    """The arguments of a function or class as the Configuration tables list
    them: name, kind ("keyword" for keyword-only, else "positional"), the
    annotation as written, and the default's repr (None when required)."""
    target = obj.__init__ if inspect.isclass(obj) else obj
    rows = []
    for name, param in inspect.signature(target).parameters.items():
        if name == "self" or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        annotation = param.annotation
        if annotation is inspect.Parameter.empty:
            type_text = ""
        elif isinstance(annotation, str):
            type_text = annotation
        else:
            type_text = inspect.formatannotation(annotation)
        rows.append({
            "name": name,
            "kind": "keyword" if param.kind == param.KEYWORD_ONLY else "positional",
            "type": type_text,
            "default": None if param.default is inspect.Parameter.empty else repr(param.default),
        })
    return rows


def _documented(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: row[key] for key in ("name", "kind", "type", "default")} for row in rows]


@pytest.mark.parametrize("page", _selected_pages())
def test_config_table_matches_sdk(page: str) -> None:
    module, _ = PAGES[page]
    pytest.importorskip(module)
    config = json.loads(load_examples(page)["CONFIG"])
    assert config["components"], f"{page}: CONFIG lists no component"
    for component in config["components"]:
        obj = getattr(importlib.import_module(component["module"]), component["name"])
        assert _documented(component["params"]) == signature_rows(obj), (
            f"{page}: the Configuration table for {component['name']} no longer matches the SDK"
        )
        for row in component["params"]:
            assert row["en"].strip() and row["de"].strip(), f"{component['name']}.{row['name']}"


def test_client_options_table_matches_sdk() -> None:
    path = DOCS_DIR / "_shared" / "client-options.ts"
    if not DOCS_DIR.is_dir():
        pytest.skip("the docs site (frontend/) is not in this checkout")
    constants = dict(_CONSTANT.findall(path.read_text(encoding="utf-8")))
    documented = json.loads(constants["CLIENT_OPTIONS"])
    actual = {row["name"]: row for row in signature_rows(execlave.Execlave)}
    for row in documented:
        assert row["name"] in actual, f"Execlave() has no option {row['name']}"
        assert _documented([row]) == [actual[row["name"]]], (
            f"the client options table is out of date for {row['name']}"
        )
        assert row["en"].strip() and row["de"].strip(), row["name"]


def test_example_client_reads_api_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The examples call ``Execlave()`` with no arguments; the real client
    must then take the key from EXECLAVE_API_KEY."""
    monkeypatch.setenv("EXECLAVE_API_KEY", "exe_test_key_0123456789")
    monkeypatch.delenv("EXECLAVE_BASE_URL", raising=False)
    exe = execlave.Execlave(async_mode=False, enable_control_channel=False)
    try:
        assert exe.api_key == "exe_test_key_0123456789"
        assert exe.base_url == "https://api.execlave.com"
    finally:
        exe.shutdown()

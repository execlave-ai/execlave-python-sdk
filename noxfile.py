"""Real-framework test matrix for the Python SDK.

``tests/`` runs every integration against fake framework modules and needs
no framework installed (that is what CI's "SDK Python Test" job runs).
``tests_frameworks/`` imports the real packages. Each session below installs
one framework at one version line and runs those tests, so every major
version an extra allows is proven against the real package:

    nox                          # every session
    nox -s "frameworks(langchain-1)"
    nox -l                       # list sessions

Python 3.12 is the version CI uses; crewai does not install on 3.14.

With ``EXECLAVE_REPORT_DIR`` set (the "SDK Python frameworks" workflow sets
it), each session also writes ``<session>.versions.json`` (the installed
framework versions) and JUnit XML for each pytest run into that directory;
tests_frameworks/compat_report.py turns them into the
compatibility report.
"""

from __future__ import annotations

import os
import re

import nox

nox.options.reuse_existing_virtualenvs = True

PYTHON = "3.12"

# session id -> (packages to install, test files to run, docs pages whose
# examples to run). A docs page's examples (tests_frameworks/docs_examples)
# run in the sessions of the versions they are written for.
MATRIX: dict[str, tuple[list[str], list[str], list[str]]] = {
    # Callback handler only: langchain-core 0.3 has no agent middleware.
    "langchain-core-0.3": (["langchain-core>=0.3,<0.4"], ["test_langchain_callback.py"], []),
    "langchain-1.2": (
        ["langchain==1.2.*"],
        ["test_langchain_callback.py", "test_langchain_middleware.py"],
        ["langchain"],
    ),
    "langchain-1": (
        ["langchain>=1,<2"],
        ["test_langchain_callback.py", "test_langchain_middleware.py"],
        ["langchain"],
    ),
    "crewai-1.10": (["crewai==1.10.*"], ["test_crewai_real.py"], ["crewai"]),
    "crewai-1": (["crewai>=1,<2"], ["test_crewai_real.py"], ["crewai"]),
    "ag2-0.9": (["ag2==0.9.*"], ["test_autogen_ag2.py"], []),
    "ag2-0": (["ag2>=0.9,<1"], ["test_autogen_ag2.py"], []),
    "agent-framework-1.0": (
        ["agent-framework-core==1.0.*"],
        ["test_agent_framework_real.py"],
        ["agent-framework"],
    ),
    "agent-framework-1": (
        ["agent-framework-core>=1,<2"],
        ["test_agent_framework_real.py"],
        ["agent-framework"],
    ),
    # The LlamaIndex page's scripted model uses ToolCallBlock (0.14), so its
    # example runs only against the current line.
    "llamaindex-0.11": (["llama-index-core==0.11.*"], ["test_llamaindex_real.py"], []),
    "llamaindex": (["llama-index-core>=0.11"], ["test_llamaindex_real.py"], ["llamaindex"]),
    "openai-agents-0.18": (
        ["openai-agents==0.18.*"],
        ["test_openai_agents_real.py", "test_openai_agents_tracing.py"],
        ["openai-agents"],
    ),
    "openai-agents": (
        ["openai-agents>=0.18,<1"],
        ["test_openai_agents_real.py", "test_openai_agents_tracing.py"],
        ["openai-agents"],
    ),
}


# Prints the versions under test and, given a report directory, records them
# as <session>.versions.json. argv: report dir ("" for none), session id,
# distribution names.
_VERSIONS_SCRIPT = """
import importlib.metadata as m, json, os, platform, sys
report_dir, session_id, names = sys.argv[1], sys.argv[2], sys.argv[3:]
versions = {n: m.version(n) for n in names}
print("versions under test:", ", ".join(f"{n} {v}" for n, v in versions.items()))
if report_dir:
    os.makedirs(report_dir, exist_ok=True)
    record = {
        "session": session_id,
        "python": platform.python_version(),
        "packages": versions,
        "execlave_sdk": m.version("execlave-sdk"),
    }
    with open(os.path.join(report_dir, session_id + ".versions.json"), "w") as f:
        json.dump(record, f, indent=2)
"""


@nox.session(python=PYTHON)
@nox.parametrize("framework", list(MATRIX))
def frameworks(session: nox.Session, framework: str) -> None:
    packages, files, docs_pages = MATRIX[framework]
    # anyio provides the pytest plugin the async tests use; not every
    # framework depends on it.
    session.install("-e", ".[test]", "anyio>=4", *packages)
    names = [re.split(r"[<>=!~ ]", spec, maxsplit=1)[0] for spec in packages]
    report_dir = os.environ.get("EXECLAVE_REPORT_DIR", "")
    session.run("python", "-c", _VERSIONS_SCRIPT, report_dir, framework, *names)

    def junit(suffix: str) -> list[str]:
        if not report_dir:
            return []
        return [f"--junitxml={os.path.join(report_dir, framework + suffix)}.xml"]

    session.run(
        "python",
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        *junit(""),
        *[f"tests_frameworks/{name}" for name in files],
        env={"CREWAI_TRACING_ENABLED": "false", "OTEL_SDK_DISABLED": "true"},
    )
    if docs_pages:
        # A separate run: the docs examples install global state (trace
        # processors, dispatcher handlers) the other tests must not inherit.
        session.run(
            "python",
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            *junit("-docs"),
            "tests_frameworks/docs_examples",
            env={
                "CREWAI_TRACING_ENABLED": "false",
                "OTEL_SDK_DISABLED": "true",
                "EXECLAVE_DOCS_EXAMPLES": ",".join(docs_pages),
            },
        )

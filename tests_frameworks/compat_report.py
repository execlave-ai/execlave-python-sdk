"""Build the Python SDK framework-compatibility report from nox output.

Each nox session of sdk-python/noxfile.py run with EXECLAVE_REPORT_DIR
writes ``<session>.versions.json`` (installed framework versions) and JUnit
XML for its pytest runs (``<session>.xml``, plus ``<session>-docs.xml`` for
the docs examples). This script reads one or more such directories and
writes a markdown table: one row per session, with the framework versions
actually installed and the test counts.

    python tests_frameworks/compat_report.py REPORT_DIR [REPORT_DIR ...] > report.md

Exit status is 0 even when tests failed: the session jobs fail on their own,
and the report must still be produced for them.
"""

from __future__ import annotations

import json
import sys
# The XML is pytest's own JUnit output from the same workflow run, never
# outside input, so the stdlib parser (no external entities fetched; expat
# 2.4.1+ limits entity expansion) is adequate and needs no extra dependency.
import xml.etree.ElementTree as ET
from pathlib import Path


def junit_counts(path: Path) -> dict[str, int] | None:
    """tests / failures (incl. errors) / skipped in one JUnit file."""
    if not path.is_file():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    counts = {"tests": 0, "failed": 0, "skipped": 0}
    for suite in suites:
        counts["tests"] += int(suite.get("tests", 0))
        counts["failed"] += int(suite.get("failures", 0)) + int(suite.get("errors", 0))
        counts["skipped"] += int(suite.get("skipped", 0))
    return counts


def cell(counts: dict[str, int] | None) -> str:
    if counts is None:
        return "not run"
    passed = counts["tests"] - counts["failed"] - counts["skipped"]
    text = f"{passed} passed"
    if counts["failed"]:
        text += f", {counts['failed']} failed"
    if counts["skipped"]:
        text += f", {counts['skipped']} skipped"
    return text


def main(dirs: list[str]) -> int:
    rows = []
    for directory in dirs:
        for versions_file in sorted(Path(directory).rglob("*.versions.json")):
            record = json.loads(versions_file.read_text(encoding="utf-8"))
            session = record["session"]
            base = versions_file.parent
            tests = junit_counts(base / f"{session}.xml")
            docs = junit_counts(base / f"{session}-docs.xml")
            ok = tests is not None and not tests["failed"] and not (docs and docs["failed"])
            packages = ", ".join(f"{name} {version}" for name, version in record["packages"].items())
            rows.append((
                session,
                packages,
                record["python"],
                cell(tests),
                cell(docs) if docs is not None else "none for this session",
                "pass" if ok else "FAIL",
            ))

    print("# execlave-sdk: framework compatibility")
    print()
    if rows:
        sdk = json.loads(next(Path(dirs[0]).rglob("*.versions.json")).read_text())["execlave_sdk"]
        print(
            f"execlave-sdk {sdk} tested against real installs of each framework "
            "(tests_frameworks/, one nox session per framework version line, see noxfile.py). "
            "The Execlave API is a local stand-in; no test calls a live service."
        )
        print()
    print("| Session | Installed versions | Python | Integration tests | Docs examples | Result |")
    print("| --- | --- | --- | --- | --- | --- |")
    for row in sorted(rows):
        print("| " + " | ".join(row) + " |")
    if not rows:
        print("| (no session reported) | | | | | FAIL |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

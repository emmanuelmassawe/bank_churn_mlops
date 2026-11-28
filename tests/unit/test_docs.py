"""Documentation claims that can be checked mechanically.

Docs rot silently. These tests fail when a document tells the reader to run
something that no longer exists, or quotes a config knob that was renamed.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def _doc(name: str) -> str:
    return (ROOT / name).read_text() if (ROOT / name).exists() else (DOCS / name).read_text()


def test_every_cli_command_in_the_runbook_exists():
    from src.cli import build_parser

    subcommands = set(build_parser()._subparsers._group_actions[0].choices)
    runbook = (ROOT / "RUNBOOK.md").read_text()

    called = set(re.findall(r"python -m src\.cli ([a-z-]+)", runbook))
    assert called, "runbook references no CLI commands — did it change?"
    unknown = called - subcommands
    assert not unknown, f"RUNBOOK.md references unknown commands: {sorted(unknown)}"


def test_every_script_mentioned_in_the_docs_exists():
    """A doc pointing at a deleted script wastes the reader's time at 3 a.m."""
    missing = []
    for doc in [ROOT / "RUNBOOK.md", *DOCS.glob("*.md"), ROOT / "README.md"]:
        for match in re.findall(r"\bscripts/([\w.-]+\.(?:py|sh))", doc.read_text()):
            if not (ROOT / "scripts" / match).exists():
                missing.append(f"{doc.name} -> scripts/{match}")
    assert not missing, f"docs reference missing scripts: {missing}"


def test_env_vars_quoted_in_docs_actually_exist_in_config():
    """Catches a rename in config.py that leaves the docs lying."""
    config_src = (ROOT / "src" / "config.py").read_text()
    known = set(re.findall(r'getenv\("([A-Z_]+)"', config_src))

    # Read only the tables/sections that talk about tuning knobs, so ordinary
    # prose in ALL CAPS is not mistaken for a variable.
    text = (DOCS / "ARCHITECTURE.md").read_text() + (ROOT / "RUNBOOK.md").read_text()
    referenced = set(re.findall(r"`([A-Z][A-Z0-9_]{4,})`", text))

    # Operational names that are not application config.
    allowed = {
        "ADMIN_TOKEN",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
        "DATABASE_URL",
        "KUBECONFIG",
        "GITHUB_TOKEN",
        "REPLACE_ME",
        "HTTP_500",
        "SQLITE_PATH",
        "MODEL_URI",
        "WEB_CONCURRENCY",
        "LOG_LEVEL",
        "PORT",
        "CI",
        "CD",
        "CT",
        "ADR",
    }
    unknown = {v for v in referenced - known - allowed if v.isupper()}
    # Only complain about names that look like knobs this repo owns.
    suspicious = {
        v
        for v in unknown
        if v.startswith(
            ("DRIFT_", "GATE_", "CANARY_", "MIN_", "MAX_", "RETRAIN_", "PERF_", "ROLLOUT_")
        )
    }
    assert not suspicious, f"docs reference unknown config: {sorted(suspicious)}"


@pytest.mark.parametrize(
    "doc",
    [
        "ARCHITECTURE.md",
        "DECISIONS.md",
        "PERFORMANCE.md",
        "COST.md",
        "API_DESIGN.md",
        "VERIFICATION.md",
        "MWONGOZO_SW.md",
        "DEMO.md",
        "INTERVIEW_NOTES.md",
    ],
)
def test_required_documents_exist_and_are_not_stubs(doc: str):
    path = DOCS / doc
    assert path.exists(), f"{doc} is required by AGENT_BRIEF.md"
    assert len(path.read_text().splitlines()) > 15, f"{doc} looks like a stub"


def test_readme_is_english_and_swahili_guide_is_swahili():
    """A hard requirement in the brief: English README, Swahili guide."""
    readme = (ROOT / "README.md").read_text()
    swahili = (DOCS / "MWONGOZO_SW.md").read_text()

    # Common Swahili function words that should not dominate the English README.
    sw = ("kwa", "hii", "na", "ya", "wa", "ni", "ili", "kama")
    readme_sw = sum(readme.lower().count(f" {w} ") for w in sw)
    assert readme_sw < 50, f"README.md looks partly Swahili ({readme_sw} hits)"

    # The Swahili guide should actually use Swahili.
    assert swahili.lower().count(" ya ") + swahili.lower().count(" kwa ") > 20


def test_admin_header_in_the_docs_matches_the_code():
    """A doc that says `Authorization: Bearer` when the code wants
    `X-Admin-Token` sends the reader straight into a 403."""
    import inspect

    from api.deps import require_admin

    source = inspect.getsource(require_admin)
    assert 'alias="X-Admin-Token"' in source

    for doc in [ROOT / "RUNBOOK.md", *(DOCS / n for n in ("DEMO.md", "API_DESIGN.md"))]:
        text = doc.read_text()
        assert "authorization: Bearer $ADMIN_TOKEN" not in text, f"{doc.name} uses the wrong header"
        assert "X-Admin-Token" in text, f"{doc.name} never mentions the real header"


def test_conftest_makes_the_repository_importable():
    """The CI failure that took the longest to find.

    `pytest` as a console script puts the *test file's* directory on sys.path,
    not the repository root, so `import src` failed on the runner while passing
    locally under `python -m pytest`. Five CI cycles were spent on an opaque
    "exit code 2" because the log, summary and artifact were all unreachable.

    A root conftest.py is the one fix that holds for every invocation, so this
    test exists to stop anyone deleting it.
    """
    conftest = ROOT / "conftest.py"
    assert conftest.exists(), "conftest.py is required for `pytest` (console script) to import src"
    assert ("sys.path" + ".insert") in conftest.read_text()

    # And no test module should still need its own copy of the incantation.
    marker = "sys.path" + ".insert"
    offenders = [
        p.relative_to(ROOT)
        for p in (ROOT / "tests").rglob("*.py")
        if p.name != Path(__file__).name and marker in p.read_text()
    ]
    assert not offenders, f"per-file sys.path hacks are redundant now: {offenders}"

"""Every `uses:` reference must point at a tag that exists.

An unresolvable action fails the job at *setup*, before any step runs, so the
only trace is a one-line error and a job that looks like it never started. That
is exactly how `aquasecurity/trivy-action@0.28.0` (the tag is `v0.28.0`) broke
the CD pipeline on `main` while CI stayed green — the workflows are only
exercised on the branch that runs them.

The tests need no network: `actions_allowlist.txt` records the tags verified
against each upstream repository. A test that hit the network would be skipped
in CI, and a skipped check is the failure mode this file exists to prevent.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
ALLOWLIST = ROOT / "tests" / "data" / "actions_allowlist.txt"

USES = re.compile(r"uses:\s*([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@([A-Za-z0-9_.-]+)")


def _allowlist() -> set[str]:
    entries = set()
    for line in ALLOWLIST.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            entries.add(line)
    return entries


def _references() -> list[tuple[str, str, str]]:
    """Every (workflow, repo, ref) in the workflows directory."""
    refs = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        # Parse to prove the YAML is valid; scan the text because the regex is
        # simpler than walking every job/step shape and cannot miss one.
        yaml.safe_load(path.read_text())
        for repo, ref in USES.findall(path.read_text()):
            refs.append((path.name, repo, ref))
    return refs


def test_the_allowlist_is_not_empty():
    assert _allowlist(), "tests/data/actions_allowlist.txt is empty"


@pytest.mark.parametrize("workflow,repo,ref", _references())
def test_every_action_reference_is_allowlisted(workflow: str, repo: str, ref: str):
    """A tag typo must fail here, in a second, not on `main` at merge time."""
    assert f"{repo}@{ref}" in _allowlist(), (
        f"{workflow} uses {repo}@{ref}, which is not in the verified allowlist. "
        "Check the tag exists, then add it to tests/data/actions_allowlist.txt."
    )


def test_no_action_reference_is_floating():
    """`@main` would make a pipeline change under us without a commit."""
    for workflow, repo, ref in _references():
        assert ref not in {"main", "master", "latest", "HEAD"}, (
            f"{workflow}: {repo}@{ref} is a floating ref; pin a version"
        )


def test_known_good_references_survive():
    """Guard against a fix-by-deletion: the scanner must stay pinned to a tag."""
    refs = {f"{repo}@{ref}" for _, repo, ref in _references()}
    assert "aquasecurity/trivy-action@v0.28.0" in refs, (
        "the trivy action must stay pinned to an existing tag (v0.28.0, with the "
        "leading v); 0.28.0 does not exist and fails at job setup"
    )

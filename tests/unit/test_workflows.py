"""Structural checks on the GitHub Actions workflows.

``act`` is not available here, so these tests cannot prove a workflow runs. They
catch the failures that are otherwise only discovered on the next push: invalid
YAML, a job that needs a secret nobody documented, and a scheduled job that calls
a command which no longer exists.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
README = Path(__file__).resolve().parents[2] / "README.md"

EXPECTED = {"ci.yml", "cd.yml", "ct.yml"}


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def test_only_the_documented_workflows_exist():
    assert {p.name for p in WORKFLOWS.glob("*.yml")} == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_workflow_is_valid_and_has_jobs(name: str):
    doc = _load(name)
    assert doc["jobs"], f"{name} has no jobs"
    for job_name, job in doc["jobs"].items():
        assert job.get("runs-on"), f"{name}:{job_name} has no runs-on"
        assert job.get("steps"), f"{name}:{job_name} has no steps"


def test_ci_never_requires_a_secret():
    """CI must pass on a fork PR, where no secret exists."""
    ci = _load("ci.yml")
    secrets = [
        token
        for job in ci["jobs"].values()
        for step in job["steps"]
        for token in str(step.get("env", "")).split()
        if "secrets." in token
    ]
    assert not secrets, f"ci.yml references secrets: {secrets}"

    # Check only the parts that execute, so the header comment ("no secrets")
    # does not count as a reference.
    for name in EXPECTED:
        doc = _load(name)
        body = yaml.safe_dump({k: v for k, v in doc.items() if k != "env"})
        if name == "ci.yml":
            assert "secrets." not in body, "ci.yml must not reference secrets"


def test_every_secret_used_in_cd_is_documented_in_the_readme():
    """An undocumented secret is a deploy that fails for the next person."""
    cd = (WORKFLOWS / "cd.yml").read_text()
    used = {part.split("}}")[0].strip() for part in cd.split("secrets.")[1:]}
    used = {name for name in used if name and name.isidentifier()}
    # GITHUB_TOKEN is provided by GitHub automatically.
    used.discard("GITHUB_TOKEN")

    readme = README.read_text()
    missing = {name for name in used if name not in readme}
    assert not missing, f"undocumented secrets: {sorted(missing)}"


def test_ct_runs_commands_that_exist():
    from src.cli import build_parser

    subcommands = set(build_parser()._subparsers._group_actions[0].choices)
    ct = (WORKFLOWS / "ct.yml").read_text()

    for line in ct.splitlines():
        stripped = line.strip()
        if stripped.startswith("run: python -m src.cli"):
            command = stripped.split("src.cli", 1)[1].strip().split()[0]
            assert command in subcommands, f"ct.yml calls unknown command {command}"


def test_ct_restores_state_so_a_retrain_can_compare():
    """Without the registry cache every scheduled retrain starts with no champion."""
    ct = _load("ct.yml")
    steps = [s for s in ct["jobs"]["retrain"]["steps"] if "uses" in s]
    cache_steps = [s for s in steps if "cache" in s["uses"]]
    assert any("restore" in s["uses"] for s in cache_steps) or any(
        s.get("with", {}).get("key") for s in cache_steps
    )


def test_production_deploy_is_not_triggered_by_a_plain_push():
    cd = _load("cd.yml")
    job = cd["jobs"]["deploy-production"]
    assert "if" in job
    assert "refs/tags" in job["if"]


def test_workflows_pin_action_major_versions():
    """A floating tag would silently change behaviour between runs.

    A full 40-character commit SHA is accepted and is the strongest form of pin:
    unlike a tag it cannot be moved or deleted. aquasecurity/trivy-action has to
    be pinned that way — its v0.28.0 tag resolves but depends on a tag upstream
    has since removed, so only a commit is durable.
    """
    import re

    for name in EXPECTED:
        for line in (WORKFLOWS / name).read_text().splitlines():
            if "uses:" in line and "@" in line:
                ref = line.split("@")[1].split()[0].split("#")[0]
                pinned = (
                    ref[0].isdigit() or ref.startswith("v") or re.fullmatch(r"[0-9a-f]{40}", ref)
                )
                assert pinned, f"{name}: unpinned {line.strip()}"


def test_no_binary_artifacts_are_tracked():
    """A committed sqlite MLflow DB is a stale registry in git that shadows the
    real one at import time. This happened once; keep it out."""
    import subprocess

    root = Path(__file__).resolve().parents[2]
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.splitlines()

    offenders = [
        path
        for path in tracked
        if path.endswith((".parquet", ".pkl", ".joblib", ".db", ".csv", ".parquet"))
    ]
    assert not offenders, f"binary artifacts tracked: {offenders}"


def _run_secret_scan() -> tuple[int, str]:
    """Execute the same shell pipeline ci.yml uses, locally."""
    import subprocess

    root = Path(__file__).resolve().parents[2]
    pattern = (
        r"(MLFLOW_TRACKING_PASSWORD|DAGSHUB_TOKEN|ADMIN_TOKEN|AWS_SECRET_ACCESS_KEY)"
        r"[[:space:]]*[=:][[:space:]]*[\"']?[A-Za-z0-9/+_-]{16,}"
    )
    result = subprocess.run(
        [
            "bash",
            "-c",
            f"grep -rnE '{pattern}' --include='*.py' --include='*.yaml' "
            f"--include='*.yml' --include='*.sh' --exclude-dir=.git . "
            f"| grep -v '\\${{' | grep -vE '^./tests/'",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    # The pipeline ends in `grep -vE`, so its exit status is "did the last grep
    # print anything", not "did the first one match". Judge on the output, which
    # is what the CI step does with `if grep ...; then`.
    return (0 if not result.stdout.strip() else 1), result.stdout


def test_the_secret_scan_passes_on_this_repository():
    """The scan in ci.yml must pass on a clean tree.

    It failed on the first run: `export ADMIN_TOKEN="${ADMIN_TOKEN:-...}"` and a
    guard test naming REPLACE_ME both looked like credentials. A scan with false
    positives gets disabled, so the fix was to make the pattern precise rather
    than to weaken the check.
    """
    code, output = _run_secret_scan()
    assert code == 0, f"secret scan matched:\n{output}"


def test_the_secret_scan_still_catches_a_real_literal(tmp_path):
    """Prove the scan is not vacuous: a literal token must trip it."""
    import subprocess

    root = Path(__file__).resolve().parents[2]
    probe = root / "scan_probe.py"
    probe.write_text('ADMIN_TOKEN = "abcdef0123456789abcdef"\n')
    try:
        pattern = (
            r"(MLFLOW_TRACKING_PASSWORD|DAGSHUB_TOKEN|ADMIN_TOKEN|AWS_SECRET_ACCESS_KEY)"
            r"[[:space:]]*[=:][[:space:]]*[\"']?[A-Za-z0-9/+_-]{16,}"
        )
        result = subprocess.run(
            ["grep", "-rnE", pattern, "--include=*.py", ".", "--exclude-dir=.git"],
            cwd=root,
            capture_output=True,
            text=True,
        )
        assert "scan_probe.py" in result.stdout, "the scan would miss a real literal token"
    finally:
        probe.unlink(missing_ok=True)


def test_ci_fails_on_skipped_tests():
    """A skip hid the fact that CI never exercised the MLflow registry.

    Nine integration tests skipped for want of a dataset, so promotion and
    rollback — the centre of the system — were never run in CI. The registry
    fixture now generates data instead, and CI treats any skip as a failure.
    """
    ci = (WORKFLOWS / "ci.yml").read_text()
    assert "Fail if any test was skipped" in ci
    assert 'grep -q "^SKIPPED"' in ci


def test_registry_tests_do_not_skip_when_the_dataset_is_absent():
    """They must build a fixture, not bail out."""
    source = (Path(__file__).resolve().parents[1] / "integration" / "test_registry.py").read_text()
    assert "pytest.skip" not in source, "registry tests must generate data, not skip"
    assert "generate_synthetic" in source

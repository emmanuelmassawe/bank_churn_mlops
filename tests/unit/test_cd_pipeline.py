"""The CD deploy path, checked without a cluster.

CD failed on `main` with "Secret KUBECONFIG_STAGING is not configured" — correct,
but useless as a permanent state: every push to main produced a red pipeline that
nobody could fix without a cluster. Behind that failure sat two more that would
have surfaced the moment a kubeconfig was supplied:

1. `kustomize edit set image` — `kustomize` is not installed on ubuntu-latest, and
   `edit` rewrites the committed overlay, leaving the checkout pinned to a digest
   that exists only in that run.
2. `deploy-production` needed `deploy-staging`, and a skipped dependency skips the
   dependent job by default — so the documented "tag a release" path would never
   have deployed, even with a cluster.

These tests pin the fixes. They cannot prove a rollout succeeds; nothing here had
a cluster. They prove the pipeline no longer fails for reasons that are knowable
statically.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CD = ROOT / ".github" / "workflows" / "cd.yml"


@pytest.fixture(scope="module")
def cd() -> dict:
    return yaml.safe_load(CD.read_text())


def _steps(cd: dict, job: str) -> list[dict]:
    return cd["jobs"][job]["steps"]


def _run_text(cd: dict, job: str) -> str:
    """The shell of every step in a job, with comment lines removed.

    Comments are prose: a step legitimately explains *why* it no longer calls
    `kustomize edit`, and that sentence must not trip the check for calling it.
    """
    lines = []
    for step in _steps(cd, job):
        for line in str(step.get("run", "")).splitlines():
            if not line.lstrip().startswith("#"):
                lines.append(line)
    return "\n".join(lines)


@pytest.mark.parametrize("job", ["deploy-staging", "deploy-production"])
def test_deploy_does_not_call_kustomize_edit(cd: dict, job: str):
    """`kustomize` is not on the runner, and `edit` dirties the checkout."""
    text = _run_text(cd, job)
    assert "kustomize edit" not in text, (
        f"{job} calls `kustomize edit`, which is (a) not installed on "
        "ubuntu-latest and (b) rewrites the committed overlay"
    )


@pytest.mark.parametrize("job", ["deploy-staging", "deploy-production"])
def test_deploy_renders_with_the_bundled_kubectl(cd: dict, job: str):
    """`kubectl kustomize` ships with kubectl, which the job does install."""
    assert "kubectl kustomize" in _run_text(cd, job)


@pytest.mark.parametrize("job", ["deploy-staging", "deploy-production"])
def test_deploy_asserts_the_digest_is_pinned(cd: dict, job: str):
    """A digest override that silently fails would deploy :latest."""
    text = _run_text(cd, job)
    assert "@sha256:" in text, f"{job} does not verify that the render pinned a digest"
    assert "exit 1" in text


def test_the_wrapper_overlay_lives_inside_the_copied_tree(cd: dict):
    """kustomize refuses a `resources:` path outside the root it is given."""
    text = _run_text(cd, "deploy-staging")
    assert "cp -r k8s /tmp/" in text, "the overlay must be rendered from a copy"
    assert "resources:\n  - ../dev" in text


def test_staging_is_skipped_when_no_cluster_is_configured(cd: dict):
    """Unset DEPLOY_ENABLED means no cluster: skip, do not fail."""
    condition = cd["jobs"]["deploy-staging"]["if"]
    assert "vars.DEPLOY_ENABLED" in condition
    # `secrets` is not an available context in a job-level `if`; using it would
    # make the workflow invalid, so this is a correctness check, not style.
    assert "secrets." not in condition


def test_production_runs_even_when_staging_was_skipped(cd: dict):
    """`needs: [deploy-staging]` + a skip would silently disable releases."""
    job = cd["jobs"]["deploy-production"]
    assert "deploy-staging" in job["needs"]
    assert "always()" in job["if"], (
        "without always(), a skipped staging job skips production too — so the "
        "documented tag-release path would never deploy"
    )


def test_dry_run_skips_both_deploys(cd: dict):
    """The pipeline must be exercisable end to end with no cluster."""
    inputs = list(cd[True]["workflow_dispatch"]["inputs"])  # yaml parses `on:` as True
    assert "dry_run" in inputs
    for job in ("deploy-staging", "deploy-production"):
        assert "inputs.dry_run != true" in cd["jobs"][job]["if"], job


def test_tag_releases_still_reach_production(cd: dict):
    """Deleting the trigger would be a fix by amputation."""
    assert "tags" in cd[True]["push"]
    assert "refs/tags/v" in cd["jobs"]["deploy-production"]["if"]

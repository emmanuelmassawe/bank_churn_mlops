"""The scheduled retraining pipeline, checked without running it.

`ct.yml` had never executed — its only trigger is a 02:00 UTC cron — so nothing
in it had ever been tested on the runner. Observing two manual runs showed it
passes, and also showed three things a green check hides:

1. The cache key was `ct-state-${{ github.run_id }}`: every run writes a new
   generation that no run ever restores (the id is unique) and nothing ever
   deletes. At ~1.3 MB a day that is ~470 MB a year against a 10 GB quota, at
   which point eviction starts choosing which generation of the model registry
   to delete.
2. The job passed whether or not the cache restored. A run that bootstraps a
   fresh champion and loses the prediction log looks identical to one that
   compared against the real champion — but the gate verdict means something
   completely different in each case.
3. Nothing pruned the old generations.

Also worth recording: on a fresh runner the cycle reports `status: skipped`
("no predictions logged yet"), because the scheduled job never serves traffic.
So this workflow proves the plumbing, not the drift trigger. That distinction is
the whole point of the file.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CT = ROOT / ".github" / "workflows" / "ct.yml"


@pytest.fixture(scope="module")
def ct() -> dict:
    return yaml.safe_load(CT.read_text())


def _steps(ct: dict) -> list[dict]:
    return ct["jobs"]["retrain"]["steps"]


def _step(ct: dict, needle: str) -> dict:
    for step in _steps(ct):
        if needle in str(step.get("name", "")):
            return step
    raise AssertionError(f"no step matching {needle!r}")


def test_restore_and_save_use_the_same_key(ct: dict):
    """A save under a different key caches nothing the next run can find."""
    restore = _step(ct, "Restore")
    save = _step(ct, "Save registry")
    assert restore["with"]["key"] == save["with"]["key"], (
        f"restore key {restore['with']['key']!r} != save key {save['with']['key']!r}: "
        "the saved state would never be restored"
    )


def test_the_key_is_not_the_run_id(ct: dict):
    """`run_id` is unique per run, so that key is write-only in practice."""
    key = _step(ct, "Restore")["with"]["key"]
    assert "run_id" not in key, (
        "ct-state-${{ github.run_id }} is never restored by a later run and "
        "accumulates one cache per day"
    )


def test_restore_keys_can_find_the_saved_key(ct: dict):
    """`restore-keys` is a prefix match; a stray prefix means bootstrapping."""
    restore = _step(ct, "Restore")["with"]
    key = restore["key"]
    prefixes = [line.strip() for line in str(restore["restore-keys"]).splitlines() if line.strip()]
    assert prefixes, "no restore-keys: a miss would bootstrap instead of restoring"
    assert any(key.startswith(prefix) for prefix in prefixes), (
        f"none of {prefixes} is a prefix of {key}: the cache would never be found"
    )


def test_superseded_caches_are_pruned(ct: dict):
    """Caches are immutable, so an unpruned per-run key fills the quota."""
    step = _step(ct, "Prune")
    text = str(step["run"])
    assert "DELETE" in text
    assert "actions/caches" in text
    assert step.get("continue-on-error") is True, "housekeeping must never fail a training run"


def test_the_job_asserts_the_registry_was_restored(ct: dict):
    """Otherwise a silent bootstrap looks exactly like a real comparison."""
    text = str(_step(ct, "Assert the registry")["run"])
    assert "get_alias_versions" in text
    assert "registry-not-restored" in text


def test_monitoring_exit_code_10_is_not_a_failure(ct: dict):
    """`monitor` exits 10 to mean "retrain", which is a decision, not an error."""
    step = _step(ct, "Monitor")
    assert step.get("continue-on-error") is True, (
        "without continue-on-error, exit code 10 (retrain requested) fails the run "
        "before the retrain step can act on it"
    )
    # And the retrain step must not itself be continue-on-error, or a real
    # failure would be swallowed.
    retrain = _step(ct, "Retrain and gate")
    assert retrain.get("continue-on-error") is not True


def test_the_gate_verdict_is_published_even_on_failure(ct: dict):
    """A failing gate is the interesting case; the report must still surface."""
    assert _step(ct, "Summarise").get("if") == "always()"
    assert _step(ct, "Upload the gate verdict").get("if") == "always()"


def test_install_uses_the_pinned_requirements(ct: dict):
    """Unpinned installs drift; this repo pins every version deliberately."""
    assert "requirements.txt" in str(_step(ct, "Install")["run"])

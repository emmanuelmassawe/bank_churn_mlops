"""Drift detection: real Evidently runs, but on small synthetic frames."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.download_data import generate_synthetic
from src.monitoring.drift import (
    detect_concept_drift,
    detect_data_drift,
    detect_prediction_drift,
    population_stability_index,
)


@pytest.fixture(scope="module")
def reference():
    return generate_synthetic(n_rows=3000, seed=1)


def test_no_drift_on_same_distribution(reference):
    current = generate_synthetic(n_rows=2000, seed=2)
    report = detect_data_drift(reference, current)
    assert report.is_drifted is False
    assert report.skipped is False
    assert report.drifted_columns == [], f"false positives: {report.drifted_columns}"


def test_covariate_drift_is_detected(reference):
    current = generate_synthetic(n_rows=2000, seed=3)
    current = current.assign(
        Age=current["Age"] * 2,
        Balance=current["Balance"] * 3,
        EstimatedSalary=current["EstimatedSalary"] * 0.2,
        CreditScore=850 - current["CreditScore"],
        Geography="Germany",
    )
    report = detect_data_drift(reference, current)
    assert report.is_drifted is True
    assert report.drift_share >= report.threshold


def test_shifted_column_appears_in_drifted_list(reference):
    current = generate_synthetic(n_rows=2000, seed=4)
    current = current.assign(Age=current["Age"] + 25)
    report = detect_data_drift(reference, current)
    assert "Age" in report.drifted_columns
    # ...and the untouched columns must NOT be flagged (precise, not noisy).
    assert "Tenure" not in report.drifted_columns


def test_categorical_drift_is_detected(reference):
    """Categorical columns must not be silently treated as numeric."""
    current = generate_synthetic(n_rows=2000, seed=5)
    current = current.assign(Geography="Germany")
    report = detect_data_drift(reference, current)
    assert "Geography" in report.drifted_columns


def test_small_window_is_skipped(reference):
    current = generate_synthetic(n_rows=50, seed=6)
    report = detect_data_drift(reference, current, min_window_size=500)
    assert report.skipped is True
    assert report.is_drifted is False
    assert "MIN_WINDOW_SIZE" in report.skip_reason


def test_threshold_is_configurable(reference):
    current = generate_synthetic(n_rows=2000, seed=7)
    lenient = detect_data_drift(reference, current, threshold=1.1)
    assert lenient.is_drifted is False


# --- prediction drift -------------------------------------------------------
def test_psi_zero_for_identical_distributions():
    probs = np.linspace(0, 1, 500)
    assert population_stability_index(probs, probs) == pytest.approx(0, abs=1e-9)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.beta(2, 5, 2000)
    cur = rng.beta(5, 2, 2000)
    assert population_stability_index(ref, cur) > 0.2


def test_prediction_drift_flags_shift():
    rng = np.random.default_rng(1)
    ref = rng.beta(2, 5, 2000)
    cur = rng.beta(5, 2, 2000)
    report = detect_prediction_drift(ref, cur)
    assert report.drifted is True
    assert report.current_mean > report.reference_mean


def test_prediction_drift_no_shift():
    rng = np.random.default_rng(2)
    ref = rng.beta(2, 5, 2000)
    cur = rng.beta(2, 5, 2000)
    assert detect_prediction_drift(ref, cur).drifted is False


# --- concept drift ----------------------------------------------------------
def test_concept_drift_detected_on_recall_drop():
    rng = np.random.default_rng(3)
    y_true = rng.integers(0, 2, 400)
    # Model is confidently wrong: predicts the opposite class.
    y_prob = np.where(y_true == 1, 0.05, 0.95) + rng.normal(0, 0.01, 400)
    report = detect_concept_drift(y_true, y_prob, baseline_recall=0.7, baseline_roc_auc=0.8)
    assert report.dropped is True
    assert report.recall < 0.1


def test_concept_drift_not_flagged_when_stable():
    rng = np.random.default_rng(4)
    y_true = rng.integers(0, 2, 400)
    y_prob = np.where(y_true == 1, 0.9, 0.1) + rng.normal(0, 0.05, 400)
    report = detect_concept_drift(y_true, y_prob, baseline_recall=0.7, baseline_roc_auc=0.8)
    assert report.dropped is False
    assert report.recall > 0.7


def test_concept_drift_skips_without_enough_labels():
    report = detect_concept_drift([1, 0], [0.9, 0.1], baseline_recall=0.9, min_samples=50)
    assert report.n_labelled == 2
    assert report.dropped is False
    assert report.recall is None


def test_absolute_not_relative_drop():
    """A 0.04 fall from a 0.05 baseline must not be 'a 80% drop'."""
    y_true = [1] * 100
    y_prob = [0.9] * 60 + [0.1] * 40  # recall 0.6
    report = detect_concept_drift(y_true, y_prob, baseline_recall=0.62, drop_threshold=0.05)
    assert report.dropped is False

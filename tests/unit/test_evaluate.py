"""Unit tests for evaluate + gating logic (pure functions, no mocks)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluate import GatePolicy, compare_models, evaluate
from src.schema import NUMERIC_FEATURES


class FakeModel:
    """Minimal stand-in with controllable probabilities."""

    def __init__(self, probs: list[float]):
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, X):
        p = self._probs[: len(X)]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class NoProbaModel:
    def __init__(self, preds: list[int]):
        self._preds = np.asarray(preds)

    def predict(self, X):
        return self._preds[: len(X)]


@pytest.fixture
def xy():
    X = pd.DataFrame({f: np.arange(10, dtype=float) for f in NUMERIC_FEATURES})
    y = pd.Series([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    return X, y


def test_evaluate_returns_all_expected_keys(xy):
    X, y = xy
    probs = [0.1, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9]
    metrics = evaluate(FakeModel(probs), X, y)

    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
        "threshold",
        "n_samples",
        "positive_rate",
    ):
        assert key in metrics

    assert metrics["n_samples"] == 10
    assert metrics["confusion_matrix"]["labels"] == [0, 1]
    # Perfectly separable by rank -> AUC 1.0.
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)


def test_evaluate_threshold_changes_predictions(xy):
    X, y = xy
    probs = [0.1, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9]
    low = evaluate(FakeModel(probs), X, y, threshold=0.95)
    high = evaluate(FakeModel(probs), X, y, threshold=0.05)
    assert low["true_positives"] <= high["true_positives"]
    assert low["recall"] < high["recall"]


def test_evaluate_handles_model_without_proba(xy):
    X, y = xy
    metrics = evaluate(NoProbaModel([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]), X, y)
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_evaluate_single_class_has_no_auc(xy):
    X, _ = xy
    metrics = evaluate(FakeModel([0.1] * 10), X, pd.Series([0] * 10))
    assert metrics["roc_auc"] is None


# --- gating -----------------------------------------------------------------


def _m(roc=0.80, pr=0.50, recall=0.60):
    return {"roc_auc": roc, "pr_auc": pr, "recall": recall}


def test_gate_passes_when_challenger_better():
    r = compare_models(_m(0.80), _m(0.81, recall=0.65))
    assert r.passed


def test_gate_fails_on_auc_drop():
    r = compare_models(_m(0.80), _m(0.70, recall=0.65))
    assert not r.passed
    assert any("roc_auc drop" in x for x in r.reasons)


def test_gate_fails_on_pr_auc_drop():
    r = compare_models(_m(0.80), _m(0.80, pr=0.30))
    assert not r.passed
    assert any("pr_auc drop" in x for x in r.reasons)


def test_gate_fails_without_recent_recall_gain():
    r = compare_models(
        _m(),
        _m(roc=0.80, recall=0.60),
        recent_champion={"recall": 0.60},
        recent_challenger={"recall": 0.605},
    )
    assert not r.passed
    assert any("recent recall gain" in x for x in r.reasons)


def test_gate_passes_with_recent_recall_gain():
    r = compare_models(
        _m(0.80, recall=0.55),
        _m(0.805, recall=0.70),
        recent_champion={"recall": 0.50},
        recent_challenger={"recall": 0.60},
    )
    assert r.passed


def test_gate_reports_all_failures_at_once():
    r = compare_models(
        _m(0.80, pr=0.50),
        _m(0.60, pr=0.20, recall=0.10),
        recent_champion={"recall": 0.60},
        recent_challenger={"recall": 0.20},
    )
    assert not r.passed
    assert len(r.reasons) >= 3


def test_gate_policy_is_configurable():
    strict = GatePolicy(max_roc_auc_drop=0.0001)
    r = compare_models(_m(0.80), _m(0.79), strict)
    assert not r.passed


def test_gate_result_serialises():
    r = compare_models(_m(), _m(0.81))
    d = r.as_dict()
    assert set(d) == {"passed", "reasons", "champion", "challenger"}

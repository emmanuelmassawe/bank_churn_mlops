"""Model evaluation and champion/challenger gating.

Pure domain logic: depends only on numpy/sklearn, never on FastAPI, MLflow,
Prefect or a database. That keeps it trivially testable without mocks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


class Predictor(Protocol):
    """Anything with sklearn-like predict / predict_proba."""

    def predict(self, X: Any) -> np.ndarray: ...

    def predict_proba(self, X: Any) -> np.ndarray: ...


def _positive_scores(model: Predictor, X: Any) -> np.ndarray | None:
    """Probability of the positive class, or None if unsupported."""
    if not hasattr(model, "predict_proba"):
        return None
    try:
        proba = np.asarray(model.predict_proba(X))
    except Exception:
        return None
    if proba.ndim != 2 or proba.shape[1] < 2:
        return None
    return proba[:, 1]


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }


def evaluate(model: Predictor, X: Any, y: Any, threshold: float = 0.5) -> dict[str, Any]:
    """Evaluate a binary classifier on labelled data.

    Metrics are reported for the positive class (churn == 1). Because churn is
    imbalanced, `pr_auc`/`recall` matter more than accuracy.

    Args:
        model: fitted estimator with `predict` (and ideally `predict_proba`).
        X: feature frame.
        y: true labels.
        threshold: decision threshold applied to the positive probability.

    Returns:
        Flat dict of metrics plus a nested ``confusion_matrix``.
    """
    y_true = np.asarray(y).astype(int)
    scores = _positive_scores(model, X)

    if scores is not None:
        y_pred = (scores >= float(threshold)).astype(int)
    else:
        y_pred = np.asarray(model.predict(X)).astype(int)

    metrics = _binary_metrics(y_true, y_pred)
    metrics["threshold"] = float(threshold)
    metrics["n_samples"] = int(y_true.size)
    metrics["positive_rate"] = float(y_true.mean()) if y_true.size else 0.0

    if scores is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        metrics["pr_auc"] = float(_average_precision(y_true, scores))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    metrics["confusion_matrix"] = {
        "labels": [0, 1],
        "matrix": [
            [metrics["true_negatives"], metrics["false_positives"]],
            [metrics["false_negatives"], metrics["true_positives"]],
        ],
    }
    return metrics


def _average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, scores))


# --------------------------------------------------------------------------
# Gating
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GatePolicy:
    """Thresholds for letting a challenger replace the champion.

    Defaults: the challenger may not lose more than 0.005 ROC-AUC against the
    champion, and must gain at least +0.02 recall on the recent window. The
    recent-window recall requirement is what actually justifies a retrain.
    """

    max_roc_auc_drop: float = 0.005
    min_recall_gain: float = 0.02
    min_pr_auc_drop: float = 0.01


@dataclass
class GateResult:
    """Outcome of comparing a challenger against the champion."""

    passed: bool
    reasons: list[str] = field(default_factory=list)
    champion: dict[str, Any] = field(default_factory=dict)
    challenger: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reasons": self.reasons,
            "champion": self.champion,
            "challenger": self.challenger,
        }


def compare_models(
    champion: dict[str, Any],
    challenger: dict[str, Any],
    policy: GatePolicy | None = None,
    *,
    recent_champion: dict[str, Any] | None = None,
    recent_challenger: dict[str, Any] | None = None,
) -> GateResult:
    """Decide whether a challenger may be promoted over the champion.

    Args:
        champion: metrics of the current champion on the fixed holdout.
        challenger: metrics of the candidate on the same holdout.
        policy: thresholds.
        recent_champion: optional metrics on the recent (drifted) window.
        recent_challenger: optional metrics for the challenger on that window.

    Returns:
        A :class:`GateResult`; ``passed`` is False with human-readable reasons
        if any guardrail is violated. Every guardrail is evaluated (no early
        exit) so the report explains all failures at once.
    """
    policy = policy or GatePolicy()
    result = GateResult(passed=True, champion=champion, challenger=challenger)

    c_auc = champion.get("roc_auc")
    n_auc = challenger.get("roc_auc")
    if c_auc is not None and n_auc is not None:
        drop = float(c_auc) - float(n_auc)
        if drop > policy.max_roc_auc_drop:
            result.passed = False
            result.reasons.append(
                f"roc_auc drop {drop:.4f} > allowed {policy.max_roc_auc_drop:.4f}"
            )

    c_pr = champion.get("pr_auc")
    n_pr = challenger.get("pr_auc")
    if c_pr is not None and n_pr is not None:
        drop = float(c_pr) - float(n_pr)
        if drop > policy.min_pr_auc_drop:
            result.passed = False
            result.reasons.append(f"pr_auc drop {drop:.4f} > allowed {policy.min_pr_auc_drop:.4f}")

    if recent_champion is not None and recent_challenger is not None:
        rc = recent_champion.get("recall")
        rn = recent_challenger.get("recall")
        if rc is not None and rn is not None:
            gain = float(rn) - float(rc)
            if gain < policy.min_recall_gain:
                result.passed = False
                result.reasons.append(
                    f"recent recall gain {gain:+.4f} < required {policy.min_recall_gain:+.4f}"
                )

    if result.passed:
        result.reasons.append("all guardrails satisfied")
    logger.info("gate result: passed=%s %s", result.passed, result.reasons)
    return result

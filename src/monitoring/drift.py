"""Drift detection: data drift, prediction drift, concept drift.

Uses Evidently 0.7.23's ``Report``/``Dataset`` snapshot API (verified against the
installed version — see PLAN.md). Pure-ish: takes DataFrames in, returns a
dataclass out, so it is testable without MLflow or a database.

Thresholds
----------
``DRIFT_SHARE_THRESHOLD`` (default 0.3) is the share of *columns* that must drift
before the window counts as drifted. We deliberately do **not** trigger on
"any single column drifted": with 13 features that is multiple testing, and it
fires constantly on innocuous noise.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from src import config
from src.schema import CATEGORICAL_FEATURES, FEATURES

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Data drift
# --------------------------------------------------------------------------


@dataclass
class DriftReport:
    """Result of a drift evaluation over one window."""

    drift_share: float
    drifted_columns: list[str] = field(default_factory=list)
    per_column: dict[str, float] = field(default_factory=dict)
    n_reference: int = 0
    n_current: int = 0
    threshold: float = config.DRIFT_SHARE_THRESHOLD
    skipped: bool = False
    skip_reason: str | None = None

    @property
    def is_drifted(self) -> bool:
        return (not self.skipped) and self.drift_share >= self.threshold

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["is_drifted"] = self.is_drifted
        return d


def _parse_snapshot(
    result: Any,
) -> tuple[float, list[str], dict[str, float]]:
    """Extract drift share and per-column scores from an Evidently snapshot.

    Written against the structure produced by evidently 0.7.23:
    ``snapshot.dict()["metrics"]`` entries carry ``config.type`` and ``value``.
    """
    data = json.loads(json.dumps(result.dict(), default=str))
    drift_share = 0.0
    per_column: dict[str, float] = {}
    per_column_thresholds: dict[str, float] = {}
    per_column_methods: dict[str, str] = {}

    for metric in data.get("metrics", []):
        cfg = metric.get("config", {}) or {}
        mtype = str(cfg.get("type", ""))
        value = metric.get("value")
        if mtype.endswith("DriftedColumnsCount") and isinstance(value, dict):
            drift_share = float(value.get("share", 0.0))
        elif mtype.endswith("ValueDrift") and "column" in cfg:
            col = str(cfg["column"])
            per_column[col] = float(value)
            if cfg.get("threshold") is not None:
                per_column_thresholds[col] = float(cfg["threshold"])
            per_column_methods[col] = str(cfg.get("method", ""))

    # Semantics depend on the test. For p-value tests (K-S, chi-square, Z-test)
    # a column drifts when p < threshold. For distance scores (PSI,
    # Wasserstein, Jensen-Shannon) it drifts when score > threshold. Both are
    # reported by the same metric type, so the test name must be inspected —
    # getting this backwards silently inverts the whole monitor.
    drifted = sorted(
        col
        for col, score in per_column.items()
        if _is_drifted(per_column_methods.get(col, ""), score, per_column_thresholds.get(col, 0.05))
    )
    return drift_share, drifted, per_column


P_VALUE_TESTS = ("p_value", "p-value", "pvalue")


def _is_drifted(method: str, score: float, threshold: float) -> bool:
    """Interpret a drift statistic according to its test's direction."""
    lowered = method.lower()
    if any(token in lowered for token in P_VALUE_TESTS):
        return score < threshold
    return score > threshold


def detect_data_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    threshold: float | None = None,
    min_window_size: int | None = None,
) -> DriftReport:
    """Compare a current window against the reference distribution.

    Args:
        reference: training distribution (usually the model's reference set).
        current: recent production rows.
        columns: subset to test (defaults to the serving features).
        threshold: drift-share threshold (default ``DRIFT_SHARE_THRESHOLD``).
        min_window_size: below this the window is skipped to avoid false alarms.

    Returns:
        A :class:`DriftReport`; ``skipped`` is True for undersized windows.
    """
    columns = columns or FEATURES
    threshold = config.DRIFT_SHARE_THRESHOLD if threshold is None else threshold
    min_window_size = config.MIN_WINDOW_SIZE if min_window_size is None else min_window_size

    if len(current) < min_window_size:
        return DriftReport(
            drift_share=0.0,
            n_reference=len(reference),
            n_current=len(current),
            threshold=threshold,
            skipped=True,
            skip_reason=(f"window {len(current)} rows < MIN_WINDOW_SIZE {min_window_size}"),
        )

    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    ref = reference[columns].copy()
    cur = current[columns].copy()
    cats = [c for c in CATEGORICAL_FEATURES if c in ref.columns]
    for col in cats:
        ref[col] = ref[col].astype(str)
        cur[col] = cur[col].astype(str)

    # Declare categorical columns explicitly. Without this Evidently infers them
    # as numeric and every categorical column reports "no drift" — a silent
    # false negative, which is the worst possible failure mode for a monitor.
    definition = DataDefinition(categorical_columns=cats)

    # Statistical tests, not "p < 0.05".
    #
    # With 7,000 reference rows a p-value test (K-S / chi-square) rejects on
    # differences too small to matter: measured false-positive share was 0.44
    # on genuinely undrifted data. PSI (numeric) and Jensen-Shannon
    # (categorical) are *effect-size* measures with a practical threshold, and
    # gave 0.00 on the same data. See docs/DECISIONS.md (ADR-008).
    report = Report([DataDriftPreset(num_method="psi", cat_method="jensenshannon")])
    snapshot = report.run(
        Dataset.from_pandas(ref, data_definition=definition),
        Dataset.from_pandas(cur, data_definition=definition),
    )
    drift_share, drifted, per_column = _parse_snapshot(snapshot)

    return DriftReport(
        drift_share=drift_share,
        drifted_columns=drifted,
        per_column=per_column,
        n_reference=len(ref),
        n_current=len(cur),
        threshold=threshold,
    )


def save_report(report: DriftReport, directory: Path | str | None = None) -> dict[str, Path]:
    """Persist a JSON summary (always) and an HTML report (only when drifted).

    Cost control: the HTML is large, so it is written only on alert.
    """
    base = Path(directory or config.REPORTS_DIR) / "drift" / time.strftime("%Y%m%d-%H%M%S")
    base.mkdir(parents=True, exist_ok=True)
    json_path = base / "summary.json"
    json_path.write_text(json.dumps(report.as_dict(), indent=2))
    written = {"json": json_path}
    if report.is_drifted and report.n_current:
        html_path = base / "report.html"
        html_path.write_text(
            "<html><body><h1>Drift detected</h1><pre>"
            + json.dumps(report.as_dict(), indent=2)
            + "</pre></body></html>",
            encoding="utf-8",
        )
        written["html"] = html_path
    return written


# --------------------------------------------------------------------------
# Prediction drift
# --------------------------------------------------------------------------


@dataclass
class PredictionDrift:
    """Distribution shift of the predicted probabilities."""

    reference_mean: float
    current_mean: float
    reference_positive_rate: float
    current_positive_rate: float
    psi: float
    drifted: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI between two samples of predicted probabilities.

    PSI > 0.2 conventionally means a significant shift, 0.1-0.2 moderate.
    """
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    ref_hist, _ = np.histogram(np.clip(reference, 0, 1), bins=edges)
    cur_hist, _ = np.histogram(np.clip(current, 0, 1), bins=edges)
    ref_pct = np.where(ref_hist == 0, 1e-6, ref_hist / max(1, ref_hist.sum()))
    cur_pct = np.where(cur_hist == 0, 1e-6, cur_hist / max(1, cur_hist.sum()))
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_prediction_drift(
    reference_probs: np.ndarray, current_probs: np.ndarray, psi_threshold: float = 0.2
) -> PredictionDrift:
    """Compare the distribution of predicted churn probabilities.

    Prediction drift is the **early warning** for concept drift: labels arrive
    weeks later, but a shift in the score distribution shows up immediately.
    """
    psi = population_stability_index(reference_probs, current_probs)
    return PredictionDrift(
        reference_mean=float(np.mean(reference_probs)) if len(reference_probs) else 0.0,
        current_mean=float(np.mean(current_probs)) if len(current_probs) else 0.0,
        reference_positive_rate=float(np.mean(np.asarray(reference_probs) >= 0.5))
        if len(reference_probs)
        else 0.0,
        current_positive_rate=float(np.mean(np.asarray(current_probs) >= 0.5))
        if len(current_probs)
        else 0.0,
        psi=psi,
        drifted=psi > psi_threshold,
    )


# --------------------------------------------------------------------------
# Concept drift
# --------------------------------------------------------------------------


@dataclass
class PerformanceReport:
    """Rolling accuracy of the live model on labelled rows."""

    n_labelled: int
    recall: float | None = None
    roc_auc: float | None = None
    f1: float | None = None
    baseline_recall: float | None = None
    baseline_roc_auc: float | None = None
    dropped: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_concept_drift(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    baseline_recall: float | None = None,
    baseline_roc_auc: float | None = None,
    drop_threshold: float | None = None,
    min_samples: int = 50,
) -> PerformanceReport:
    """Compare live performance with the validation baseline.

    The drop is **absolute** (a fall of ``drop_threshold`` in the metric), not
    relative, because recall near zero would make relative drops meaningless.
    Returns ``dropped=False`` when there is not enough labelled data.
    """
    drop_threshold = config.PERF_DROP_THRESHOLD if drop_threshold is None else drop_threshold
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    if len(y_true) < min_samples:
        return PerformanceReport(
            n_labelled=len(y_true),
            baseline_recall=baseline_recall,
            baseline_roc_auc=baseline_roc_auc,
        )

    y_pred = (y_prob >= 0.5).astype(int)
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None

    dropped = False
    if baseline_recall is not None and recall < baseline_recall - drop_threshold:
        dropped = True
    if baseline_roc_auc is not None and auc is not None and auc < baseline_roc_auc - drop_threshold:
        dropped = True

    return PerformanceReport(
        n_labelled=len(y_true),
        recall=recall,
        roc_auc=auc,
        f1=f1,
        baseline_recall=baseline_recall,
        baseline_roc_auc=baseline_roc_auc,
        dropped=dropped,
    )

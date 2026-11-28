"""Retrain decision: pure, testable, and the only place that says "retrain".

Hexagonal: this module knows nothing about FastAPI, Prefect, MLflow or SQL. It
takes measurements plus history and returns a decision, which makes every branch
trivially unit-testable and keeps the orchestration dumb.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from src import config
from src.monitoring.drift import (
    DriftReport,
    PerformanceReport,
    PredictionDrift,
    detect_concept_drift,
    detect_data_drift,
    detect_prediction_drift,
    save_report,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrainPolicy:
    """Guardrails around automatic retraining.

    Cooldown and the daily cap exist because an unfixed drift signal would
    otherwise retrain on every monitoring tick — a runaway compute bill and a
    model that never settles.
    """

    cooldown_hours: float = config.RETRAIN_COOLDOWN_HOURS
    max_retrains_per_day: int = config.MAX_RETRAINS_PER_DAY
    drift_share_threshold: float = config.DRIFT_SHARE_THRESHOLD
    perf_drop_threshold: float = config.PERF_DROP_THRESHOLD


@dataclass
class Decision:
    """Outcome of one monitoring evaluation."""

    trigger: bool
    reason: str
    severity: str  # none | low | medium | high
    signals: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def should_retrain(
    *,
    data_drift: DriftReport | None,
    prediction_drift: PredictionDrift | None,
    performance: PerformanceReport | None,
    policy: RetrainPolicy,
    last_retrain_ts: float | None = None,
    retrains_today: int = 0,
    now: float | None = None,
) -> Decision:
    """Decide whether to start a retraining run.

    Priority: concept drift (proven by labels) > data drift > prediction drift.
    Any of them can trigger; the cooldown and daily cap then apply to *all*
    causes together.
    """
    now = time.time() if now is None else now
    signals: dict[str, Any] = {}

    if data_drift is not None:
        signals["data_drift_share"] = data_drift.drift_share
        signals["data_drift_columns"] = data_drift.drifted_columns
        signals["data_drift_skipped"] = data_drift.skipped
    if prediction_drift is not None:
        signals["prediction_psi"] = prediction_drift.psi
        signals["prediction_drifted"] = prediction_drift.drifted
    if performance is not None:
        signals["recall"] = performance.recall
        signals["roc_auc"] = performance.roc_auc
        signals["n_labelled"] = performance.n_labelled

    # --- signal evaluation, strongest evidence first ---------------------
    if performance is not None and performance.dropped:
        reason = "concept drift: live performance dropped beyond threshold"
        severity = "high"
    elif data_drift is not None and data_drift.is_drifted:
        reason = f"data drift: share {data_drift.drift_share:.2f} >= {data_drift.threshold:.2f}"
        severity = "high" if data_drift.drift_share >= 0.5 else "medium"
    elif prediction_drift is not None and prediction_drift.drifted:
        reason = f"prediction drift: PSI {prediction_drift.psi:.3f} > 0.2"
        severity = "low"
    else:
        return Decision(
            trigger=False,
            reason="no actionable drift detected",
            severity="none",
            signals=signals,
        )

    # --- guardrails ------------------------------------------------------
    if last_retrain_ts is not None:
        hours_since = (now - last_retrain_ts) / 3600.0
        if hours_since < policy.cooldown_hours:
            return Decision(
                trigger=False,
                reason=(
                    f"{reason}; suppressed by cooldown "
                    f"({hours_since:.1f}h < {policy.cooldown_hours:.1f}h)"
                ),
                severity=severity,
                signals=signals,
            )

    if retrains_today >= policy.max_retrains_per_day:
        return Decision(
            trigger=False,
            reason=(
                f"{reason}; suppressed by daily cap "
                f"({retrains_today} >= {policy.max_retrains_per_day})"
            ),
            severity=severity,
            signals=signals,
        )

    return Decision(trigger=True, reason=reason, severity=severity, signals=signals)


def run_monitoring_cycle(
    *,
    store: Any = None,
    reference: Any = None,
    policy: RetrainPolicy | None = None,
    write_reports: bool = False,
    window_rows: int | None = None,
) -> Decision:
    """Measure drift on the recent window and decide.

    This is the orchestrator's single call into monitoring. It reads state from
    the store, computes the three signals, persists reports when asked, and
    returns a :class:`Decision`.
    """
    import pandas as pd

    from src.monitoring.store import make_store
    from src.schema import FEATURES

    policy = policy or RetrainPolicy()
    store = store or make_store()
    window_rows = window_rows or config.DRIFT_WINDOW_ROWS

    if reference is None:
        reference = _load_reference()
    if reference is None:
        return Decision(
            trigger=False,
            reason="no reference dataset available (train a model first)",
            severity="none",
        )

    records = store.recent(window_rows)
    if not records:
        return Decision(trigger=False, reason="no predictions logged yet", severity="none")

    current = pd.DataFrame([r.features for r in records])
    current = current[[c for c in FEATURES if c in current.columns]]

    data_drift = detect_data_drift(reference, current, threshold=policy.drift_share_threshold)

    ref_probs = _reference_probabilities(reference)
    cur_probs = pd.Series([r.churn_probability for r in records]).dropna().to_numpy()
    prediction_drift = (
        detect_prediction_drift(ref_probs, cur_probs)
        if ref_probs is not None and len(cur_probs) > 0
        else None
    )

    labelled = store.labelled(window_rows)
    performance = None
    if labelled:
        y_true = [r.actual for r in labelled if r.actual is not None]
        y_prob = [r.churn_probability for r in labelled if r.actual is not None]
        baseline = _baseline_metrics()
        performance = detect_concept_drift(
            y_true,
            y_prob,
            baseline_recall=baseline.get("recall"),
            baseline_roc_auc=baseline.get("roc_auc"),
            drop_threshold=policy.perf_drop_threshold,
        )

    decision = should_retrain(
        data_drift=data_drift,
        prediction_drift=prediction_drift,
        performance=performance,
        policy=policy,
        last_retrain_ts=store.last_retrain_ts(),
        retrains_today=store.retrains_today(),
    )
    decision.signals["n_window_rows"] = len(current)
    decision.signals["n_reference_rows"] = len(reference)
    decision.signals.setdefault("data_drifted_columns", data_drift.drifted_columns)

    if write_reports:
        paths = save_report(data_drift)
        decision.signals["report"] = {k: str(v) for k, v in paths.items()}

    from src.monitoring import metrics

    metrics.set_drift_metrics(
        data_drift.drift_share,
        performance.recall if performance and performance.recall is not None else 0.0,
    )
    logger.info("monitoring decision: %s", decision.reason)
    return decision


def _load_reference():
    """Reference = the training distribution of the served model."""
    import pandas as pd

    path = _reference_path()
    if path is not None and path.exists():
        return pd.read_parquet(path)
    return None


def _reference_path():
    from pathlib import Path

    for candidate in (
        Path(config.MONITORING_DIR) / "reference.parquet",
        Path(config.MONITORING_DIR) / "holdout.parquet",
    ):
        if candidate.exists():
            return candidate
    return None


def _reference_probabilities(reference):
    """Probabilities on the reference set, from the served champion."""
    import numpy as np

    cache = _reference_prob_cache()
    if cache is not None:
        return cache
    try:
        from src.schema import FEATURES

        path = _reference_path()
        if path is None:
            return None
        model = _load_champion()
        if model is None:
            return None
        probs = _raw(model).predict_proba(reference[FEATURES])[:, 1]
        _REFERENCE_PROB_CACHE["probs"] = np.asarray(probs)
        return _REFERENCE_PROB_CACHE["probs"]
    except Exception:
        logger.warning("could not score the reference set", exc_info=True)
        return None


_REFERENCE_PROB_CACHE: dict[str, Any] = {}


def _raw(model: Any) -> Any:
    """Unwrap an MLflow PyFuncModel to the sklearn estimator (has predict_proba)."""
    if hasattr(model, "get_raw_model"):
        try:
            return model.get_raw_model()
        except Exception:
            return model
    return model


def _reference_prob_cache():
    return _REFERENCE_PROB_CACHE.get("probs")


def _load_champion():
    import mlflow.pyfunc

    from src import config as cfg
    from src.train_flow import setup_mlflow

    try:
        setup_mlflow()
        return mlflow.pyfunc.load_model(f"models:/{cfg.MODEL_NAME}@{cfg.CHAMPION_ALIAS}")
    except Exception:
        return None


def _baseline_metrics() -> dict[str, Any]:
    """Validation metrics of the champion, used as the performance baseline."""
    try:
        from mlflow import MlflowClient

        from src import config as cfg

        c = MlflowClient()
        mv = c.get_model_version_by_alias(cfg.MODEL_NAME, cfg.CHAMPION_ALIAS)
        run = c.get_run(mv.run_id)
        return {
            "recall": run.data.metrics.get("holdout_recall"),
            "roc_auc": run.data.metrics.get("holdout_roc_auc"),
        }
    except Exception:
        return {}

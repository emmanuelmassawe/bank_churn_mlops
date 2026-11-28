"""should_retrain: every branch, including the cost guardrails."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.monitoring.decision import RetrainPolicy, should_retrain
from src.monitoring.drift import (
    DriftReport,
    PerformanceReport,
    PredictionDrift,
)

POLICY = RetrainPolicy(cooldown_hours=24, max_retrains_per_day=2)

NO_DRIFT = DriftReport(drift_share=0.0, threshold=0.3)
DRIFT = DriftReport(drift_share=0.6, drifted_columns=["Age"], threshold=0.3)
MILD = DriftReport(drift_share=0.35, drifted_columns=["Age"], threshold=0.3)
SKIPPED = DriftReport(drift_share=0.0, skipped=True, skip_reason="too small")

NO_PRED = PredictionDrift(0.2, 0.2, 0.2, 0.2, psi=0.01, drifted=False)
PRED = PredictionDrift(0.2, 0.4, 0.2, 0.4, psi=0.35, drifted=True)

OK_PERF = PerformanceReport(n_labelled=200, recall=0.6, roc_auc=0.8, dropped=False)
BAD_PERF = PerformanceReport(n_labelled=200, recall=0.2, roc_auc=0.55, dropped=True)


def decide(**kwargs):
    base = {
        "data_drift": NO_DRIFT,
        "prediction_drift": NO_PRED,
        "performance": OK_PERF,
        "policy": POLICY,
        "last_retrain_ts": None,
        "retrains_today": 0,
        "now": time.time(),
    }
    base.update(kwargs)
    return should_retrain(**base)


def test_no_signal_no_retrain():
    d = decide()
    assert d.trigger is False
    assert d.severity == "none"
    assert "no actionable drift" in d.reason


def test_concept_drift_triggers_high_severity():
    d = decide(performance=BAD_PERF)
    assert d.trigger is True
    assert d.severity == "high"
    assert "concept drift" in d.reason


def test_data_drift_triggers():
    d = decide(data_drift=DRIFT)
    assert d.trigger is True
    assert "data drift" in d.reason
    assert d.severity == "high"


def test_mild_data_drift_is_medium():
    d = decide(data_drift=MILD)
    assert d.trigger is True
    assert d.severity == "medium"


def test_prediction_drift_triggers_low_severity():
    d = decide(prediction_drift=PRED)
    assert d.trigger is True
    assert d.severity == "low"
    assert "prediction drift" in d.reason


def test_concept_beats_data_drift_in_reason():
    d = decide(data_drift=DRIFT, performance=BAD_PERF)
    assert "concept drift" in d.reason


def test_skipped_window_does_not_trigger():
    d = decide(data_drift=SKIPPED)
    assert d.trigger is False


def test_cooldown_suppresses_retrain():
    d = decide(data_drift=DRIFT, last_retrain_ts=time.time() - 3600)  # 1h ago
    assert d.trigger is False
    assert "cooldown" in d.reason


def test_cooldown_expires():
    d = decide(data_drift=DRIFT, last_retrain_ts=time.time() - 25 * 3600)
    assert d.trigger is True


def test_daily_cap_suppresses_retrain():
    d = decide(data_drift=DRIFT, retrains_today=2)
    assert d.trigger is False
    assert "daily cap" in d.reason


def test_daily_cap_boundary():
    d = decide(data_drift=DRIFT, retrains_today=1)
    assert d.trigger is True


def test_cooldown_checked_before_daily_cap():
    """Cooldown is reported first; both are applied."""
    d = decide(
        data_drift=DRIFT,
        last_retrain_ts=time.time() - 60,
        retrains_today=5,
    )
    assert d.trigger is False
    assert "cooldown" in d.reason


def test_signals_are_exposed_for_reporting():
    d = decide(data_drift=DRIFT, prediction_drift=PRED, performance=OK_PERF)
    assert d.signals["data_drift_share"] == 0.6
    assert d.signals["prediction_psi"] == 0.35
    assert d.signals["recall"] == 0.6


def test_decision_serialises():
    d = decide(data_drift=DRIFT)
    payload = d.as_dict()
    assert set(payload) == {"trigger", "reason", "severity", "signals"}


def test_policy_defaults_come_from_config():
    p = RetrainPolicy()
    assert p.cooldown_hours > 0
    assert p.max_retrains_per_day >= 1


def test_all_none_inputs_do_not_crash():
    d = should_retrain(
        data_drift=None,
        prediction_drift=None,
        performance=None,
        policy=POLICY,
    )
    assert d.trigger is False

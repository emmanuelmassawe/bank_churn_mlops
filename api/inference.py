"""Inference engine: preprocessing + prediction, kept out of the routers.

Kept separate so the hot path is a small, profileable unit and so shadow
inference can reuse it without going through HTTP.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd

from src.schema import FEATURES, INTEGER_FEATURES

logger = logging.getLogger(__name__)


def frame_from_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build one DataFrame for all rows (vectorised, never a per-row loop).

    Integer-typed training columns are cast back to integers so the model's
    MLflow signature accepts them; without this a float64 payload is rejected
    with "cannot safely convert float64 to int64".
    """
    frame = pd.DataFrame(rows, columns=FEATURES)
    for col in INTEGER_FEATURES:
        if col in frame.columns:
            frame[col] = frame[col].astype("int64")
    return frame


def raw_estimator(model: Any) -> Any:
    """Return the wrapped sklearn estimator when given an MLflow ``PyFuncModel``.

    ``mlflow.pyfunc.PyFuncModel`` exposes only ``predict`` (hard labels). The churn
    *probability* — which the response contract, the canary comparison and the
    shadow agreement check all need — lives on the wrapped ``imblearn.Pipeline``,
    reachable through ``get_raw_model()``. Without this unwrap every probability
    silently becomes 0.0 or 1.0 (ADR-001).
    """
    if hasattr(model, "get_raw_model"):
        try:
            return model.get_raw_model()
        except Exception:
            return model
    return model


def positive_probability(model: Any, frame: pd.DataFrame) -> list[float]:
    """Probability of churn, falling back to hard labels only as a last resort."""
    estimator = raw_estimator(model)
    if hasattr(estimator, "predict_proba"):
        try:
            proba = estimator.predict_proba(frame)
            return [float(p[1]) for p in proba]
        except Exception:
            logger.warning("predict_proba failed; falling back to predict()")
    preds = model.predict(frame)
    return [float(p) for p in preds]


def predict_frame(model: Any, frame: pd.DataFrame) -> tuple[list[int], list[float], float]:
    """Return ``(predictions, probabilities, elapsed_ms)`` for a whole frame."""
    started = time.perf_counter()
    probs = positive_probability(model, frame)
    preds = [1 if p >= 0.5 else 0 for p in probs]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return preds, probs, elapsed_ms


def warm_up(model: Any, n: int = 5) -> bool:
    """Run throwaway predictions so the first real request is not the slowest."""
    try:
        sample = frame_from_rows(
            [
                {
                    "CreditScore": 650.0,
                    "Geography": "France",
                    "Gender": "Male",
                    "Age": 35.0,
                    "Tenure": 5.0,
                    "Balance": 100000.0,
                    "NumOfProducts": 2.0,
                    "HasCrCard": 1.0,
                    "IsActiveMember": 1.0,
                    "EstimatedSalary": 100000.0,
                    "Satisfaction Score": 3.0,
                    "Card Type": "GOLD",
                    "Point Earned": 500.0,
                }
            ]
            * n
        )
        model.predict(sample)
        return True
    except Exception:
        logger.exception("warm-up failed")
        return False

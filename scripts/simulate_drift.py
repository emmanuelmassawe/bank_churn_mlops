#!/usr/bin/env python3
"""Generate production-like traffic to demo drift.

Writes directly into the prediction log (no HTTP needed), so the demo runs
offline. Use ``--via-api`` to drive a live server instead.

Modes
-----
* ``none``      — same distribution as the reference; must NOT trigger.
* ``covariate`` — inputs shift (Age +15, Balance x2, Geography mix changes).
* ``concept``   — the input distribution is unchanged but the feature->churn
  relationship inverts for a segment. This is invisible to data drift and is
  the case that justifies a performance/recall monitor.
* ``both``      — covariate + concept.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.download_data import generate_synthetic  # noqa: E402
from src.monitoring.store import PredictionRecord, make_store  # noqa: E402
from src.schema import FEATURES  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("simulate_drift")


def _apply_covariate(df, rng):
    """Shift the input distribution."""
    df = df.copy()
    df["Age"] = np.clip(df["Age"] + 15, 18, 100)
    df["Balance"] = df["Balance"] * 2.0
    df["EstimatedSalary"] = df["EstimatedSalary"] * 1.4
    # Change the geography mix towards Germany (higher churn historically).
    df["Geography"] = rng.choice(["Germany", "France", "Spain"], len(df), p=[0.6, 0.3, 0.1])
    return df


def _apply_concept(df, rng):
    """Flip the churn relationship for active members.

    Inputs are untouched, so data drift stays at zero. Only the label
    relationship changed — exactly what concept drift means, and why labels
    (not inputs) eventually prove it.
    """
    df = df.copy()
    mask = df["IsActiveMember"] == 1
    flip = mask & (rng.random(len(df)) < 0.55)
    df.loc[flip, "Exited"] = 1 - df.loc[flip, "Exited"]
    return df


def simulate(
    mode: str = "covariate",
    n_requests: int = 800,
    seed: int = 7,
    *,
    store=None,
    label_fraction: float = 1.0,
    model=None,
    model_version: str = "sim",
) -> int:
    """Write ``n_requests`` synthetic predictions into the store.

    Probabilities come from the **deployed model** when one is supplied, so the
    logged scores are realistic and the concept-drift path (live recall vs the
    baseline) actually has something to measure. Without a model a crude
    probability is used and concept drift can never be detected.

    Returns the number of rows written.
    """
    rng = np.random.default_rng(seed)
    df = generate_synthetic(n_rows=n_requests, seed=seed)

    if mode in ("covariate", "both"):
        df = _apply_covariate(df, rng)
    if mode in ("concept", "both"):
        df = _apply_concept(df, rng)

    if model is None:
        model = _load_champion()
        model_version = "champion"

    store = store or make_store()
    now = time.time()
    frame = df[FEATURES]

    # Score with the *deployed* model whenever we have one. Deriving the
    # probability from the label (as this simulator used to) leaks the target:
    # it made live ROC-AUC exactly 1.0 and hid the concept drift the demo is
    # meant to show.
    probabilities: list[float] | None = None
    if model is not None:
        with contextlib.suppress(Exception):
            probabilities = [float(p) for p in np.asarray(_raw(model).predict_proba(frame))[:, 1]]
            logger.info("scored %d rows with the served model", len(probabilities))

    records = []
    for i, (_, row) in enumerate(df.iterrows()):
        features = {f: row[f] for f in FEATURES}
        if probabilities is not None:
            probability = probabilities[i]
        else:
            # Crude stand-in when no model is available. Recorded as a
            # synthetic score, never as a real prediction.
            probability = float(np.clip(0.15 + 0.5 * bool(row["Exited"]), 0, 1))
        labelled = rng.random() < label_fraction
        records.append(
            PredictionRecord(
                request_id=f"sim-{mode}-{seed}-{i}",
                ts=now - (n_requests - i),  # spread across time
                served_by="champion",
                features=features,
                model_version=model_version,
                churn_probability=probability,
                prediction=1 if probability >= 0.5 else 0,
                latency_ms=float(rng.uniform(2, 8)),
                actual=int(row["Exited"]) if labelled else None,
                feedback_ts=(now if labelled else None),
            )
        )
    written = store.insert_many(records)
    logger.info("wrote %d records (mode=%s, labelled=%.0f%%)", written, mode, label_fraction * 100)
    return written


def _raw(model: Any) -> Any:
    """Unwrap a PyFuncModel to the sklearn estimator it wraps."""
    from api.inference import raw_estimator

    return raw_estimator(model)


def _load_champion():
    """Best-effort load of the served champion for realistic scoring."""
    try:
        import mlflow.pyfunc

        from src import config
        from src.train_flow import setup_mlflow

        setup_mlflow()
        return mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")
    except Exception:
        logger.warning("champion unavailable; using synthetic probabilities")
        return None


def simulate_via_api(mode: str, n_requests: int, seed: int, base_url: str) -> int:
    """Drive a live server through HTTP (predict + feedback)."""
    import urllib.request

    rng = np.random.default_rng(seed)
    df = generate_synthetic(n_rows=n_requests, seed=seed)
    if mode in ("covariate", "both"):
        df = _apply_covariate(df, rng)
    if mode in ("concept", "both"):
        df = _apply_concept(df, rng)

    payload_template = {
        "CreditScore": 650,
        "Geography": "France",
        "Gender": "Male",
        "Age": 35,
        "Tenure": 5,
        "Balance": 100000,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 100000,
        "Satisfaction_Score": 3,
        "Card_Type": "GOLD",
        "Point_Earned": 500,
    }
    api_map = {
        "Satisfaction Score": "Satisfaction_Score",
        "Card Type": "Card_Type",
        "Point Earned": "Point_Earned",
    }

    sent = 0
    for _, row in df.iterrows():
        body = dict(payload_template)
        for feature in FEATURES:
            key = api_map.get(feature, feature)
            body[key] = row[feature]
        req = urllib.request.Request(
            f"{base_url}/v1/predict",
            data=__import__("json").dumps({"data": [body]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                result = __import__("json").loads(resp.read())
            rid = result["predictions"][0]["request_id"]
            fb = urllib.request.Request(
                f"{base_url}/v1/feedback",
                data=__import__("json")
                .dumps({"request_id": rid, "actual": int(row["Exited"])})
                .encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(fb, timeout=10)
            sent += 1
        except Exception as exc:
            logger.warning("request failed: %s", exc)
    return sent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", default="covariate", choices=["none", "covariate", "concept", "both"]
    )
    parser.add_argument("--requests", type=int, default=800)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--label-fraction", type=float, default=1.0)
    parser.add_argument("--via-api", default="", help="base URL, e.g. http://localhost:8000")
    args = parser.parse_args(argv)

    if args.via_api:
        n = simulate_via_api(args.mode, args.requests, args.seed, args.via_api)
    else:
        n = simulate(args.mode, args.requests, args.seed, label_fraction=args.label_fraction)
    print(f"generated {n} requests (mode={args.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

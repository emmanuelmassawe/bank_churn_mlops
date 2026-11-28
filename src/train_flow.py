"""Training: split, fit, evaluate, register with aliases.

Design notes
------------
* The **holdout** split is created with a fixed seed and saved to disk, so every
  retrain is compared against the *same* rows. Comparing two models on
  different holdouts is not a comparison.
* The **reference dataset** (training features) is logged as a model artefact so
  monitoring always knows what "no drift" means for that exact version.
* Model versions are addressed with **aliases** (``champion`` / ``challenger``),
  not stages — MLflow stages are deprecated in 3.x.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.evaluate import evaluate
from src.pipeline import build_pipeline
from src.schema import COLUMNS_TO_DROP, FEATURES, TARGET

logger = logging.getLogger(__name__)

# DagsHub's UI hands out the URI without the `.mlflow` suffix; MLflow needs it.
from src.tracking_uri import normalise_tracking_uri  # noqa: E402

HOLDOUT_PATH = Path(config.MONITORING_DIR) / "holdout.parquet"


@dataclass
class TrainResult:
    """Everything the caller (flow, CLI, tests) needs about a training run."""

    version: str
    metrics: dict[str, Any]
    run_id: str
    model_uri: str
    holdout: pd.DataFrame


def data_hash(df: pd.DataFrame) -> str:
    """Stable hash of the training data, for reproducibility tags."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()[:16]


def git_sha() -> str:
    """Current commit, or ``unknown`` outside a checkout."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def setup_mlflow() -> None:
    """Point MLflow at the configured tracking server."""
    uri = os.getenv("MLFLOW_TRACKING_URI", config.MLFLOW_TRACKING_URI)
    if not uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI is not set. For local use:\n"
            "  export MLFLOW_TRACKING_URI=sqlite:///mlflow.db\n"
            "For DagsHub, set the DagsHub tracking URI plus credentials."
        )
    uri = normalise_tracking_uri(uri)
    mlflow.set_tracking_uri(uri)
    for key in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        if v := os.getenv(key):
            os.environ[key] = v

    # A remote tracking server with no credentials does not fail here — it fails
    # later, deep inside the first registry call, as a bare 401 from the tracking
    # host. That is how the Render deploy reported it:
    #   "registered-models/alias failed with error code 401 != 200"
    # Name the cause at the point of configuration instead.
    remote = uri.startswith(("http://", "https://"))
    if remote and not (
        os.getenv("MLFLOW_TRACKING_USERNAME") and os.getenv("MLFLOW_TRACKING_PASSWORD")
    ):
        logger.warning(
            "MLFLOW_TRACKING_URI=%s is remote but MLFLOW_TRACKING_USERNAME/"
            "MLFLOW_TRACKING_PASSWORD are not both set; registry calls will "
            "fail with 401. Set both, or point MLFLOW_TRACKING_URI at a local "
            "sqlite registry (sqlite:////data/mlflow.db).",
            uri,
        )


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load and clean the raw CSV."""
    data_path = Path(path or config.DATA_PATH)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run `make data` "
            "(synthetic, offline) or `python scripts/download_data.py --mode download --url ...`."
        )
    df = pd.read_csv(data_path)
    drop = [c for c in COLUMNS_TO_DROP if c in df.columns]
    return df.drop(columns=drop)


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Split into train / validation / fixed holdout.

    Returns:
        ``(x_train, x_val, y_train, y_val, holdout_df)`` where ``holdout_df``
        contains features + target and is persisted for reuse by later retrains.
    """
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    # Fixed, reproducible holdout — identical for every retrain.
    x_tmp, x_hold, y_tmp, y_hold = train_test_split(
        X,
        y,
        test_size=config.HOLDOUT_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    val_fraction = config.VAL_SIZE / (1 - config.HOLDOUT_SIZE)
    x_train, x_val, y_train, y_val = train_test_split(
        x_tmp,
        y_tmp,
        test_size=val_fraction,
        random_state=config.RANDOM_STATE,
        stratify=y_tmp,
    )

    holdout = x_hold.copy()
    holdout[TARGET] = y_hold.values
    return x_train, x_val, y_train, y_val, holdout


def train(
    data_path: str | Path | None = None,
    *,
    params: dict[str, Any] | None = None,
    register: bool = True,
    set_champion: bool = False,
    alias: str = config.CHALLENGER_ALIAS,
    frame: pd.DataFrame | None = None,
) -> TrainResult:
    """Train, evaluate, log and (optionally) register a model.

    Args:
        data_path: override the dataset path.
        params: forest hyper-parameters (``n_estimators``, ``max_depth``,
            ``max_samples``).
        register: register the version in the MLflow model registry.
        set_champion: point the ``champion`` alias at this version (bootstrap
            only — normal promotion goes through the gate).
        alias: alias to assign when ``register`` is True.
    """
    params = params or {}
    setup_mlflow()
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    # ``frame`` lets the cold path train on bootstrap data *plus* labelled
    # production traffic. Without it a retrain would fit the same rows with the
    # same seed and produce a byte-identical model -- a no-op that would still
    # pass a naive gate.
    df = load_dataset(data_path) if frame is None else frame.reset_index(drop=True)
    x_train, x_val, y_train, y_val, holdout = split_data(df)
    logger.info("split: train=%s val=%s holdout=%s", x_train.shape, x_val.shape, holdout.shape)

    pipe = build_pipeline(**params)
    pipe.fit(x_train, y_train)

    val_metrics = evaluate(pipe, x_val, y_val)
    holdout_metrics = evaluate(pipe, holdout[FEATURES], holdout[TARGET])
    logger.info(
        "val roc_auc=%.4f pr_auc=%.4f recall=%.4f",
        val_metrics["roc_auc"],
        val_metrics["pr_auc"],
        val_metrics["recall"],
    )

    Path(config.MONITORING_DIR).mkdir(parents=True, exist_ok=True)
    holdout.to_parquet(HOLDOUT_PATH, index=False)

    reference = x_train.copy()
    reference[TARGET] = y_train.values
    ref_path = Path(config.MONITORING_DIR) / "reference.parquet"
    reference.to_parquet(ref_path, index=False)

    with mlflow.start_run(run_name=f"train-{git_sha()}") as run:
        mlflow.log_params({**params, "holdout_size": config.HOLDOUT_SIZE})
        for k, v in holdout_metrics.items():
            if isinstance(v, (int, float)) and v is not None:
                mlflow.log_metric(f"holdout_{k}", float(v))
        for k, v in val_metrics.items():
            if isinstance(v, (int, float)) and v is not None:
                mlflow.log_metric(f"val_{k}", float(v))
        mlflow.set_tags(
            {
                "git_sha": git_sha(),
                "data_hash": data_hash(df),
                "n_rows": str(len(df)),
                "data_source": "bootstrap+production" if frame is not None else "bootstrap",
                "churn_rate": f"{df[TARGET].mean():.4f}",
            }
        )
        mlflow.log_artifact(str(ref_path), artifact_path="reference")

        from mlflow.models import infer_signature

        signature = infer_signature(x_train.head(50), pipe.predict(x_train.head(50)))
        model_info = mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            signature=signature,
            input_example=x_train.head(3),
            serialization_format="cloudpickle",
            registered_model_name=config.MODEL_NAME if register else None,
        )
        run_id = run.info.run_id

    version = "0"
    if register:
        client = MlflowClient()
        versions = client.search_model_versions(f"name='{config.MODEL_NAME}'")
        matches = [v for v in versions if v.run_id == run_id]
        version = matches[0].version if matches else "0"
        if version != "0":
            client.set_registered_model_alias(config.MODEL_NAME, alias, version)
            logger.info("alias @%s -> version %s", alias, version)
        if set_champion and version != "0":
            client.set_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS, version)
            logger.info("alias @%s -> version %s (bootstrap)", config.CHAMPION_ALIAS, version)

    return TrainResult(
        version=version,
        metrics=holdout_metrics,
        run_id=run_id,
        model_uri=model_info.model_uri,
        holdout=holdout,
    )


def load_holdout() -> pd.DataFrame:
    """Load the persisted fixed holdout."""
    if not HOLDOUT_PATH.exists():
        raise FileNotFoundError(
            f"Fixed holdout missing at {HOLDOUT_PATH}. Run training once first."
        )
    return pd.read_parquet(HOLDOUT_PATH)


def metrics_json(metrics: dict[str, Any]) -> str:
    """Compact JSON for logs / step summaries."""
    keep = {k: metrics[k] for k in ("roc_auc", "pr_auc", "recall", "precision", "f1")}
    return json.dumps(keep, indent=2)


if __name__ == "__main__":  # pragma: no cover
    # Bootstrap only when explicitly asked: promoting champion on every run
    # would destroy the previous_champion alias that rollback depends on.
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="also point @champion at this version (first run only)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    result = train(set_champion=args.bootstrap)
    print(metrics_json(result.metrics))

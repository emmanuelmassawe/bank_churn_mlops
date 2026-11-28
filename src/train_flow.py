"""Train the churn model and register it in MLflow.

Run from the repo root:

    python src/train_flow.py

Required environment variables (never hardcode them):
    MLFLOW_TRACKING_URI
    MLFLOW_TRACKING_USERNAME   (optional for a local registry)
    MLFLOW_TRACKING_PASSWORD   (optional for a local registry)

The training data must exist at config.DATA_PATH; it is not committed to git
(see .gitignore). See the README for how to fetch it.
"""

import os
import sys

# Allow "python src/train_flow.py" to import config/pipeline from this folder.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlflow
import mlflow.sklearn
import pandas as pd
from prefect import flow, task
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from config import (
    COLUMNS_TO_DROP,
    DATA_PATH,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from pipeline import build_pipeline


@task
def loading_data():
    print(f"📂 Loading data from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Training data not found at {DATA_PATH}. "
            "Download it and place it there (see README) or set DATA_PATH."
        )
    df = pd.read_csv(DATA_PATH)

    # Drop columns (only those that are actually present).
    to_drop = [c for c in COLUMNS_TO_DROP if c in df.columns]
    df = df.drop(columns=to_drop)
    print(f"✅ Data shape after cleaning: {df.shape}")

    return df


@task
def train_split(df):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"✅ Train shape: {x_train.shape}, Test shape: {x_test.shape}")
    return x_train, x_test, y_train, y_test


@task
def train_log(x_train, x_test, y_train, y_test):
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "bank-churn-experiment"))

    with mlflow.start_run() as run:
        print(f"🔬 MLflow Run ID: {run.info.run_id}")

        pipe = build_pipeline()
        pipe.fit(x_train, y_train)

        y_pred = pipe.predict(x_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)

        print(report)
        print(f"✅ Accuracy: {acc:.4f}, F1 Score: {f1:.4f}")

        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("random_state", RANDOM_STATE)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        model_name = os.getenv("MODEL_NAME", "bank-churn-model")

        # The pipeline contains an imblearn Pipeline + SMOTE, which the default
        # 'skops' serialization refuses to write ("untrusted types"). We own this
        # model, so we log it with cloudpickle instead.
        mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            registered_model_name=model_name,
            serialization_format="cloudpickle",
        )

        print(f"✅ Model '{model_name}' registered successfully!")
        return acc


@flow(name="bank-churn-train-flow", log_prints=True)
def training_flow():
    print("🚀 Starting Training Flow...")

    if not MLFLOW_TRACKING_URI:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI is not set. Export MLFLOW_TRACKING_URI (and "
            "credentials) or use a local registry, e.g. "
            "MLFLOW_TRACKING_URI=sqlite:///mlflow.db"
        )
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    df = loading_data()
    x_train, x_test, y_train, y_test = train_split(df)
    acc = train_log(x_train, x_test, y_train, y_test)

    print(f"✅ Training Complete! Final Accuracy: {acc:.4f}")


if __name__ == "__main__":
    training_flow()

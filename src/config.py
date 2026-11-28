"""Configuration, read once from the environment. No secrets in code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional at runtime
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

# --- paths -----------------------------------------------------------------
DATA_PATH = os.getenv("DATA_PATH", "data/customer-churn-Records.csv")
MONITORING_DIR = Path(os.getenv("MONITORING_DIR", "data/monitoring"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "reports"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))

# --- MLflow ----------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")
MLFLOW_TRACKING_USERNAME = os.getenv("MLFLOW_TRACKING_USERNAME", "")
MLFLOW_TRACKING_PASSWORD = os.getenv("MLFLOW_TRACKING_PASSWORD", "")

MODEL_NAME = os.getenv("MODEL_NAME", "bank-churn-model")
CHAMPION_ALIAS = os.getenv("CHAMPION_ALIAS", "champion")
CHALLENGER_ALIAS = os.getenv("CHALLENGER_ALIAS", "challenger")
PREVIOUS_CHAMPION_ALIAS = os.getenv("PREVIOUS_CHAMPION_ALIAS", "previous_champion")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "bank-churn-experiment")
MONITORING_EXPERIMENT = os.getenv("MLFLOW_MONITORING_EXPERIMENT", "monitoring")

# --- training --------------------------------------------------------------
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
VAL_SIZE = float(os.getenv("VAL_SIZE", "0.15"))
HOLDOUT_SIZE = float(os.getenv("HOLDOUT_SIZE", "0.15"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))

# --- drift -----------------------------------------------------------------
DRIFT_SHARE_THRESHOLD = float(os.getenv("DRIFT_SHARE_THRESHOLD", "0.3"))
MIN_WINDOW_SIZE = int(os.getenv("MIN_WINDOW_SIZE", "500"))
PERF_DROP_THRESHOLD = float(os.getenv("PERF_DROP_THRESHOLD", "0.05"))
DRIFT_WINDOW_ROWS = int(os.getenv("DRIFT_WINDOW_ROWS", "5000"))

# --- retraining policy -----------------------------------------------------
RETRAIN_COOLDOWN_HOURS = float(os.getenv("RETRAIN_COOLDOWN_HOURS", "24"))
MAX_RETRAINS_PER_DAY = int(os.getenv("MAX_RETRAINS_PER_DAY", "2"))
AUTO_PROMOTE = os.getenv("AUTO_PROMOTE", "true").lower() in {"1", "true", "yes"}
GATE_MAX_ROC_AUC_DROP = float(os.getenv("GATE_MAX_ROC_AUC_DROP", "0.005"))
GATE_MIN_RECALL_GAIN = float(os.getenv("GATE_MIN_RECALL_GAIN", "0.02"))

# --- rollout ---------------------------------------------------------------
CANARY_STEPS = [int(x) for x in os.getenv("CANARY_STEPS", "5,25,50,100").split(",")]
MIN_SHADOW_REQUESTS = int(os.getenv("MIN_SHADOW_REQUESTS", "50"))
MAX_P95_LATENCY_RATIO = float(os.getenv("MAX_P95_LATENCY_RATIO", "1.2"))
MIN_AGREEMENT_RATE = float(os.getenv("MIN_AGREEMENT_RATE", "0.80"))
MAX_ERROR_RATE = float(os.getenv("MAX_ERROR_RATE", "0.05"))
ROLLOUT_STATE_TTL_SECONDS = float(os.getenv("ROLLOUT_STATE_TTL_SECONDS", "5"))

# --- serving ---------------------------------------------------------------
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
LOG_QUEUE_MAX = int(os.getenv("LOG_QUEUE_MAX", "10000"))
LOG_FLUSH_INTERVAL_SECONDS = float(os.getenv("LOG_FLUSH_INTERVAL_SECONDS", "2"))
LOG_FLUSH_BATCH_SIZE = int(os.getenv("LOG_FLUSH_BATCH_SIZE", "100"))
MAX_BATCH_ROWS = int(os.getenv("MAX_BATCH_ROWS", "1000"))

# --- storage ---------------------------------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL", "")
SQLITE_PATH = os.getenv("SQLITE_PATH", "data/monitoring/predictions.db")


@dataclass(frozen=True)
class Settings:
    """Typed snapshot of the settings, for dependency injection."""

    model_name: str = MODEL_NAME
    champion_alias: str = CHAMPION_ALIAS
    challenger_alias: str = CHALLENGER_ALIAS
    tracking_uri: str = MLFLOW_TRACKING_URI
    data_path: str = DATA_PATH
    random_state: int = RANDOM_STATE
    allowed_origins: list[str] = field(default_factory=lambda: list(ALLOWED_ORIGINS))
    admin_token: str = ADMIN_TOKEN
    max_batch_rows: int = MAX_BATCH_ROWS


def get_settings() -> Settings:
    """Return settings (FastAPI dependency)."""
    return Settings()


def ensure_dirs() -> None:
    """Create the writable directories the pipeline needs."""
    for path in (MONITORING_DIR, REPORTS_DIR, MODEL_DIR):
        Path(path).mkdir(parents=True, exist_ok=True)

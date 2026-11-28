"""
Configuration file - DagsHub na MLflow settings.

Credentials are read from the environment ONLY. Never hardcode tokens here.
Locally, put them in a .env file (gitignored); in CI/Docker, use secrets.
"""
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

# DagsHub credentials (from environment)
DAGSHUB_USERNAME = os.getenv("MLFLOW_TRACKING_USERNAME") or os.getenv("DAGSHUB_USERNAME")
DAGSHUB_REPO_NAME = os.getenv("DAGSHUB_REPO_NAME", "bank_churn_mlops")
DAGSHUB_TOKEN = os.getenv("MLFLOW_TRACKING_PASSWORD") or os.getenv("DAGSHUB_TOKEN")

# MLflow tracking URI: explicit env var wins, otherwise derive from DagsHub settings.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
if not MLFLOW_TRACKING_URI and DAGSHUB_USERNAME:
    MLFLOW_TRACKING_URI = (
        f"https://dagshub.com/{DAGSHUB_USERNAME}/{DAGSHUB_REPO_NAME}.mlflow"
    )

# Set environment variables (only if the values exist).
if MLFLOW_TRACKING_URI:
    os.environ["MLFLOW_TRACKING_URI"] = MLFLOW_TRACKING_URI
if DAGSHUB_USERNAME:
    os.environ["MLFLOW_TRACKING_USERNAME"] = DAGSHUB_USERNAME
if DAGSHUB_TOKEN:
    os.environ["MLFLOW_TRACKING_PASSWORD"] = DAGSHUB_TOKEN

# Data paths
DATA_PATH = os.getenv("DATA_PATH", "data/customer-churn-Records.csv")

# Model settings
TARGET_COLUMN = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Complain"]

# Train/test split
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))

print("✅ Config loaded successfully!")

"""Tests for the FastAPI layer.

The model is stubbed out so the tests need no MLflow server and no network.
"""

import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
os.environ["SKIP_MODEL_LOAD"] = "1"

from api import app as app_module

VALID_CUSTOMER = {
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


class StubModel:
    """Records the DataFrame it receives so we can assert column mapping."""

    def __init__(self, labels=(1, 0)):
        self.labels = list(labels)
        self.last_df = None

    def predict(self, df):
        self.last_df = df
        # Pad so a 2-row request gets both configured labels.
        vals = self.labels[: len(df)]
        vals += [0] * (len(df) - len(vals))
        return np.array(vals)

    def predict_proba(self, df):
        """Drive probabilities from the configured labels (0 -> 0.2, 1 -> 0.9)."""
        probs = np.array([0.9 if v == 1 else 0.2 for v in self.predict(df)])
        return np.column_stack([1 - probs, probs])


@pytest.fixture
def client():
    """Install the stub as the champion through the dependency-injected registry."""
    from api.deps import get_registry

    registry = get_registry()
    registry.champion = StubModel()
    registry.champion_version = "stub-1"
    registry.warm = True
    registry.load_error = None
    with TestClient(app_module.app) as c:
        yield c


def test_home(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Bank Churn" in r.json()["message"]


def test_health_reports_model_loaded(client):
    body = client.get("/health").json()
    assert body["model_loaded"] is True
    assert body["status"].startswith("ok")


def test_predict_success(client):
    r = client.post("/predict", json={"data": [VALID_CUSTOMER]})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success"
    assert body["predictions"][0]["prediction"] == 1
    assert body["predictions"][0]["customer_index"] == 1


def test_predict_maps_column_names_for_pipeline(client):
    client.post("/predict", json={"data": [VALID_CUSTOMER]})
    from api.deps import get_registry

    df = get_registry().champion.last_df
    # The training pipeline expects the CSV names, not the API names.
    for col in ("Satisfaction Score", "Card Type", "Point Earned"):
        assert col in df.columns
    for col in ("Satisfaction_Score", "Card_Type", "Point_Earned"):
        assert col not in df.columns


def test_predict_multiple_rows(client):
    from api.deps import get_registry

    get_registry().champion = StubModel(labels=(1, 0))
    r = client.post("/predict", json={"data": [VALID_CUSTOMER, VALID_CUSTOMER]})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert [p["prediction"] for p in preds] == [1, 0]
    assert [p["customer_index"] for p in preds] == [1, 2]


def test_predict_validation_error_on_missing_field(client):
    bad = dict(VALID_CUSTOMER)
    del bad["Age"]
    r = client.post("/predict", json={"data": [bad]})
    assert r.status_code == 422


def test_predict_503_when_model_missing(client):
    from api.deps import get_registry

    registry = get_registry()
    registry.champion = None
    registry.warm = False
    registry.load_error = "registry unreachable"
    r = client.post("/predict", json={"data": [VALID_CUSTOMER]})
    assert r.status_code == 503
    body = r.json()
    assert "Model not loaded" in (body.get("title") or body.get("detail") or "")


def test_startup_does_not_crash_without_credentials():
    """Regression test: missing env vars used to raise on import/startup."""
    for key in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        os.environ.pop(key, None)
    os.environ["SKIP_MODEL_LOAD"] = "1"
    with TestClient(app_module.app) as c:
        assert c.get("/health").status_code == 200

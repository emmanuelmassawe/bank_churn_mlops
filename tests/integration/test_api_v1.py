"""v1 API contract: endpoints, RFC 7807 errors, headers, PII, batch."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
os.environ["SKIP_MODEL_LOAD"] = "1"
os.environ.pop("ADMIN_TOKEN", None)

from api import app as app_module

VALID = {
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


class Stub:
    def predict_proba(self, df):
        probs = np.full(len(df), 0.3)
        return np.column_stack([1 - probs, probs])

    def predict(self, df):
        return np.zeros(len(df), dtype=int)


@pytest.fixture
def client(tmp_path, monkeypatch):
    from api.deps import get_registry, get_state, reset_registry
    from src.monitoring.store import SQLiteStore

    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "p.db"))
    reset_registry()
    registry = get_registry()
    registry.champion = Stub()
    registry.champion_version = "7"
    registry.challenger = None
    registry.warm = True
    registry.load_error = None

    state = get_state()
    state.store = SQLiteStore(tmp_path / "p.db")
    state.log_writer = None
    with TestClient(app_module.app) as c:
        yield c
    state.store = None
    state.log_writer = None


# --- v1 predict -------------------------------------------------------------
def test_v1_predict_shape(client):
    r = client.post("/v1/predict", json={"data": [VALID]})
    assert r.status_code == 200
    body = r.json()
    item = body["predictions"][0]
    for key in ("request_id", "probability", "prediction", "model_version", "label"):
        assert key in item
    assert item["prediction"] == 0
    assert item["probability"] == pytest.approx(0.3, abs=1e-6)


def test_v1_predict_returns_request_id_header(client):
    r = client.post("/v1/predict", json={"data": [VALID]})
    assert len(r.headers["X-Request-ID"]) >= 8
    assert r.headers["X-Model-Version"] == "7"
    assert "dur=" in r.headers["Server-Timing"]


def test_v1_predict_honours_incoming_request_id(client):
    r = client.post("/v1/predict", json={"data": [VALID]}, headers={"X-Request-ID": "my-trace-123"})
    assert r.headers["X-Request-ID"] == "my-trace-123"


def test_batch_predict(client):
    r = client.post("/v1/predict/batch", json={"data": [VALID] * 100})
    assert r.status_code == 200
    body = r.json()
    assert body["n_rows"] == 100
    assert len(body["predictions"]) == 100
    assert body["latency_ms"] > 0


def test_batch_rejects_over_limit(client):
    r = client.post("/v1/predict/batch", json={"data": [VALID] * 1001})
    assert r.status_code == 422


# --- errors -----------------------------------------------------------------
def test_validation_error_is_rfc7807(client):
    bad = dict(VALID)
    del bad["Age"]
    r = client.post("/v1/predict", json={"data": [bad]})
    assert r.status_code == 422
    assert r.headers["content-type"].startswith("application/problem+json")
    body = r.json()
    for key in ("type", "title", "status"):
        assert key in body


def test_out_of_range_rejected(client):
    bad = dict(VALID, Age=150)
    r = client.post("/v1/predict", json={"data": [bad]})
    assert r.status_code == 422


def test_unknown_category_rejected(client):
    bad = dict(VALID, Geography="Atlantis")
    r = client.post("/v1/predict", json={"data": [bad]})
    assert r.status_code == 422


def test_extra_field_rejected(client):
    bad = dict(VALID, Surname="Smith")
    r = client.post("/v1/predict", json={"data": [bad]})
    assert r.status_code == 422


def test_503_has_retry_after(client):
    from api.deps import get_registry

    get_registry().champion = None
    get_registry().warm = False
    get_registry().load_error = "no model"
    r = client.post("/v1/predict", json={"data": [VALID]})
    assert r.status_code == 503
    assert r.headers.get("Retry-After") == "5"


# --- health -----------------------------------------------------------------
def test_healthz_never_depends_on_model(client):
    from api.deps import get_registry

    get_registry().champion = None
    assert client.get("/healthz").json() == {"status": "alive"}


def test_readyz_ready(client):
    body = client.get("/readyz").json()
    assert body["status"] == "ready"
    assert body["champion_version"] == "7"


def test_readyz_not_ready(client):
    from api.deps import get_registry

    get_registry().champion = None
    get_registry().warm = False
    r = client.get("/readyz")
    assert r.status_code == 503


# --- feedback ---------------------------------------------------------------
def test_feedback_roundtrip(client):
    body = client.post("/v1/predict", json={"data": [VALID]}).json()
    rid = body["predictions"][0]["request_id"]

    r = client.post("/v1/feedback", json={"request_id": rid, "actual": 1})
    assert r.status_code == 200
    assert r.json()["stored"] is True

    # Upsert: sending it twice is safe.
    r2 = client.post("/v1/feedback", json={"request_id": rid, "actual": 0})
    assert r2.json()["stored"] is True


def test_feedback_unknown_id_is_not_an_error(client):
    r = client.post("/v1/feedback", json={"request_id": "does-not-exist", "actual": 1})
    assert r.status_code == 200
    assert r.json()["stored"] is False


def test_feedback_rejects_bad_label(client):
    r = client.post("/v1/feedback", json={"request_id": "abcdefgh", "actual": 5})
    assert r.status_code == 422


# --- admin ------------------------------------------------------------------
def test_admin_disabled_without_token(client):
    r = client.get("/v1/admin/rollout")
    assert r.status_code == 503


def test_admin_requires_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    assert client.get("/v1/admin/rollout").status_code == 403
    ok = client.get("/v1/admin/rollout", headers={"X-Admin-Token": "s3cret"})
    assert ok.status_code == 200


def test_admin_can_set_rollout(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    r = client.post(
        "/v1/admin/rollout",
        json={"mode": "canary", "canary_percent": 25},
        headers={"X-Admin-Token": "s3cret"},
    )
    assert r.status_code == 200
    assert r.json()["canary_percent"] == 25
    got = client.get("/v1/admin/rollout", headers={"X-Admin-Token": "s3cret"}).json()
    assert got["mode"] == "canary"


def test_admin_rejects_invalid_percentage(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    r = client.post(
        "/v1/admin/rollout",
        json={"mode": "canary", "canary_percent": 250},
        headers={"X-Admin-Token": "s3cret"},
    )
    assert r.status_code == 422


# --- system -----------------------------------------------------------------
def test_version_endpoint(client):
    body = client.get("/version").json()
    assert body["model_name"]
    assert "git_sha" in body


def test_metrics_is_prometheus_text(client):
    client.post("/v1/predict", json={"data": [VALID]})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "churn_" in r.text or "python_info" in r.text


def test_openapi_lists_v1_and_legacy(client):
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    assert "/v1/predict" in paths
    assert "/predict" in paths
    assert "/healthz" in paths
    assert "/readyz" in paths

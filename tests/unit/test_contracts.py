"""Contract details a client actually depends on.

These are the things that break an integration without breaking a test suite:
an off-by-one index, an auth header nobody documented, a deprecated endpoint
that silently changes shape.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.schema import FEATURES, VALID_CATEGORIES

ROW = {
    "CreditScore": 619,
    "Geography": "Germany",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 120000.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88,
    "Satisfaction Score": 3,
    "Card_Type": "DIAMOND",
    "Point_Earned": 464,
}


@pytest.fixture
def client(monkeypatch):
    """A client whose registry is stubbed, so no MLflow server is needed."""
    # The lifespan must not try to reach a registry: we inject the model below.
    monkeypatch.setenv("SKIP_MODEL_LOAD", "1")

    from api import deps

    class StubModel:
        def predict_proba(self, frame):
            n = len(frame)
            return [[0.8, 0.2] for _ in range(n)]

        def predict(self, frame):
            return [0] * len(frame)

    registry = deps.ModelRegistry()
    registry.champion = StubModel()
    registry.champion_version = "1"
    registry.warm = True
    monkeypatch.setattr(deps, "_REGISTRY", registry)
    monkeypatch.setattr(deps, "_ROLLOUT_CACHE", None)

    from api.app import app

    with TestClient(app) as c:
        yield c


def test_customer_index_is_one_based(client):
    """**1-based, and that is the original contract.**

    The pre-v1 API returned ``customer_index`` starting at 1 and
    ``tests/test_api.py`` asserts it. Changing it to 0-based would silently
    renumber every customer in any client that stores this field as a row key,
    so it stays 1-based and the legacy aliases keep working unchanged. Documented
    in docs/API_DESIGN.md so nobody "fixes" it later.
    """
    rows = [ROW, {**ROW, "Age": 30}, {**ROW, "Age": 55}]
    response = client.post("/v1/predict", json={"data": rows})
    assert response.status_code == 200

    indexes = [p["customer_index"] for p in response.json()["predictions"]]
    assert indexes == [1, 2, 3]


def test_v1_and_legacy_numbering_agree(client):
    """A client mixing /predict and /v1/predict must not see two conventions."""
    v1 = client.post("/v1/predict", json={"data": [ROW, ROW]}).json()
    legacy = client.post("/predict", json={"data": [ROW, ROW]}).json()

    assert [p["customer_index"] for p in v1["predictions"]] == [
        p["customer_index"] for p in legacy["predictions"]
    ]


def test_legacy_predict_still_accepts_the_original_payload(client):
    """`{"data": [...]}` was the pre-v1 contract; it must keep working."""
    response = client.post("/predict", json={"data": [ROW]})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert len(body["predictions"]) == 1
    assert "result" in body["predictions"][0]  # the old field, preserved


def test_admin_uses_the_documented_header(client, monkeypatch):
    """`X-Admin-Token` — a bearer header is a different scheme and must fail."""
    monkeypatch.setenv("ADMIN_TOKEN", "secret-token")

    assert client.get("/v1/admin/rollout").status_code == 403
    assert (
        client.get(
            "/v1/admin/rollout", headers={"authorization": "Bearer secret-token"}
        ).status_code
        == 403
    )
    ok = client.get("/v1/admin/rollout", headers={"X-Admin-Token": "secret-token"})
    assert ok.status_code == 200


def test_admin_fails_closed_when_no_token_is_configured(client, monkeypatch):
    """An unset token must disable the API, not open it."""
    monkeypatch.setenv("ADMIN_TOKEN", "")
    monkeypatch.setattr("src.config.ADMIN_TOKEN", "")

    response = client.get("/v1/admin/rollout", headers={"X-Admin-Token": ""})
    assert response.status_code == 503


def test_validation_rejects_unknown_fields(client):
    """A typo must not be silently ignored — that produces a confident wrong answer."""
    response = client.post("/v1/predict", json={"data": [{**ROW, "Agee": 42}]})
    assert response.status_code == 422
    assert response.json()["type"].endswith("/validation")


def test_validation_rejects_unknown_category(client):
    response = client.post("/v1/predict", json={"data": [{**ROW, "Geography": "Atlantis"}]})
    assert response.status_code == 422


def test_every_required_feature_is_actually_required(client):
    """If a feature could be omitted, the model would score a default value.

    ``CustomerFeatures`` accepts both the CSV spelling ("Point Earned") and the
    Python field name (``Point_Earned``) — ``populate_by_name=True`` — so the
    payload is built once in CSV names and each column is removed in turn.
    """
    from src.schema import API_TO_CSV

    csv_row = {API_TO_CSV.get(k, k): v for k, v in ROW.items()}

    for feature in FEATURES:
        payload = {k: v for k, v in csv_row.items() if k != feature}
        response = client.post("/v1/predict", json={"data": [payload]})
        assert response.status_code == 422, f"{feature} was accepted when missing"


def test_error_responses_are_rfc7807(client):
    response = client.post("/v1/predict", json={"data": []})
    assert response.status_code == 422
    body = response.json()
    for key in ("type", "title", "status", "detail"):
        assert key in body, f"missing {key}"


def test_valid_categories_match_the_schema():
    """The API's enum and the domain's list must not drift apart."""
    from api.schemas import CustomerFeatures

    schema = CustomerFeatures.model_json_schema()
    assert set(schema["properties"]["Geography"]["enum"]) == set(VALID_CATEGORIES["Geography"])

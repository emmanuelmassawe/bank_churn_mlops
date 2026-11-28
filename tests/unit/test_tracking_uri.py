"""The DagsHub tracking URI must end in `.mlflow`.

DagsHub's own UI copies `https://dagshub.com/<user>/<repo>`. MLflow needs
`https://dagshub.com/<user>/<repo>.mlflow`. Without the suffix every registry call
lands on DagsHub's web app, which answers 401 with a body about browser tokens —
so a wrong URL looks exactly like wrong credentials, and the Render deploy spent
two rounds chasing credentials.
"""

from __future__ import annotations

import pytest

from src.tracking_uri import normalise_tracking_uri

DAGSHUB = "https://dagshub.com/emmanuelmassawe200/bank_churn_mlops"


@pytest.mark.parametrize(
    "given,expected",
    [
        (DAGSHUB, DAGSHUB + ".mlflow"),
        (DAGSHUB + "/", DAGSHUB + ".mlflow"),
        (DAGSHUB + ".mlflow", DAGSHUB + ".mlflow"),
        (DAGSHUB + ".mlflow/", DAGSHUB + ".mlflow"),
        ("https://www.dagshub.com/u/r", "https://www.dagshub.com/u/r.mlflow"),
    ],
)
def test_dagshub_gets_the_mlflow_suffix(given: str, expected: str):
    assert normalise_tracking_uri(given) == expected


@pytest.mark.parametrize(
    "untouched",
    [
        "sqlite:////data/mlflow.db",
        "sqlite:///mlflow.db",
        "file:///tmp/mlruns",
        "https://mlflow.example.com",
        "https://mlflow.example.com/v1",
        "",
    ],
)
def test_other_uris_are_left_alone(untouched: str):
    """Guessing another server's path convention would break it."""
    assert normalise_tracking_uri(untouched) == untouched


def test_setup_mlflow_applies_the_normalisation(monkeypatch):
    """The rule is only useful if the client actually receives it."""
    import mlflow

    from src import train_flow

    seen = {}
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: seen.setdefault("uri", uri))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", DAGSHUB)

    train_flow.setup_mlflow()

    assert seen["uri"] == DAGSHUB + ".mlflow", (
        "setup_mlflow must normalise before calling mlflow.set_tracking_uri"
    )

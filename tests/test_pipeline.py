"""Tests for the training pipeline (no MLflow server required)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from pipeline import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_pipeline,
)


@pytest.fixture(scope="module")
def dataset():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "CreditScore": rng.integers(350, 850, n).astype(float),
            "Geography": rng.choice(["France", "Germany", "Spain"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 80, n).astype(float),
            "Tenure": rng.integers(0, 11, n).astype(float),
            "Balance": rng.uniform(0, 200000, n),
            "NumOfProducts": rng.integers(1, 5, n).astype(float),
            "HasCrCard": rng.integers(0, 2, n).astype(float),
            "IsActiveMember": rng.integers(0, 2, n).astype(float),
            "EstimatedSalary": rng.uniform(0, 200000, n),
            "Satisfaction Score": rng.integers(1, 6, n).astype(float),
            "Card Type": rng.choice(["SILVER", "GOLD", "PLATINUM", "DIAMOND"], n),
            "Point Earned": rng.integers(100, 1000, n).astype(float),
            "Exited": rng.integers(0, 2, n),
        }
    )
    return df


def test_pipeline_builds():
    pipe = build_pipeline()
    assert pipe is not None
    assert "classifier" in dict(pipe.steps)


def test_pipeline_fit_predict(dataset):
    X = dataset.drop(columns=["Exited"])
    y = dataset["Exited"]
    pipe = build_pipeline()
    pipe.fit(X, y)
    preds = pipe.predict(X.head(5))
    assert len(preds) == 5
    assert set(np.unique(preds)).issubset({0, 1})


def test_feature_lists_match_dataset(dataset):
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        assert col in dataset.columns


def test_pipeline_handles_missing_values(dataset):
    X = dataset.drop(columns=["Exited"]).copy()
    X.loc[X.index[:5], "Balance"] = np.nan
    X.loc[X.index[5:10], "Card Type"] = None
    pipe = build_pipeline()
    pipe.fit(X, dataset["Exited"])
    assert len(pipe.predict(X.head(10))) == 10

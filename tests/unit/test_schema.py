"""Schema invariants and the leakage guardrail."""

from __future__ import annotations

import pandas as pd

from src.schema import (
    API_TO_CSV,
    CATEGORICAL_FEATURES,
    COLUMNS_TO_DROP,
    FEATURES,
    NUMERIC_FEATURES,
    PII_COLUMNS,
    RAW_COLUMNS,
    TARGET,
    VALID_CATEGORIES,
)


def test_features_are_numeric_plus_categorical():
    assert FEATURES == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert len(FEATURES) == 13


def test_complain_is_dropped_because_it_leaks():
    """Complain is almost co-linear with Exited; it must never be a feature."""
    assert "Complain" in COLUMNS_TO_DROP
    assert "Complain" not in FEATURES


def test_pii_is_dropped():
    for col in ("CustomerId", "Surname"):
        assert col in COLUMNS_TO_DROP
        assert col in PII_COLUMNS
        assert col not in FEATURES


def test_target_not_a_feature():
    assert TARGET == "Exited"
    assert TARGET not in FEATURES


def test_every_feature_exists_in_raw_schema():
    for col in [*FEATURES, TARGET, *COLUMNS_TO_DROP]:
        assert col in RAW_COLUMNS, col


def test_api_mapping_is_symmetric():
    for api_name, csv_name in API_TO_CSV.items():
        assert csv_name in RAW_COLUMNS
        assert api_name not in (NUMERIC_FEATURES + CATEGORICAL_FEATURES)


def test_categories_match_schema():
    assert set(VALID_CATEGORIES) == set(CATEGORICAL_FEATURES)
    assert "DIAMOND" in VALID_CATEGORIES["Card Type"]


def test_generated_dataset_matches_schema(tmp_path):
    from scripts.download_data import generate_synthetic

    df = generate_synthetic(n_rows=300, seed=7)
    assert list(df.columns) == RAW_COLUMNS
    assert len(df) == 300
    assert set(df[TARGET].unique()) <= {0, 1}
    # The hidden driver must be visible, else drift demos are meaningless.
    assert (
        df.loc[df["IsActiveMember"] == 0, TARGET].mean()
        > df.loc[df["IsActiveMember"] == 1, TARGET].mean()
    )


def test_complain_indeed_leaks_on_synthetic_data():
    from scripts.download_data import generate_synthetic

    df = generate_synthetic(n_rows=2000, seed=11)
    churn_when_complain = pd.Series(df.loc[df["Complain"] == 1, TARGET]).mean()
    assert churn_when_complain > 0.5, "fixture should reproduce the real leak"

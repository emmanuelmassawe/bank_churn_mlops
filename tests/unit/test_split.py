"""Split invariants: stratified, disjoint, reproducible."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.schema import FEATURES, TARGET
from src.train_flow import split_data


@pytest.fixture
def df():
    from scripts.download_data import generate_synthetic

    return generate_synthetic(n_rows=2000, seed=3)[[*FEATURES, TARGET]]


def test_split_sizes_sum_to_total(df):
    x_train, x_val, y_train, y_val, holdout = split_data(df)
    assert len(x_train) + len(x_val) + len(holdout) == len(df)
    assert len(y_train) == len(x_train)
    assert len(y_val) == len(x_val)


def test_split_is_stratified(df):
    """Churn rate must be preserved in every split."""
    base = df[TARGET].mean()
    _x_train, _, y_train, y_val, holdout = split_data(df)
    assert abs(y_train.mean() - base) < 0.03
    assert abs(y_val.mean() - base) < 0.03
    assert abs(holdout[TARGET].mean() - base) < 0.03


def test_split_is_deterministic(df):
    a = split_data(df)
    b = split_data(df)
    assert a[0].equals(b[0])
    assert a[4].equals(b[4])


def test_holdout_carries_features_and_target(df):
    _, _, _, _, holdout = split_data(df)
    assert {*FEATURES, TARGET}.issubset(holdout.columns)


def test_features_exclude_pii(df):
    x_train, *_ = split_data(df)
    assert "CustomerId" not in x_train.columns
    assert "Surname" not in x_train.columns


def test_no_row_leaks_between_splits(df):
    x_train, x_val, *_, holdout = split_data(df)
    train_idx = set(x_train.index)
    val_idx = set(x_val.index)
    hold_idx = set(holdout.index)
    assert not (train_idx & val_idx)
    assert not (train_idx & hold_idx)
    assert not (val_idx & hold_idx)

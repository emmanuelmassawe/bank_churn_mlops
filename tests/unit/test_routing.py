"""Rollout router: stickiness, percentages, TTL cache, shadow isolation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from api.routing import RolloutState, RolloutStateCache, bucket, route


def _state(mode="off", pct=0.0, challenger="2"):
    return RolloutState(mode=mode, canary_percent=pct, challenger_version=challenger)


def test_off_always_champion():
    for i in range(200):
        assert route(f"req-{i}", _state("off", 100)) == "champion"


def test_off_without_challenger_version_is_champion():
    st = RolloutState(mode="canary", canary_percent=100, challenger_version=None)
    assert route("x", st) == "champion"


def test_shadow_always_routes_to_shadow():
    for i in range(50):
        assert route(f"r{i}", _state("shadow")) == "shadow"


def test_canary_100_routes_everyone_to_challenger():
    for i in range(200):
        assert route(f"r{i}", _state("canary", 100)) == "challenger"


def test_canary_0_routes_nobody():
    for i in range(200):
        assert route(f"r{i}", _state("canary", 0)) == "champion"


def test_canary_percentage_is_statistically_close():
    """Hash bucketing must land near the configured percentage."""
    n = 20_000
    for pct in (5, 25, 50):
        hits = sum(route(f"id-{i}", _state("canary", pct)) == "challenger" for i in range(n))
        assert abs(hits / n * 100 - pct) < 1.0, f"{pct}% -> {hits / n * 100:.2f}%"


def test_assignment_is_sticky():
    st = _state("canary", 50)
    for i in range(100):
        first = route(f"sticky-{i}", st)
        for _ in range(5):
            assert route(f"sticky-{i}", st) == first


def test_bucket_is_deterministic_and_bounded():
    for i in range(1000):
        b = bucket(f"b{i}")
        assert 0 <= b < 100
        assert bucket(f"b{i}") == b


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        RolloutState(mode="weird").validate()


def test_invalid_percentage_rejected():
    with pytest.raises(ValueError):
        RolloutState(mode="canary", canary_percent=150).validate()


class FakeStore:
    def __init__(self):
        self.value = None
        self.saves = 0

    def load_rollout_state(self):
        return self.value

    def save_rollout_state(self, state):
        self.value = state
        self.saves += 1


def test_cache_avoids_repeated_db_reads():
    store = FakeStore()
    cache = RolloutStateCache(store, ttl=60)
    for _ in range(100):
        cache.get()
    assert cache.db_reads == 1


def test_cache_expires_after_ttl():
    store = FakeStore()
    cache = RolloutStateCache(store, ttl=0)
    cache.get()
    cache.get()
    assert cache.db_reads == 2


def test_set_persists_and_updates_cache():
    store = FakeStore()
    cache = RolloutStateCache(store, ttl=60)
    cache.set(_state("canary", 25))
    assert cache.get().canary_percent == 25
    assert store.saves == 1


def test_empty_store_defaults_to_off():
    cache = RolloutStateCache(FakeStore(), ttl=60)
    assert cache.get().mode == "off"


# --------------------------------------------------------------------------
# Regression guard for ADR-001
# --------------------------------------------------------------------------


class _PyFuncStub:
    """Mimics mlflow.pyfunc.PyFuncModel: has predict() but no predict_proba."""

    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = probabilities
        self.raw_calls = 0

    def get_raw_model(self):
        self.raw_calls += 1
        return _RawStub(self._probabilities)

    def predict(self, frame):
        return [int(p >= 0.5) for p in self._probabilities]


class _RawStub:
    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = probabilities

    def predict_proba(self, frame):
        return [[1 - p, p] for p in self._probabilities]


def test_positive_probability_unwraps_pyfunc_model():
    """PyFuncModel exposes no predict_proba; without the unwrap every
    probability silently collapsed to 0.0/1.0 and the canary comparison,
    prediction drift and shadow agreement were all meaningless (ADR-001)."""
    import pandas as pd

    from api.inference import positive_probability

    model = _PyFuncStub([0.13, 0.87])
    probs = positive_probability(model, pd.DataFrame({"Age": [30, 40]}))

    assert probs == [0.13, 0.87]
    assert model.raw_calls == 1
    assert all(0.0 < p < 1.0 for p in probs)


def test_positive_probability_falls_back_to_predict_for_a_bare_estimator():
    import pandas as pd

    from api.inference import positive_probability

    class Bare:
        def predict(self, frame):
            return [1, 0]

    assert positive_probability(Bare(), pd.DataFrame({"Age": [1, 2]})) == [1.0, 0.0]


def test_raw_estimator_is_the_single_implementation():
    """The three call sites must delegate, not reimplement (they drifted once)."""
    from api.inference import raw_estimator
    from scripts.simulate_drift import _raw as sim_raw
    from src.monitoring.decision import _raw as decision_raw

    stub = _PyFuncStub([0.5])
    assert type(raw_estimator(stub)) is _RawStub
    assert type(decision_raw(stub)) is _RawStub
    assert type(sim_raw(stub)) is _RawStub

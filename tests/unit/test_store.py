"""Prediction store: correctness, PII guarantee, non-blocking overflow."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.monitoring.store import (
    AsyncPredictionLogger,
    PredictionRecord,
    SQLiteStore,
)

FEATURES = {
    "CreditScore": 650.0,
    "Geography": "France",
    "Gender": "Male",
    "Age": 35.0,
    "Tenure": 5.0,
    "Balance": 100000.0,
    "NumOfProducts": 2.0,
    "HasCrCard": 1.0,
    "IsActiveMember": 1.0,
    "EstimatedSalary": 100000.0,
    "Satisfaction Score": 3.0,
    "Card Type": "GOLD",
    "Point Earned": 500.0,
}


def record(rid: str = "r1", **kw) -> PredictionRecord:
    base = {
        "request_id": rid,
        "ts": time.time(),
        "served_by": "champion",
        "features": dict(FEATURES),
        "model_version": "1",
        "churn_probability": 0.4,
        "prediction": 0,
        "latency_ms": 3.2,
    }
    base.update(kw)
    return PredictionRecord(**base)


@pytest.fixture
def store(tmp_path):
    return SQLiteStore(tmp_path / "p.db")


def test_insert_and_read_back(store):
    assert store.insert_many([record("a"), record("b")]) == 2
    rows = store.recent()
    assert {r.request_id for r in rows} == {"a", "b"}
    assert rows[0].features["Card Type"] == "GOLD"


def test_insert_is_idempotent_by_request_id(store):
    store.insert_many([record("dup")])
    store.insert_many([record("dup", churn_probability=0.9)])
    assert len(store.recent()) == 1
    assert store.recent()[0].churn_probability == 0.9


def test_feedback_upsert(store):
    store.insert_many([record("f1")])
    assert store.set_feedback("f1", 1) is True
    assert store.set_feedback("f1", 0) is True  # upsert, not an error
    assert store.labelled()[0].actual == 0


def test_feedback_unknown_request_returns_false(store):
    assert store.set_feedback("nope", 1) is False


def test_stats_counts(store):
    store.insert_many([record("s1"), record("s2")])
    store.set_feedback("s1", 1)
    stats = store.stats()
    assert stats["total_predictions"] == 2
    assert stats["labelled"] == 1


def test_no_pii_is_persisted(store):
    """CustomerId / Surname must never reach the database."""
    store.insert_many([record("pii")])
    import sqlite3

    conn = sqlite3.connect(store.path if store.path != ":memory:" else ":memory:")
    raw = conn.execute("SELECT features FROM predictions").fetchone()[0]
    conn.close()
    assert "CustomerId" not in raw
    assert "Surname" not in raw


def test_rollout_state_roundtrip(store):
    assert store.load_rollout_state() is None
    store.save_rollout_state(
        {
            "mode": "canary",
            "canary_percent": 25.0,
            "challenger_version": "3",
            "champion_version": "2",
        }
    )
    state = store.load_rollout_state()
    assert state["mode"] == "canary"
    assert state["canary_percent"] == 25.0
    assert state["challenger_version"] == "3"


def test_retrain_events_and_cooldown_queries(store):
    assert store.last_retrain_ts() is None
    assert store.retrains_today() == 0
    store.record_retrain_event("drift", True, "ok")
    assert store.last_retrain_ts() is not None
    assert store.retrains_today() == 1


# --- async logger -----------------------------------------------------------


def test_logger_flushes_in_background(store):
    writer = AsyncPredictionLogger(store, flush_interval=0.05, batch_size=10)
    writer.start()
    for i in range(5):
        writer.log(record(f"bg{i}"))
    deadline = time.time() + 3
    while time.time() < deadline and len(store.recent()) < 5:
        time.sleep(0.02)
    writer.stop()
    assert len(store.recent()) == 5


def test_logger_drops_instead_of_blocking_when_full(store):
    """A saturated queue must count drops, never block or raise."""
    writer = AsyncPredictionLogger(store, max_queue=2, flush_interval=60)
    # Do NOT start the thread: the queue cannot drain.
    assert writer.log(record("q1")) is True
    assert writer.log(record("q2")) is True
    started = time.perf_counter()
    assert writer.log(record("q3")) is False
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert elapsed_ms < 50, "log() must not block"
    assert writer.stats()["dropped_logs_total"] == 1


def test_logger_stop_flushes_remaining(store):
    writer = AsyncPredictionLogger(store, flush_interval=60, batch_size=5)
    for i in range(3):
        writer.log(record(f"stop{i}"))
    writer.stop()  # must flush without the thread having run
    assert len(store.recent()) == 3


def test_logger_survives_store_failure():
    class BrokenStore:
        def insert_many(self, records):
            raise RuntimeError("db down")

    writer = AsyncPredictionLogger(BrokenStore(), flush_interval=60)
    writer.log(record("x"))
    writer.stop()  # must not raise
    assert writer.stats()["dropped_logs_total"] == 0

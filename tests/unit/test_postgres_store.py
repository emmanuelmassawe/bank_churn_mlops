"""Postgres adapter, exercised against a fake psycopg.

There is no Postgres server in this environment, so the adapter is driven
through a stub that records the SQL it receives. That does not prove the SQL is
valid — it proves the adapter translates the Protocol correctly, which is the
part that rots when the SQLite store gains a method.

A real Postgres run is `NOT RUN HERE`; see docs/VERIFICATION.md.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.monitoring.store import PredictionRecord


class FakeCursor:
    def __init__(self, sink: list[tuple[str, Any]]) -> None:
        self._sink = sink
        self._rows: list[Any] = []
        self.rowcount = 0

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self._sink.append((" ".join(sql.split()), params))
        self.rowcount = 1
        if sql.strip().upper().startswith("SELECT"):
            self._rows = list(_RESULTS.get(self._sink[-1][0][:40], []))

    def executemany(self, sql: str, seq: Any) -> None:
        rows = list(seq)
        self._sink.append((" ".join(sql.split()), rows))
        self.rowcount = len(rows)

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[Any]:
        return self._rows


_RESULTS: dict[str, list[Any]] = {}


class FakeConnection:
    def __init__(self, sink: list[tuple[str, Any]]) -> None:
        self._sink = sink
        self.closed = False
        self.commits = 0

    def cursor(self) -> FakeCursor:
        return FakeCursor(self._sink)

    def commit(self) -> None:
        self.commits += 1

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def fake_psycopg(monkeypatch):
    """Install a fake psycopg module and return the SQL sink."""
    import sys
    import types

    sink: list[tuple[str, Any]] = []

    module = types.ModuleType("psycopg")
    module.connect = lambda *a, **k: FakeConnection(sink)
    monkeypatch.setitem(sys.modules, "psycopg", module)

    from src.monitoring import postgres

    # Inject the fake import result directly: this is the dependency the adapter
    # resolves in __init__, and patching it keeps the happy path independent of
    # what is (not) installed on this machine.
    monkeypatch.setattr(postgres, "_import_psycopg", lambda: module, raising=False)
    return sink


def _store(sink):
    from src.monitoring.postgres import PostgresStore

    return PostgresStore("postgresql://user@localhost/test")


def test_constructor_creates_the_schema(fake_psycopg):
    _store(fake_psycopg)
    statements = " ".join(sql for sql, _ in fake_psycopg)
    for table in ("predictions", "rollout_state", "kv", "retrain_events"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in statements


def test_insert_many_is_idempotent_on_request_id(fake_psycopg):
    store = _store(fake_psycopg)
    records = [
        PredictionRecord(
            request_id="r1",
            ts=1.0,
            served_by="champion",
            features={"Age": 40},
            prediction=0,
            churn_probability=0.2,
        )
    ]
    assert store.insert_many(records) == 1

    sql = next(s for s, _ in fake_psycopg if "INSERT INTO predictions" in s)
    # A replayed request must not duplicate the row.
    assert "ON CONFLICT (request_id) DO UPDATE" in sql


def test_insert_many_short_circuits_on_empty_input(fake_psycopg):
    store = _store(fake_psycopg)
    before = len(fake_psycopg)
    assert store.insert_many([]) == 0
    assert len(fake_psycopg) == before


def test_rollout_state_is_a_single_upserted_row(fake_psycopg):
    store = _store(fake_psycopg)
    store.save_rollout_state(
        {
            "mode": "canary",
            "canary_percent": 25.0,
            "challenger_version": "6",
            "champion_version": "1",
        }
    )
    sql, params = next((s, p) for s, p in fake_psycopg if "INSERT INTO rollout_state" in s)
    assert "ON CONFLICT (id) DO UPDATE" in sql
    assert params[:2] == ("canary", 25.0)


def test_ladder_and_retrain_events_round_trip(fake_psycopg):
    store = _store(fake_psycopg)
    store.save_rollout_ladder({"status": "canary", "step_index": 2})
    sql, params = next((s, p) for s, p in fake_psycopg if "INSERT INTO kv" in s)
    # The key is a SQL literal, not a bind parameter, so it is in the statement.
    assert "'rollout_ladder'" in sql
    assert '"step_index": 2' in params[0]

    store.record_retrain_event(trigger="data drift", passed=True, reason="ok")
    _sql, params = next((s, p) for s, p in fake_psycopg if "INSERT INTO retrain_events" in s)
    assert params[1] == "data drift"
    assert params[2] == 1


def test_labelled_query_filters_on_feedback(fake_psycopg):
    store = _store(fake_psycopg)
    store.labelled(10)
    sql = next(s for s, _ in fake_psycopg if s.startswith("SELECT"))
    assert "WHERE actual IS NOT NULL" in sql


def test_recent_query_is_ordered_and_limited(fake_psycopg):
    store = _store(fake_psycopg)
    store.recent(25)
    sql, params = next((s, p) for s, p in fake_psycopg if s.startswith("SELECT"))
    assert "ORDER BY ts DESC" in sql
    assert params == (25,)


def test_missing_psycopg_raises_a_message_that_names_the_fix(monkeypatch):
    """Silently serving from SQLite while the operator believes Postgres is in
    use is the worst possible failure here, so make_store() must refuse.

    The adapter is made to behave as if the driver were absent, then make_store()
    must translate that into a RuntimeError naming the fix.
    """
    from src.monitoring import postgres
    from src.monitoring import store as store_module

    def _no_driver():
        raise ImportError("psycopg[binary] is required for the Postgres store")

    monkeypatch.setattr(postgres, "_import_psycopg", _no_driver)

    with pytest.raises(RuntimeError, match="psycopg"):
        store_module.make_store(database_url="postgresql://host/db")


def test_make_store_picks_the_adapter_by_url(fake_psycopg, monkeypatch, tmp_path):
    from src.monitoring import store as store_module
    from src.monitoring.postgres import PostgresStore

    monkeypatch.setattr(store_module, "SQLiteStore", lambda path: ("sqlite", path))

    pg = store_module.make_store(database_url="postgresql://host/db")
    assert isinstance(pg, PostgresStore)

    sqlite = store_module.make_store(database_url="", sqlite_path=str(tmp_path / "x.db"))
    assert sqlite[0] == "sqlite"

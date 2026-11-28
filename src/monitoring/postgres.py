"""Postgres adapter for the prediction store.

Same behaviour as the SQLite adapter, only the SQL dialect differs. Used when
``DATABASE_URL`` is set, i.e. on Kubernetes; the demo runs on SQLite.

The adapter is intentionally thin — no ORM. The store is written to by a single
batched writer per process and read by the API and by monitoring, so the SQL
stays readable and indexable.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from src.monitoring.store import PredictionRecord

logger = logging.getLogger(__name__)


def _import_psycopg():
    """Import psycopg, or explain exactly how to install it.

    A seam (rather than a bare ``import``) so the adapter can be tested without a
    driver installed — the SQL translation is what rots, not the import.
    """
    try:
        import psycopg
    except ImportError as exc:
        raise ImportError(
            "psycopg[binary] is required for the Postgres store: pip install 'psycopg[binary]'"
        ) from exc
    return psycopg


SCHEMA_POSTGRES = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id        TEXT PRIMARY KEY,
    ts                DOUBLE PRECISION NOT NULL,
    model_version     TEXT,
    served_by         TEXT NOT NULL,
    churn_probability DOUBLE PRECISION,
    prediction        INTEGER,
    latency_ms        DOUBLE PRECISION,
    features          TEXT NOT NULL,
    actual            INTEGER,
    feedback_ts       DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions(ts);
CREATE INDEX IF NOT EXISTS idx_predictions_actual ON predictions(actual);
CREATE TABLE IF NOT EXISTS rollout_state (
    id               INTEGER PRIMARY KEY,
    mode             TEXT NOT NULL,
    canary_percent   DOUBLE PRECISION NOT NULL,
    challenger_version TEXT,
    champion_version TEXT,
    updated_ts       DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS retrain_events (
    id      SERIAL PRIMARY KEY,
    ts      DOUBLE PRECISION NOT NULL,
    trigger TEXT,
    passed  INTEGER,
    reason  TEXT
);
"""

_COLUMNS = (
    "request_id,ts,model_version,served_by,churn_probability,"
    "prediction,latency_ms,features,actual,feedback_ts"
)


class PostgresStore:
    """``PredictionStore`` backed by Postgres through psycopg 3."""

    def __init__(self, url: str) -> None:
        self._psycopg = _import_psycopg()
        self._url = url
        self._local = threading.local()
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(SCHEMA_POSTGRES)
            conn.commit()
        logger.info("connected to Postgres store")

    def _conn(self):
        conn = getattr(self._local, "conn", None)
        if conn is None or conn.closed:
            conn = self._psycopg.connect(self._url, autocommit=False)
            self._local.conn = conn
        return conn

    # -- writes -------------------------------------------------------------

    def insert_many(self, records: list[PredictionRecord]) -> int:
        if not records:
            return 0
        placeholders = ",".join(["%s"] * 10)
        sql = (
            f"INSERT INTO predictions ({_COLUMNS}) VALUES ({placeholders}) "
            "ON CONFLICT (request_id) DO UPDATE SET "
            "actual = EXCLUDED.actual, feedback_ts = EXCLUDED.feedback_ts"
        )
        conn = self._conn()
        with conn.cursor() as cur:
            cur.executemany(sql, [r.to_row() for r in records])
        conn.commit()
        return len(records)

    def set_feedback(self, request_id: str, actual: int) -> bool:
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE predictions SET actual=%s, feedback_ts=%s WHERE request_id=%s",
                (int(actual), time.time(), request_id),
            )
            updated = cur.rowcount
        conn.commit()
        return updated > 0

    def save_rollout_state(self, state: dict[str, Any]) -> None:
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO rollout_state "
                "(id, mode, canary_percent, challenger_version, champion_version, updated_ts) "
                "VALUES (1,%s,%s,%s,%s,%s) "
                "ON CONFLICT (id) DO UPDATE SET mode=EXCLUDED.mode, "
                "canary_percent=EXCLUDED.canary_percent, "
                "challenger_version=EXCLUDED.challenger_version, "
                "champion_version=EXCLUDED.champion_version, "
                "updated_ts=EXCLUDED.updated_ts",
                (
                    state.get("mode", "off"),
                    float(state.get("canary_percent", 0)),
                    state.get("challenger_version"),
                    state.get("champion_version"),
                    time.time(),
                ),
            )
        conn.commit()

    def save_rollout_ladder(self, ladder: dict[str, Any]) -> None:
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO kv (key, value) VALUES ('rollout_ladder', %s) "
                "ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value",
                (json.dumps(ladder),),
            )
        conn.commit()

    def record_retrain_event(self, trigger: str, passed: bool, reason: str) -> None:
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO retrain_events (ts, trigger, passed, reason) VALUES (%s,%s,%s,%s)",
                (time.time(), trigger, int(passed), reason),
            )
        conn.commit()

    # -- reads --------------------------------------------------------------

    def _rows_to_records(self, rows: list[tuple]) -> list[PredictionRecord]:
        return [
            PredictionRecord(
                request_id=row[0],
                ts=row[1],
                model_version=row[2],
                served_by=row[3],
                churn_probability=row[4],
                prediction=row[5],
                latency_ms=row[6],
                features=json.loads(row[7]),
                actual=row[8],
                feedback_ts=row[9],
            )
            for row in rows
        ]

    def _fetch(self, where: str, limit: int) -> list[PredictionRecord]:
        conn = self._conn()
        sql = f"SELECT {_COLUMNS} FROM predictions {where} ORDER BY ts DESC LIMIT %s"
        with conn.cursor() as cur:
            cur.execute(sql, (limit,))
            rows = cur.fetchall()
        return self._rows_to_records(rows)

    def recent(self, limit: int = 5000) -> list[PredictionRecord]:
        return self._fetch("", limit)

    def labelled(self, limit: int = 5000) -> list[PredictionRecord]:
        return self._fetch("WHERE actual IS NOT NULL", limit)

    def stats(self) -> dict[str, Any]:
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM predictions")
            total = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM predictions WHERE actual IS NOT NULL")
            labelled = cur.fetchone()[0]
        return {"total_predictions": total, "labelled": labelled}

    def load_rollout_state(self) -> dict[str, Any] | None:
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT mode, canary_percent, challenger_version, champion_version, updated_ts "
                "FROM rollout_state WHERE id=1"
            )
            row = cur.fetchone()
        if not row:
            return None
        return {
            "mode": row[0],
            "canary_percent": row[1],
            "challenger_version": row[2],
            "champion_version": row[3],
            "updated_ts": row[4],
        }

    def load_rollout_ladder(self) -> dict[str, Any] | None:
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("SELECT value FROM kv WHERE key='rollout_ladder'")
            row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def last_retrain_ts(self) -> float | None:
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute("SELECT MAX(ts) FROM retrain_events")
            row = cur.fetchone()
        return float(row[0]) if row and row[0] is not None else None

    def retrains_today(self) -> int:
        conn = self._conn()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM retrain_events WHERE ts >= %s",
                (time.time() - 86400,),
            )
            return int(cur.fetchone()[0])

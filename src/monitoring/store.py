"""Prediction log + feedback store.

Ports & adapters: :class:`PredictionStore` is the port; SQLite and Postgres are
adapters. Domain code never imports a driver directly.

The write path is deliberately **off the hot path**: :class:`AsyncPredictionLogger`
buffers rows in memory and flushes them from a background thread. If the queue
fills up, rows are dropped and counted (`dropped_logs_total`) — a saturated log
must never slow down or fail a prediction.
"""

from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

SCHEMA_SQLITE = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id     TEXT PRIMARY KEY,
    ts             REAL NOT NULL,
    model_version  TEXT,
    served_by      TEXT NOT NULL,
    churn_probability REAL,
    prediction     INTEGER,
    latency_ms     REAL,
    features       TEXT NOT NULL,
    actual         INTEGER,
    feedback_ts    REAL
);
CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions(ts);
CREATE INDEX IF NOT EXISTS idx_predictions_actual ON predictions(actual);
CREATE TABLE IF NOT EXISTS rollout_state (
    id            INTEGER PRIMARY KEY CHECK (id = 1),
    mode          TEXT NOT NULL,
    canary_percent REAL NOT NULL,
    challenger_version TEXT,
    champion_version   TEXT,
    updated_ts    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS retrain_events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL NOT NULL,
    trigger   TEXT,
    passed    INTEGER,
    reason    TEXT
);
"""


@dataclass
class PredictionRecord:
    """One served prediction. Contains no PII by construction."""

    request_id: str
    ts: float
    served_by: str
    features: dict[str, Any]
    model_version: str | None = None
    churn_probability: float | None = None
    prediction: int | None = None
    latency_ms: float | None = None
    actual: int | None = None
    feedback_ts: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> tuple:
        return (
            self.request_id,
            self.ts,
            self.model_version,
            self.served_by,
            self.churn_probability,
            self.prediction,
            self.latency_ms,
            json.dumps(self.features),
            self.actual,
            self.feedback_ts,
        )


class PredictionStore(Protocol):
    """Port: persistence for predictions, feedback and rollout state."""

    def insert_many(self, records: list[PredictionRecord]) -> int: ...

    def set_feedback(self, request_id: str, actual: int) -> bool: ...

    def recent(self, limit: int = 5000) -> list[PredictionRecord]: ...

    def labelled(self, limit: int = 5000) -> list[PredictionRecord]: ...

    def stats(self) -> dict[str, Any]: ...

    def save_rollout_state(self, state: dict[str, Any]) -> None: ...

    def load_rollout_state(self) -> dict[str, Any] | None: ...

    def save_rollout_ladder(self, ladder: dict[str, Any]) -> None: ...

    def load_rollout_ladder(self) -> dict[str, Any] | None: ...

    def record_retrain_event(self, trigger: str, passed: bool, reason: str) -> None: ...

    def last_retrain_ts(self) -> float | None: ...

    def retrains_today(self) -> int: ...


class SQLiteStore:
    """Default adapter. WAL mode so readers never block the writer."""

    def __init__(self, path: str | Path | None = None) -> None:
        from src.config import SQLITE_PATH

        self.path = str(path or SQLITE_PATH)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._conn() as conn:
            conn.executescript(SCHEMA_SQLITE)

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    def insert_many(self, records: list[PredictionRecord]) -> int:
        if not records:
            return 0
        conn = self._conn()
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?)",
                [r.to_row() for r in records],
            )
        return len(records)

    def set_feedback(self, request_id: str, actual: int) -> bool:
        conn = self._conn()
        with conn:
            cur = conn.execute(
                "UPDATE predictions SET actual=?, feedback_ts=? WHERE request_id=?",
                (int(actual), time.time(), request_id),
            )
        return cur.rowcount > 0

    def _rows_to_records(self, rows: list[tuple]) -> list[PredictionRecord]:
        out = []
        for row in rows:
            out.append(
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
            )
        return out

    def recent(self, limit: int = 5000) -> list[PredictionRecord]:
        rows = (
            self._conn()
            .execute(
                "SELECT request_id,ts,model_version,served_by,churn_probability,"
                "prediction,latency_ms,features,actual,feedback_ts "
                "FROM predictions ORDER BY ts DESC LIMIT ?",
                (limit,),
            )
            .fetchall()
        )
        return self._rows_to_records(rows)

    def labelled(self, limit: int = 5000) -> list[PredictionRecord]:
        rows = (
            self._conn()
            .execute(
                "SELECT request_id,ts,model_version,served_by,churn_probability,"
                "prediction,latency_ms,features,actual,feedback_ts "
                "FROM predictions WHERE actual IS NOT NULL ORDER BY ts DESC LIMIT ?",
                (limit,),
            )
            .fetchall()
        )
        return self._rows_to_records(rows)

    def stats(self) -> dict[str, Any]:
        conn = self._conn()
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        labelled = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE actual IS NOT NULL"
        ).fetchone()[0]
        return {"total_predictions": total, "labelled": labelled}

    def save_rollout_state(self, state: dict[str, Any]) -> None:
        conn = self._conn()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO rollout_state VALUES (1,?,?,?,?,?)",
                (
                    state.get("mode", "off"),
                    float(state.get("canary_percent", 0)),
                    state.get("challenger_version"),
                    state.get("champion_version"),
                    time.time(),
                ),
            )

    def load_rollout_state(self) -> dict[str, Any] | None:
        row = (
            self._conn()
            .execute(
                "SELECT mode,canary_percent,challenger_version,champion_version,updated_ts "
                "FROM rollout_state WHERE id=1"
            )
            .fetchone()
        )
        if not row:
            return None
        return {
            "mode": row[0],
            "canary_percent": row[1],
            "challenger_version": row[2],
            "champion_version": row[3],
            "updated_ts": row[4],
        }

    def save_rollout_ladder(self, ladder: dict[str, Any]) -> None:
        """Persist canary-ladder metadata as JSON in the kv table."""
        conn = self._conn()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO kv (key, value) VALUES ('rollout_ladder', ?)",
                (json.dumps(ladder),),
            )

    def load_rollout_ladder(self) -> dict[str, Any] | None:
        row = self._conn().execute("SELECT value FROM kv WHERE key='rollout_ladder'").fetchone()
        return json.loads(row[0]) if row else None

    def record_retrain_event(self, trigger: str, passed: bool, reason: str) -> None:
        conn = self._conn()
        with conn:
            conn.execute(
                "INSERT INTO retrain_events (ts,trigger,passed,reason) VALUES (?,?,?,?)",
                (time.time(), trigger, int(passed), reason[:2000]),
            )

    def last_retrain_ts(self) -> float | None:
        row = (
            self._conn()
            .execute("SELECT ts FROM retrain_events ORDER BY ts DESC LIMIT 1")
            .fetchone()
        )
        return row[0] if row else None

    def retrains_today(self) -> int:
        day_start = time.time() - 86400
        return (
            self._conn()
            .execute("SELECT COUNT(*) FROM retrain_events WHERE ts >= ?", (day_start,))
            .fetchone()[0]
        )


def make_store(database_url: str = "", sqlite_path: str = "") -> PredictionStore:
    """Factory: Postgres when DATABASE_URL is set, else SQLite."""
    from src.config import DATABASE_URL, SQLITE_PATH

    url = database_url or DATABASE_URL
    if url.startswith("postgres"):
        # Deliberately loud: silently serving from a local SQLite file while the
        # operator believes Postgres is in use hides a whole class of incidents.
        from src.monitoring.postgres import PostgresStore

        # The driver is resolved inside PostgresStore.__init__, so the guard has
        # to wrap construction too — an ImportError there is the same failure.
        try:
            return PostgresStore(url)
        except ImportError as exc:  # pragma: no cover - depends on the host
            raise RuntimeError(
                "DATABASE_URL is set to Postgres but the psycopg driver is not "
                "installed. Run: pip install 'psycopg[binary]' — or unset "
                "DATABASE_URL to use the SQLite store."
            ) from exc
    return SQLiteStore(sqlite_path or SQLITE_PATH)


class AsyncPredictionLogger:
    """Non-blocking writer: bounded queue + background flush thread.

    Contract: :meth:`log` never blocks and never raises. On overflow the record
    is dropped and ``dropped_logs_total`` is incremented, so an incident in the
    monitoring path cannot turn into an incident in the serving path.
    """

    def __init__(
        self,
        store: PredictionStore,
        max_queue: int = 10_000,
        flush_interval: float = 2.0,
        batch_size: int = 100,
    ) -> None:
        self.store = store
        self.max_queue = max_queue
        self.flush_interval = flush_interval
        self.batch_size = batch_size
        self._queue: queue.Queue[PredictionRecord] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.dropped_logs_total = 0
        self.written_total = 0
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="log-writer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Flush what is queued, then stop. Called on SIGTERM / lifespan exit."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)
        self._flush(max_batches=1000)

    # -- hot path ----------------------------------------------------------
    def log(self, record: PredictionRecord) -> bool:
        """Enqueue a record. Returns False if it was dropped. Never raises."""
        try:
            self._queue.put_nowait(record)
            return True
        except queue.Full:
            with self._lock:
                self.dropped_logs_total += 1
            return False

    def log_many(self, records: list[PredictionRecord]) -> int:
        """Enqueue many records at once (batch path). Never blocks, never raises."""
        accepted = 0
        for record in records:
            if self.log(record):
                accepted += 1
        return accepted

    # -- background --------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            self._flush(max_batches=1)
            self._stop.wait(self.flush_interval)
        self._flush(max_batches=50)

    def _flush(self, max_batches: int) -> int:
        written = 0
        for _ in range(max_batches):
            batch: list[PredictionRecord] = []
            try:
                while len(batch) < self.batch_size:
                    batch.append(self._queue.get_nowait())
            except queue.Empty:
                pass
            if not batch:
                break
            try:
                written += self.store.insert_many(batch)
            except Exception:
                logger.exception("failed to persist %d predictions", len(batch))
            finally:
                for _ in batch:
                    self._queue.task_done()
        with self._lock:
            self.written_total += written
        return written

    def flush_now(self, timeout: float = 5.0) -> int:
        """Synchronously drain the queue.

        Only for the cold path (e.g. before attaching feedback to a just-served
        prediction). Never call this from the hot path.
        """
        deadline = time.time() + timeout
        written = 0
        while time.time() < deadline:
            written += self._flush(max_batches=100)
            if self._queue.empty():
                break
            time.sleep(0.005)
        return written

    def pending(self) -> int:
        return self._queue.qsize()

    def stats(self) -> dict[str, int]:
        return {
            "dropped_logs_total": self.dropped_logs_total,
            "written_total": self.written_total,
            "queue_depth": self.pending(),
            "queue_max": self.max_queue,
        }


def record_to_dict(record: PredictionRecord) -> dict[str, Any]:
    """Serialise a record for JSON responses / reports."""
    d = asdict(record)
    d.pop("extra", None)
    return d

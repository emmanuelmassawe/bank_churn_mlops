"""FastAPI dependencies: model registry, logger, store, auth.

Everything is resolved through ``Depends`` so tests can swap implementations
without touching global state.
"""

from __future__ import annotations

import hmac
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import Header, HTTPException

from src import config

logger = logging.getLogger(__name__)


@dataclass
class ModelRegistry:
    """Holds the loaded champion/challenger models (in-process cache)."""

    champion: Any = None
    champion_version: str | None = None
    challenger: Any = None
    challenger_version: str | None = None
    load_error: str | None = None
    warm: bool = False
    loaded_at: float | None = None
    extra: dict = field(default_factory=dict)

    def ready(self) -> bool:
        return self.champion is not None and self.warm


_REGISTRY = ModelRegistry()


def get_registry() -> ModelRegistry:
    """Return the process-wide registry cache."""
    return _REGISTRY


def reset_registry() -> None:
    """Test hook."""
    global _REGISTRY
    _REGISTRY = ModelRegistry()


@dataclass
class AppState:
    """Everything the routers need, resolved once at startup."""

    store: Any = None
    log_writer: Any = None


_STATE = AppState()


def get_state() -> AppState:
    return _STATE


def get_store():
    """Prediction store (SQLite by default)."""
    if _STATE.store is None:
        from src.monitoring.store import make_store

        _STATE.store = make_store()
    return _STATE.store


def get_log_writer():
    """Async prediction logger, created lazily so tests can stub the store."""
    if _STATE.log_writer is None:
        from src.monitoring.store import AsyncPredictionLogger

        _STATE.log_writer = AsyncPredictionLogger(
            get_store(),
            max_queue=config.LOG_QUEUE_MAX,
            flush_interval=config.LOG_FLUSH_INTERVAL_SECONDS,
            batch_size=config.LOG_FLUSH_BATCH_SIZE,
        )
        _STATE.log_writer.start()
    return _STATE.log_writer


async def require_admin(
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
) -> None:
    """Constant-time admin token check. Fails closed if unset in production."""
    expected = os.getenv("ADMIN_TOKEN", config.ADMIN_TOKEN)
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="ADMIN_TOKEN is not configured; admin API is disabled.",
        )
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=403, detail="Invalid admin token")


def page_limit(limit: int = 100) -> int:
    return max(1, min(limit, 1000))


def iter_chunks(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


_ROLLOUT_CACHE: Any = None


def get_rollout_cache() -> Any:
    """Process-wide rollout-state cache, shared by the API and orchestration.

    A single instance matters: if orchestration flipped the routing row but the
    API kept reading a different cache, the canary would silently not start.
    Orchestration calls ``.invalidate()`` after writing the row.
    """
    global _ROLLOUT_CACHE
    if _ROLLOUT_CACHE is None:
        from api.routing import RolloutStateCache
        from src import config
        from src.monitoring.store import make_store

        _ROLLOUT_CACHE = RolloutStateCache(make_store(), ttl=config.ROLLOUT_STATE_TTL_SECONDS)
    return _ROLLOUT_CACHE

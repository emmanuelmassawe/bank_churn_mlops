"""Application-level champion/challenger traffic routing.

Exists so shadow and canary work identically on docker-compose, bare metal and
Kubernetes. A K8s ingress canary is documented separately as an alternative.

Design constraints met here:

* **O(1) decision.** Sticky assignment is a hash of the request id — no table
  lookups, no per-request DB read on the hot path (state is cached with a TTL).
* **Shadow never affects the response.** It is dispatched as a background task
  with its own timeout; failures are swallowed and counted.
* **Deterministic stickiness.** The same request id always receives the same
  decision for a given percentage, so a retried request never flips cohorts.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

logger = logging.getLogger(__name__)

MODES = ("off", "shadow", "canary")


@dataclass
class RolloutState:
    """Current rollout configuration (mirrors a single DB row)."""

    mode: str = "off"
    canary_percent: float = 0.0
    challenger_version: str | None = None
    champion_version: str | None = None
    updated_ts: float = 0.0

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not 0 <= self.canary_percent <= 100:
            raise ValueError("canary_percent must be within [0, 100]")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def bucket(request_id: str) -> float:
    """Map a request id to a stable point in [0, 100)."""
    digest = hashlib.sha256(request_id.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 * 100.0


def route(request_id: str, state: RolloutState) -> str:
    """Decide who serves this request.

    Returns:
        ``"champion"``, ``"challenger"`` (canary hit) or ``"shadow"`` (served by
        champion, mirrored to challenger).
    """
    if state.mode == "off" or not state.challenger_version:
        return "champion"
    if state.mode == "shadow":
        return "shadow"
    if state.mode == "canary" and bucket(request_id) < state.canary_percent:
        return "challenger"
    return "champion"


class RolloutStateCache:
    """TTL cache over the store, so the hot path does not hit the DB."""

    def __init__(self, store: Any, ttl: float = 5.0) -> None:
        self._store = store
        self._ttl = ttl
        self._cached: RolloutState | None = None
        self._fetched_at = 0.0
        self._db_reads = 0

    def get(self) -> RolloutState:
        now = time.monotonic()
        if self._cached is not None and (now - self._fetched_at) < self._ttl:
            return self._cached
        raw = self._store.load_rollout_state() if self._store else None
        self._db_reads += 1
        if raw:
            self._cached = RolloutState(
                mode=raw.get("mode", "off"),
                canary_percent=float(raw.get("canary_percent", 0.0)),
                challenger_version=raw.get("challenger_version"),
                champion_version=raw.get("champion_version"),
                updated_ts=float(raw.get("updated_ts", 0.0)),
            )
        else:
            self._cached = RolloutState()
        self._fetched_at = now
        return self._cached

    def set(self, state: RolloutState) -> None:
        state.validate()
        self._cached = state
        self._fetched_at = time.monotonic()
        if self._store:
            self._store.save_rollout_state(state.as_dict())

    def invalidate(self) -> None:
        self._cached = None
        self._fetched_at = 0.0

    @property
    def db_reads(self) -> int:
        return self._db_reads

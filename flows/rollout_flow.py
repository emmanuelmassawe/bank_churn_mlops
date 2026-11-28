"""Rollout flow: step the canary ladder.

Each run evaluates the current canary window and advances, holds, promotes or
rolls back. Separating this from the retrain flow matters: the retrain takes
minutes, a canary step takes as long as it takes to collect traffic.
"""

from __future__ import annotations

import logging
from typing import Any

from prefect import flow, task

logger = logging.getLogger(__name__)


@task(name="advance-canary")
def advance() -> dict[str, Any]:
    """Evaluate the canary window and act on the verdict."""
    from src.orchestration import advance_canary

    result = advance_canary()
    logger.info("canary action=%s", result.get("action"))
    return result


@flow(name="bank-churn-rollout-flow", log_prints=True)
def rollout_flow(steps: int = 1) -> list[dict[str, Any]]:
    """Advance the canary ladder up to ``steps`` times.

    Stops early on any action other than ``advance`` or ``promote``, so a hold or
    a rollback is not retried in a loop.
    """
    results: list[dict[str, Any]] = []
    for _ in range(max(1, steps)):
        result = advance()
        results.append(result)
        if result.get("action") not in {"advance", "promote"}:
            break
    return results


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    rollout_flow()

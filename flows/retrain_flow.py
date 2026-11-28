"""Retrain flow: the cold path from a drift signal to a gated challenger.

Sequencing only — the decisions live in ``src.orchestration`` (which reuses the
pure gate in ``src.evaluate``). Keeping the flow this thin means the same logic
runs under Prefect, under GitHub Actions, and from a laptop via the CLI.
"""

from __future__ import annotations

import logging
from typing import Any

from prefect import flow, task

logger = logging.getLogger(__name__)


@task(name="retrain-and-gate", retries=0, timeout_seconds=3600)
def retrain_and_gate(force: bool = False) -> dict[str, Any]:
    """Train a challenger and run the quality gate against the champion."""
    from src.orchestration import run_retrain_and_rollout

    result = run_retrain_and_rollout(force=force)
    logger.info("retrain status=%s", result.get("status"))
    return result


@flow(name="bank-churn-retrain-flow", log_prints=True)
def retrain_flow(force: bool = False) -> dict[str, Any]:
    """Full loop: drift -> retrain -> gate -> shadow -> canary.

    Args:
        force: skip the drift trigger and the cooldown (used by CD and the demo).
    """
    return retrain_and_gate(force=force)


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    retrain_flow()

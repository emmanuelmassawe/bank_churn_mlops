"""Monitoring flow: one drift evaluation per tick.

This is the **cold path**. It never runs inside a request; it runs on a schedule
(Prefect deployment, Kubernetes CronJob, or the ``monitor`` GitHub Actions
workflow) and reports a decision the rest of the system can act on.

Exit-code-free by design: the flow returns a dict, so the caller decides what a
drift signal means. ``python -m src.cli monitor`` is the CLI wrapper that maps it
to exit code 10.
"""

from __future__ import annotations

import logging
from typing import Any

from prefect import flow, task

logger = logging.getLogger(__name__)


@task(name="detect-drift")
def detect_drift(write_reports: bool = True) -> dict[str, Any]:
    """Run data drift, prediction drift and concept drift; return the decision."""
    from src.monitoring.decision import run_monitoring_cycle

    decision = run_monitoring_cycle(write_reports=write_reports)
    logger.info("drift decision: trigger=%s severity=%s", decision.trigger, decision.severity)
    return decision.as_dict()


@flow(name="bank-churn-monitor-flow", log_prints=True)
def monitor_flow(write_reports: bool = True) -> dict[str, Any]:
    """Evaluate drift once and return the retrain decision."""
    return detect_drift(write_reports=write_reports)


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    monitor_flow()

"""Prefect flows for the bank-churn MLOps loop.

Run any of these as ``python -m flows.<module>`` or register them with
``prefect deploy``. Locally the same functions are reachable through
``python -m src.cli`` so GitHub Actions and CronJobs do not need Prefect.
"""

from flows.deployments import DEPLOYMENTS
from flows.monitor_flow import monitor_flow
from flows.retrain_flow import retrain_flow
from flows.rollout_flow import rollout_flow

__all__ = ["DEPLOYMENTS", "monitor_flow", "retrain_flow", "rollout_flow"]

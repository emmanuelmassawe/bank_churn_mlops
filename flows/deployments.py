"""Prefect deployment definitions.

Kept as data so they can be applied without a running Prefect server:

    prefect deploy --all            # from the repo root
    python -c "from flows.deployments import DEPLOYMENTS; print(DEPLOYMENTS)"

Locally the same schedule is honoured by cron / Kubernetes CronJob (see
``k8s/base/cronjobs.yaml``), so the demo does not require Prefect Cloud.
"""

from __future__ import annotations

DEPLOYMENTS: list[dict[str, object]] = [
    {
        "name": "monitor-every-6h",
        "entrypoint": "flows/monitor_flow.py:monitor_flow",
        "interval_seconds": 6 * 3600,
        "description": "Data + prediction + concept drift check. Cheap, read-only.",
        "work_pool": "default",
    },
    {
        "name": "retrain-on-drift",
        "entrypoint": "flows/retrain_flow.py:retrain_flow",
        "interval_seconds": 24 * 3600,
        "description": "Retrain and gate. No-ops unless monitoring reported drift.",
        "work_pool": "default",
    },
    {
        "name": "canary-step",
        "entrypoint": "flows/rollout_flow.py:rollout_flow",
        "interval_seconds": 15 * 60,
        "description": "Advance/hold/rollback the canary ladder.",
        "work_pool": "default",
    },
]

if __name__ == "__main__":  # pragma: no cover
    import json

    print(json.dumps(DEPLOYMENTS, indent=2))

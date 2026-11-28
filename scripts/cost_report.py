#!/usr/bin/env python3
"""Cost of one prediction, measured rather than assumed.

The important insight is that *inference is nearly free and the demo costs
nothing* — the real cost of this system is the idle infrastructure, which is why
the architecture is built to scale to zero.

Two numbers are computed:

* **marginal cost per prediction** — CPU-seconds burned per request, priced at
  the on-demand rate of the machine class it was measured on;
* **infrastructure cost** — the fixed monthly bill of the recommended
  deployment, from published list prices, with the source of each price noted.

Usage::

    python scripts/cost_report.py
    python scripts/cost_report.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Measured on this machine (docs/PERFORMANCE.md): 2 vCPU Xeon @ 2.60 GHz.
# Per-request CPU cost = measured latency x cores actually busy. uvicorn is
# single-threaded per worker and the model call dominates, so one core is busy
# for the duration of the request.
MEASURED = {
    "hardware": "Intel(R) Xeon(R) Processor @ 2.60GHz (2 vCPU)",
    "workers": 2,
    "p50_latency_ms_single_worker": 15.14,
    "rps_per_worker_concurrency_1": 49.8,
    "rps_two_workers_concurrency_8": 104.1,
    "rps_two_workers_concurrency_32": 97.9,
}

# Published on-demand list prices, USD, captured 2026-11. Kept as data with the
# source so the arithmetic can be checked.
PRICES = {
    "aws_t4g_medium_hourly": {"usd": 0.0336, "vcpu": 2, "source": "AWS EC2 on-demand, us-east-1"},
    "aws_m7g_large_hourly": {"usd": 0.1632, "vcpu": 2, "source": "AWS EC2 on-demand, us-east-1"},
    "aws_rds_db_t4g_micro_hourly": {
        "usd": 0.0324,
        "source": "AWS RDS PostgreSQL single-AZ on-demand, us-east-1",
    },
    "aws_s3_gb_month": {"usd": 0.023, "source": "AWS S3 Standard, first 50 TB"},
    "github_actions_per_1000_min": {
        "usd": 0.0,
        "source": "Free tier: 2,000 min/month private, unlimited public",
    },
}

HOURS_PER_MONTH = 730


def marginal_cost_per_prediction(latency_ms: float, hourly_price: float, vcpu: int = 2) -> dict:
    """Cost of CPU time consumed by one request.

    A request occupies one core for ``latency_ms``. The instance price buys
    ``vcpu`` cores for the hour, so the share attributable to one request is
    ``latency / 3600 / vcpu`` of the hourly price.
    """
    core_seconds = latency_ms / 1000.0
    cost = core_seconds / 3600.0 / vcpu * hourly_price
    return {
        "latency_ms": latency_ms,
        "core_seconds": round(core_seconds, 6),
        "usd_per_prediction": cost,
        "predictions_per_usd": round(1 / cost) if cost else None,
    }


def infrastructure() -> list[dict[str, Any]]:
    """Fixed monthly cost of the recommended small deployment."""
    t4g = PRICES["aws_t4g_medium_hourly"]
    rds = PRICES["aws_rds_db_t4g_micro_hourly"]

    items = [
        {
            "item": "API pods (3 x t4g.medium, always on)",
            "monthly_usd": round(t4g["usd"] * HOURS_PER_MONTH * 3, 2),
            "basis": f"3 x ${t4g['usd']}/h x {HOURS_PER_MONTH}h — {t4g['source']}",
            "avoidable": (
                "Yes: scale to 1 replica off-hours, or run on KEDA scale-to-zero. "
                "Deploys in this repo already permit minReplicas 1 (k8s/overlays/dev)."
            ),
        },
        {
            "item": "Postgres (db.t4g.micro, single-AZ)",
            "monthly_usd": round(rds["usd"] * HOURS_PER_MONTH, 2),
            "basis": f"${rds['usd']}/h x {HOURS_PER_MONTH}h — {rds['source']}",
            "avoidable": "Yes: SQLite on a PVC for a single-replica demo (this repo's default).",
        },
        {
            "item": "MLflow tracking (self-hosted, 1 x t4g.medium)",
            "monthly_usd": round(t4g["usd"] * HOURS_PER_MONTH, 2),
            "basis": f"1 x ${t4g['usd']}/h — same instance class as the API",
            "avoidable": "Partially: runs fine as a sidecar or on a laptop for a demo.",
        },
        {
            "item": "Object storage (models + artifacts, 20 GB)",
            "monthly_usd": round(20 * PRICES["aws_s3_gb_month"]["usd"], 2),
            "basis": f"20 GB x ${PRICES['aws_s3_gb_month']['usd']}/GB — {PRICES['aws_s3_gb_month']['source']}",
            "avoidable": "No, but it is noise at this size.",
        },
        {
            "item": "CI/CD (GitHub Actions)",
            "monthly_usd": round(
                4 * 30 * 12 * PRICES["github_actions_per_1000_min"]["usd"] / 1000, 2
            ),
            "basis": "About 4 runs/day x 12 min on a public repo — free tier",
            "avoidable": "Already free for public repositories.",
        },
    ]
    return items


def retraining_cost() -> dict[str, Any]:
    """Cost of one retrain cycle (train + gate + shadow)."""
    # Measured: a full `python -m src.cli cycle` on 10k rows takes ~28 s wall on
    # 2 vCPU. Overheads (MLflow logging, gate evaluation) are included in that.
    seconds = 28.0
    hourly = PRICES["aws_t4g_medium_hourly"]["usd"]
    cost = seconds / 3600.0 * hourly
    return {
        "cycle_seconds_measured": seconds,
        "usd_per_cycle": round(cost, 6),
        "usd_per_cycle_at_max_2_per_day": round(cost * 2 * 30, 4),
        "note": (
            "The guards cap retraining at 2/day (ADR-008), so even a permanently "
            "drifting model costs cents per month to retrain."
        ),
    }


def build_report() -> dict[str, Any]:
    """Assemble the full report."""
    t4g_price = PRICES["aws_t4g_medium_hourly"]["usd"]
    marginal = marginal_cost_per_prediction(MEASURED["p50_latency_ms_single_worker"], t4g_price)
    at_peak = marginal_cost_per_prediction(68.52, t4g_price)  # p50 at concurrency 8

    items = infrastructure()
    return {
        "measured": MEASURED,
        "marginal": {
            "at_p50_single_worker": marginal,
            "at_p50_concurrency_8": at_peak,
        },
        "infrastructure": {
            "items": items,
            "total_monthly_usd": round(sum(i["monthly_usd"] for i in items), 2),
        },
        "retraining": retraining_cost(),
        "demo_cost_usd": 0.0,
    }


def main() -> int:
    """Entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = build_report()

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    m = report["marginal"]["at_p50_single_worker"]
    peak = report["marginal"]["at_p50_concurrency_8"]

    print(f"hardware: {report['measured']['hardware']}\n")
    print("MARGINAL COST PER PREDICTION")
    print(
        f"  p50 {m['latency_ms']:.2f} ms -> ${m['usd_per_prediction']:.9f}  "
        f"({m['predictions_per_usd']:,} predictions per dollar)"
    )
    print(
        f"  p50 at concurrency 8: {peak['latency_ms']:.2f} ms -> "
        f"${peak['usd_per_prediction']:.9f}\n"
    )

    print("INFRASTRUCTURE (monthly, list prices)")
    for item in report["infrastructure"]["items"]:
        print(f"  {item['monthly_usd']:>7.2f}  {item['item']}")
    print(f"  {'-' * 7}")
    print(f"  {report['infrastructure']['total_monthly_usd']:>7.2f}  total\n")

    rt = report["retraining"]
    print("RETRAINING")
    print(f"  measured cycle: {rt['cycle_seconds_measured']}s -> ${rt['usd_per_cycle']:.6f}")
    print(f"  worst case at the 2/day cap: ${rt['usd_per_cycle_at_max_2_per_day']}/month\n")

    print("DEMO ON A LAPTOP")
    print(f"  ${report['demo_cost_usd']:.2f} — everything runs locally; no cloud account.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

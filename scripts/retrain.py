#!/usr/bin/env python3
"""Retrain and gate a challenger. Used by ``ct.yml`` (continuous training)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.orchestration import run_retrain_and_rollout  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> int:
    """Entrypoint: ``python scripts/retrain.py [--force] [--json]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="skip the drift check")
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = parser.parse_args()

    result = run_retrain_and_rollout(force=args.force)

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        status = result.get("status", "unknown")
        print(f"status: {status}")
        for stage in result.get("stages", []):
            print(f"  - {stage['stage']}: {json.dumps(stage['detail'], default=str)[:160]}")

    # Exit code contract for CI: 0 ok/canary, 20 gate failed, 30 error.
    return {"error": 30, "gate_failed": 20}.get(result.get("status", ""), 0)


if __name__ == "__main__":
    sys.exit(main())

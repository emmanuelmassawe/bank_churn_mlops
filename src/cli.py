"""Single entrypoint shared by Prefect flows, GitHub Actions and CronJobs.

python -m src.cli train --bootstrap
python -m src.cli monitor
python -m src.cli retrain
python -m src.cli cycle [--force]
python -m src.cli canary-advance
python -m src.cli promote | rollback | model-info
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow `python -m src.cli` from the repo root to import `src.*` and `scripts.*`.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logger = logging.getLogger("churn.cli")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def cmd_train(args: argparse.Namespace) -> int:
    from src.train_flow import metrics_json, train

    result = train(
        params=(
            {"n_estimators": args.n_estimators, "max_depth": args.max_depth}
            if args.n_estimators
            else None
        ),
        set_champion=args.bootstrap,
    )
    print(f"registered version {result.version}")
    print(metrics_json(result.metrics))
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    from src.monitoring.decision import run_monitoring_cycle

    decision = run_monitoring_cycle(write_reports=not args.no_reports)
    print(json.dumps(decision.as_dict(), indent=2, default=str))
    return 0 if not decision.trigger else 10  # 10 = retrain requested


def cmd_retrain(args: argparse.Namespace) -> int:
    from flows.retrain_flow import retrain_with_gate

    outcome = retrain_with_gate(force=args.force)
    print(json.dumps(outcome, indent=2, default=str))
    return 0 if outcome.get("passed") else 20


def cmd_cycle(args: argparse.Namespace) -> int:
    from src.orchestration import run_retrain_and_rollout

    result = run_retrain_and_rollout(force=args.force)
    print(json.dumps(result, indent=2, default=str))
    return 0 if result.get("status") not in {"error", "gate_failed"} else 20


def cmd_canary_advance(_: argparse.Namespace) -> int:
    from src.orchestration import advance_canary

    result = advance_canary()
    print(json.dumps(result, indent=2, default=str))
    return 0 if result.get("action") != "rollback" else 30


def cmd_promote(args: argparse.Namespace) -> int:
    from src.registry import get_alias_versions, promote
    from src.train_flow import setup_mlflow

    setup_mlflow()
    promote(args.version)
    print(json.dumps(get_alias_versions(), indent=2))
    return 0


def cmd_rollback(_: argparse.Namespace) -> int:
    from src.registry import get_alias_versions, rollback
    from src.train_flow import setup_mlflow

    setup_mlflow()
    rollback()
    print(json.dumps(get_alias_versions(), indent=2))
    return 0


def cmd_model_info(_: argparse.Namespace) -> int:
    from src.registry import model_info
    from src.train_flow import setup_mlflow

    setup_mlflow()
    print(json.dumps(model_info(), indent=2, default=str))
    return 0


def cmd_drift_demo(args: argparse.Namespace) -> int:
    from scripts.simulate_drift import simulate

    n = simulate(mode=args.mode, n_requests=args.requests, seed=args.seed)
    print(f"generated {n} requests in mode={args.mode}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train and register a model")
    p.add_argument("--bootstrap", action="store_true", help="also set @champion")
    p.add_argument("--n-estimators", type=int, default=None)
    p.add_argument("--max-depth", type=int, default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("monitor", help="run one drift-monitoring cycle")
    p.add_argument("--no-reports", action="store_true")
    p.set_defaults(func=cmd_monitor)

    p = sub.add_parser("retrain", help="retrain and gate against champion")
    p.add_argument("--force", action="store_true", help="ignore cooldown")
    p.set_defaults(func=cmd_retrain)

    p = sub.add_parser("cycle", help="monitor -> retrain -> gate -> shadow -> canary")
    p.add_argument("--force", action="store_true", help="skip the drift check and cooldown")
    p.set_defaults(func=cmd_cycle)

    sub.add_parser(
        "canary-advance", help="evaluate the canary window and step the ladder"
    ).set_defaults(func=cmd_canary_advance)

    p = sub.add_parser("promote", help="promote @challenger to @champion")
    p.add_argument("--version", default=None)
    p.set_defaults(func=cmd_promote)

    sub.add_parser("rollback", help="roll back to @previous_champion").set_defaults(
        func=cmd_rollback
    )
    sub.add_parser("model-info", help="print champion/challenger metadata").set_defaults(
        func=cmd_model_info
    )

    p = sub.add_parser("simulate-drift", help="generate traffic for the drift demo")
    p.add_argument("--mode", default="covariate", choices=["none", "covariate", "concept", "both"])
    p.add_argument("--requests", type=int, default=800)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_drift_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entrypoint."""
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

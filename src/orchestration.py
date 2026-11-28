"""End-to-end orchestration: drift -> retrain -> gate -> shadow -> canary.

Everything that *decides* something is a pure function elsewhere (drift,
should_retrain, compare_models, route). This module only sequences the I/O and
keeps the canary ladder, so the loop the brief asks for exists in one readable
place:

    monitor ──► should_retrain? ──no──► stop
                    │yes
                    ▼
            retrain challenger ──► quality gate ──fail──► keep champion
                    │pass
                    ▼
            shadow (agreement check) ──► canary 5 → 25 → 50 → 100
                                              │
                                              └─ regression ──► auto-rollback
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from api.routing import RolloutState
from src import config
from src.schema import FEATURES, TARGET

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Shadow evaluation
# --------------------------------------------------------------------------


@dataclass
class ShadowResult:
    """Outcome of scoring the challenger alongside the champion."""

    n_requests: int
    agreement_rate: float
    champion_mean_probability: float
    challenger_mean_probability: float
    mean_abs_delta: float
    ready: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_requests": self.n_requests,
            "agreement_rate": round(self.agreement_rate, 4),
            "champion_mean_probability": round(self.champion_mean_probability, 4),
            "challenger_mean_probability": round(self.challenger_mean_probability, 4),
            "mean_abs_delta": round(self.mean_abs_delta, 4),
            "ready": self.ready,
            "reasons": self.reasons,
        }


def evaluate_shadow(
    champion: Any,
    challenger: Any,
    frame: pd.DataFrame,
    *,
    min_requests: int | None = None,
    min_agreement: float | None = None,
) -> ShadowResult:
    """Score both models on the same traffic and decide whether to canary.

    Shadow mode is a free rehearsal: the challenger sees real requests and never
    serves a response. Two signals gate the promotion to canary:

    * **agreement rate** — if the challenger disagrees with the champion on most
      rows, its behaviour is not understood well enough to expose users to it;
    * **probability shift** — a large mean delta suggests a scoring bug (e.g. the
      PyFuncModel-probability defect in ADR-001) rather than a better model.

    Args:
        champion: model that currently serves traffic.
        challenger: candidate model.
        frame: feature frame of recent live requests.
        min_requests: override for ``MIN_SHADOW_REQUESTS``.
        min_agreement: override for ``MIN_AGREEMENT_RATE``.
    """
    from api.inference import positive_probability

    min_requests = config.MIN_SHADOW_REQUESTS if min_requests is None else min_requests
    min_agreement = config.MIN_AGREEMENT_RATE if min_agreement is None else min_agreement

    n = len(frame)
    if n == 0:
        return ShadowResult(0, 0.0, 0.0, 0.0, 0.0, False, ["no shadow traffic observed"])

    champ_probs = positive_probability(champion, frame)
    chal_probs = positive_probability(challenger, frame)

    champ_pred = [1 if p >= 0.5 else 0 for p in champ_probs]
    chal_pred = [1 if p >= 0.5 else 0 for p in chal_probs]
    agreement = sum(a == b for a, b in zip(champ_pred, chal_pred, strict=True)) / n
    deltas = [abs(a - b) for a, b in zip(champ_probs, chal_probs, strict=True)]
    mean_delta = sum(deltas) / n

    reasons: list[str] = []
    if n < min_requests:
        reasons.append(f"only {n} shadow requests, need {min_requests}")
    if agreement < min_agreement:
        reasons.append(f"agreement {agreement:.2%} below {min_agreement:.0%}")

    mean_champ = sum(champ_probs) / n
    mean_chal = sum(chal_probs) / n
    if mean_champ > 0 and abs(mean_chal - mean_champ) / mean_champ > 0.5:
        reasons.append(
            f"mean probability moved {(mean_chal - mean_champ) / mean_champ:+.0%}; "
            "likely a scoring bug"
        )

    return ShadowResult(
        n_requests=n,
        agreement_rate=agreement,
        champion_mean_probability=mean_champ,
        challenger_mean_probability=mean_chal,
        mean_abs_delta=mean_delta,
        ready=not reasons,
        reasons=reasons,
    )


# --------------------------------------------------------------------------
# Canary ladder
# --------------------------------------------------------------------------


@dataclass
class LadderState:
    """Position on the canary ladder (5% -> 25% -> 50% -> 100%)."""

    status: str = "idle"  # idle | canary | promoted | rolled_back
    step_index: int = 0
    canary_version: str | None = None
    champion_version: str | None = None
    started_at: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def percent(self) -> float:
        steps = config.CANARY_STEPS
        return float(steps[min(self.step_index, len(steps) - 1)])

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "step_index": self.step_index,
            "percent": self.percent,
            "canary_version": self.canary_version,
            "champion_version": self.champion_version,
            "started_at": self.started_at,
            "history": self.history,
        }

    @classmethod
    def from_rollout(cls, state: RolloutState, ladder: dict[str, Any] | None) -> LadderState:
        """Rebuild from the routing row plus its stored ladder metadata."""
        ladder = ladder or {}
        return cls(
            status=ladder.get("status", "canary" if state.mode == "canary" else "idle"),
            step_index=int(ladder.get("step_index", 0)),
            canary_version=state.challenger_version,
            champion_version=state.champion_version,
            started_at=float(ladder.get("started_at", 0.0)),
            history=list(ladder.get("history", [])),
        )


@dataclass
class StepVerdict:
    """Whether the canary may advance, hold, or must roll back."""

    action: str  # advance | hold | rollback | promote
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "reasons": self.reasons, "metrics": self.metrics}


def canary_verdict(
    champion_preds: list[int],
    challenger_preds: list[int],
    champion_errors: int = 0,
    challenger_errors: int = 0,
    *,
    champion_recall: float | None = None,
    challenger_recall: float | None = None,
    min_samples: int | None = None,
    max_error_rate: float | None = None,
    min_agreement: float | None = None,
    max_recall_drop: float | None = None,
) -> StepVerdict:
    """Decide what to do with the current canary step. Pure, so it is testable.

    Rollback needs **evidence of harm**, and there are exactly two kinds:

    * the challenger's error rate exceeds ``max_error_rate`` — it is breaking
      requests, which no quality argument excuses;
    * the challenger's *measured* recall on labelled traffic drops more than
      ``max_recall_drop`` below the champion's — it is making worse decisions.

    Disagreement alone is **not** harm. A retrain exists precisely to change
    predictions, so low agreement only *holds* the rollout for a human. Rolling
    back on disagreement would kill every genuinely improved model.

    Args:
        champion_preds: labels served by the champion in this window.
        challenger_preds: labels served by the challenger in the same window.
        champion_errors: 5xx/timeouts attributed to the champion.
        challenger_errors: 5xx/timeouts attributed to the challenger.
        champion_recall: recall on labelled champion traffic, if available.
        challenger_recall: recall on labelled challenger traffic, if available.
        min_samples: minimum rows before any judgement (defaults to 20).
        max_error_rate: rollback above this (``MAX_ERROR_RATE``, default 5%).
        min_agreement: hold below this (``MIN_AGREEMENT_RATE``, default 80%).
        max_recall_drop: rollback beyond this (``PERF_DROP_THRESHOLD``, default 5%).
    """
    min_samples = 20 if min_samples is None else min_samples
    max_error_rate = config.MAX_ERROR_RATE if max_error_rate is None else max_error_rate
    min_agreement = config.MIN_AGREEMENT_RATE if min_agreement is None else min_agreement
    max_recall_drop = config.PERF_DROP_THRESHOLD if max_recall_drop is None else max_recall_drop

    n_chal = len(challenger_preds)
    n_champ = len(champion_preds)
    metrics: dict[str, Any] = {"champion_samples": n_champ, "challenger_samples": n_chal}

    if n_chal == 0:
        return StepVerdict("hold", ["no challenger traffic yet"], metrics)

    chal_rate = challenger_errors / n_chal
    metrics["challenger_error_rate"] = round(chal_rate, 4)
    if chal_rate > max_error_rate:
        return StepVerdict(
            "rollback",
            [f"challenger error rate {chal_rate:.1%} above {max_error_rate:.0%}"],
            metrics,
        )
    if n_champ:
        champ_rate = champion_errors / n_champ
        metrics["champion_error_rate"] = round(champ_rate, 4)
        if champ_rate > max_error_rate and chal_rate <= max_error_rate:
            return StepVerdict(
                "hold",
                [f"champion error rate {champ_rate:.1%} elevated; not a canary signal"],
                metrics,
            )

    if n_chal < min_samples:
        return StepVerdict("hold", [f"{n_chal} challenger samples, need {min_samples}"], metrics)

    # Evidence of harm #2: a measured quality regression on labelled traffic.
    if champion_recall is not None and challenger_recall is not None:
        drop = champion_recall - challenger_recall
        metrics["champion_recall"] = round(champion_recall, 4)
        metrics["challenger_recall"] = round(challenger_recall, 4)
        metrics["recall_drop"] = round(drop, 4)
        if drop > max_recall_drop:
            return StepVerdict(
                "rollback",
                [f"live recall fell {drop:.1%} ({challenger_recall:.3f} vs {champion_recall:.3f})"],
                metrics,
            )

    if n_champ:
        common = min(n_champ, n_chal)
        agreement = (
            sum(
                a == b
                for a, b in zip(champion_preds[:common], challenger_preds[:common], strict=True)
            )
            / common
        )
        metrics["agreement_rate"] = round(agreement, 4)
        if agreement < min_agreement:
            # Not harm -- merely not understood. Hold and let a human decide.
            return StepVerdict(
                "hold",
                [f"agreement {agreement:.1%} below {min_agreement:.0%}; review before promoting"],
                metrics,
            )

    return StepVerdict("advance", [], metrics)


def _recall(rows: list[Any]) -> float | None:
    """Recall over labelled rows only; None when there is nothing to measure.

    A canary on unlabelled traffic must not be scored by guessing, so we return
    None and the ladder falls through to the error-rate and agreement checks.
    """
    labelled = [r for r in rows if r.actual is not None and r.prediction is not None]
    positives = [r for r in labelled if r.actual == 1]
    if not positives:
        return None
    return sum(1 for r in positives if r.prediction == 1) / len(positives)


def advance_canary() -> dict[str, Any]:
    """One ladder step: evaluate the window, then advance / hold / roll back.

    Called by ``/v1/admin/rollout/advance`` and by ``scripts/e2e_demo.sh``. State
    lives in the prediction DB (see ``api.routing``) so no extra infra is needed.
    """
    from api.deps import get_rollout_cache
    from src.monitoring.store import make_store
    from src.registry import promote, rollback

    store = make_store()
    routing_state = RolloutState(**store.load_rollout_state())
    if routing_state.mode != "canary" or not routing_state.challenger_version:
        return {"action": "noop", "reason": "no canary in progress"}

    ladder_meta = store.load_rollout_ladder()
    ladder = LadderState.from_rollout(routing_state, ladder_meta)

    window = store.recent(config.DRIFT_WINDOW_ROWS)
    champ_rows = [r for r in window if r.served_by == "champion"]
    chal_rows = [r for r in window if r.served_by == "challenger"]
    verdict = canary_verdict(
        [r.prediction for r in champ_rows],
        [r.prediction for r in chal_rows],
        champion_recall=_recall(champ_rows),
        challenger_recall=_recall(chal_rows),
    )

    ladder.history.append(
        {
            "event": "step_evaluated",
            "step_index": ladder.step_index,
            "percent": ladder.percent,
            "verdict": verdict.to_dict(),
            "ts": time.time(),
        }
    )

    if verdict.action == "rollback":
        logger.error("rolling back: %s", "; ".join(verdict.reasons))
        rollback()
        ladder.status = "rolled_back"
        routing_state.mode = "off"
        routing_state.canary_percent = 0.0
        store.save_rollout_state(routing_state.as_dict())
        store.save_rollout_ladder(ladder.to_dict())
        get_rollout_cache().invalidate()
        logger.error("canary rolled back: %s", verdict.reasons)
        return {"action": "rollback", "reasons": verdict.reasons, "metrics": verdict.metrics}

    if verdict.action == "hold":
        store.save_rollout_ladder(ladder.to_dict())
        return {"action": "hold", "reasons": verdict.reasons, "metrics": verdict.metrics}

    steps = config.CANARY_STEPS
    if ladder.step_index + 1 >= len(steps):
        # 100% served by the challenger without regression -> make it champion.
        # ``promote`` moves champion -> previous_champion before setting the new
        # one, so a subsequent rollback() is still a single alias flip.
        promote(version=ladder.canary_version)
        ladder.status = "promoted"
        ladder.step_index = len(steps) - 1
        routing_state.mode = "off"
        routing_state.canary_percent = 100.0
        routing_state.champion_version = ladder.canary_version
        store.save_rollout_state(routing_state.as_dict())
        store.save_rollout_ladder(ladder.to_dict())
        get_rollout_cache().invalidate()
        return {"action": "promote", "version": ladder.canary_version, "metrics": verdict.metrics}

    ladder.step_index += 1
    routing_state.canary_percent = ladder.percent
    store.save_rollout_state(routing_state.as_dict())
    store.save_rollout_ladder(ladder.to_dict())
    get_rollout_cache().invalidate()
    logger.info("canary advanced to %s%%", ladder.percent)
    return {
        "action": "advance",
        "step_index": ladder.step_index,
        "percent": ladder.percent,
        "metrics": verdict.metrics,
    }


# --------------------------------------------------------------------------
# Full loop
# --------------------------------------------------------------------------


def _training_frame(store: Any) -> pd.DataFrame:
    """Bootstrap data plus every labelled production row.

    Supervised retraining needs ``actual``, so unlabelled traffic is skipped; that
    is the reason the feedback endpoint exists.
    """
    from src.train_flow import load_dataset

    base = load_dataset()
    labelled = store.labelled(config.DRIFT_WINDOW_ROWS)
    if not labelled:
        logger.warning("no labelled production rows; retraining on bootstrap data only")
        return base

    extra = pd.DataFrame([r.features for r in labelled])
    extra[TARGET] = [r.actual for r in labelled]
    combined = pd.concat([base[[*FEATURES, TARGET]], extra[[*FEATURES, TARGET]]], ignore_index=True)
    logger.info(
        "training frame: %d bootstrap + %d production = %d rows",
        len(base),
        len(extra),
        len(combined),
    )
    return combined


def run_retrain_and_rollout(*, force: bool = False) -> dict[str, Any]:
    """Run drift -> retrain -> gate -> shadow -> canary in one call.

    Args:
        force: skip the cooldown guard (used by CD and by the demo script).

    Returns:
        Machine-readable summary with a ``stages`` list so the demo can print it.
    """
    from src.evaluate import GatePolicy, compare_models, evaluate
    from src.monitoring.decision import run_monitoring_cycle
    from src.monitoring.store import make_store
    from src.registry import get_alias_versions
    from src.train_flow import train

    store = make_store()
    stages: list[dict[str, Any]] = []

    # 1. Drift verdict.
    decision = run_monitoring_cycle()
    stages.append({"stage": "monitor", "detail": decision.as_dict()})
    if not decision.trigger and not force:
        return {"status": "skipped", "reason": decision.reason, "stages": stages}

    # 2. Guards (cooldown + daily cap) — only for automatically triggered runs.
    if not force:
        last = store.last_retrain_ts()
        if last and time.time() - last < config.RETRAIN_COOLDOWN_HOURS * 3600:
            return {
                "status": "skipped",
                "reason": f"cooldown active ({config.RETRAIN_COOLDOWN_HOURS}h)",
                "stages": stages,
            }
        if store.retrains_today() >= config.MAX_RETRAINS_PER_DAY:
            return {
                "status": "skipped",
                "reason": f"daily cap reached ({config.MAX_RETRAINS_PER_DAY})",
                "stages": stages,
            }

    # 3. Train a challenger on bootstrap data *plus* labelled production rows.
    #    Training on the bootstrap file alone would reproduce the champion
    #    exactly (same rows, same seed) and the retrain would be a no-op.
    result = train(register=True, set_champion=False, frame=_training_frame(store))
    stages.append(
        {"stage": "train", "detail": {"version": result.version, "metrics": result.metrics}}
    )

    # 4. Quality gate on the fixed holdout.
    aliases = get_alias_versions()
    champion_version = aliases.get(config.CHAMPION_ALIAS)
    if not champion_version:
        return {"status": "error", "reason": "no champion registered", "stages": stages}

    import mlflow.pyfunc

    champion = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")
    challenger = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHALLENGER_ALIAS}")
    holdout = result.holdout
    champion_metrics = evaluate(champion, holdout[FEATURES], holdout[TARGET])
    challenger_metrics = evaluate(challenger, holdout[FEATURES], holdout[TARGET])

    policy = GatePolicy(
        max_roc_auc_drop=config.GATE_MAX_ROC_AUC_DROP,
        min_recall_gain=config.GATE_MIN_RECALL_GAIN,
    )
    gate = compare_models(champion_metrics, challenger_metrics, policy)
    stages.append({"stage": "gate", "detail": {"passed": gate.passed, "reasons": gate.reasons}})
    store.record_retrain_event(
        trigger=decision.signals.get("trigger_cause", "forced") if decision.trigger else "forced",
        passed=gate.passed,
        reason="; ".join(gate.reasons),
    )

    if not gate.passed:
        logger.warning("gate failed; champion unchanged: %s", gate.reasons)
        return {
            "status": "gate_failed",
            "reasons": gate.reasons,
            "challenger_version": result.version,
            "stages": stages,
        }

    # 5. Shadow on recent traffic.
    recent = store.recent(config.DRIFT_WINDOW_ROWS)
    shadow_detail: dict[str, Any] = {"skipped": True, "reason": "no logged traffic"}
    if recent:
        frame = pd.DataFrame([r.features for r in recent])
        shadow = evaluate_shadow(champion, challenger, frame[FEATURES])
        shadow_detail = shadow.to_dict()
        stages.append({"stage": "shadow", "detail": shadow_detail})
        if not shadow.ready:
            return {
                "status": "shadow_rejected",
                "reasons": shadow.reasons,
                "challenger_version": result.version,
                "stages": stages,
            }

    # 6. Open the canary at the first step; live traffic then feeds advance_canary().
    routing_state = RolloutState(
        mode="canary",
        canary_percent=float(config.CANARY_STEPS[0]),
        challenger_version=result.version,
        champion_version=champion_version,
        updated_ts=time.time(),
    )
    ladder = LadderState(
        status="canary",
        step_index=0,
        canary_version=result.version,
        champion_version=champion_version,
        started_at=time.time(),
        history=[{"event": "canary_started", "percent": config.CANARY_STEPS[0], "ts": time.time()}],
    )
    store.save_rollout_state(routing_state.as_dict())
    store.save_rollout_ladder(ladder.to_dict())
    from api.deps import get_rollout_cache

    get_rollout_cache().invalidate()
    stages.append({"stage": "canary_started", "detail": ladder.to_dict()})

    return {
        "status": "canary",
        "challenger_version": result.version,
        "champion_version": champion_version,
        "shadow": shadow_detail,
        "stages": stages,
    }

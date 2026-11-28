"""Shadow evaluation and the canary ladder decision (pure functions)."""

from __future__ import annotations

import pytest

from src.orchestration import ShadowResult, canary_verdict, evaluate_shadow


class ConstantModel:
    """Test double: predicts a fixed probability, no sklearn needed."""

    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, frame):
        n = len(frame)
        return [[1 - self.probability, self.probability] for _ in range(n)]

    def predict(self, frame):
        return [int(self.probability >= 0.5)] * len(frame)


class FlippedModel(ConstantModel):
    """Disagrees by scoring 1 - p."""

    def __init__(self, probability: float) -> None:
        super().__init__(1 - probability)


def _frame(n: int):
    import pandas as pd

    return pd.DataFrame({"Age": range(n)})


# --------------------------------------------------------------------------
# Shadow
# --------------------------------------------------------------------------


def test_shadow_identical_models_agree_fully():
    model = ConstantModel(0.7)
    result = evaluate_shadow(model, ConstantModel(0.7), _frame(100), min_requests=50)

    assert isinstance(result, ShadowResult)
    assert result.n_requests == 100
    assert result.agreement_rate == 1.0
    assert result.mean_abs_delta == 0.0
    assert result.ready is True
    assert result.reasons == []


def test_shadow_rejects_when_too_few_requests():
    """One happy row is not evidence; the gate waits for a real sample."""
    result = evaluate_shadow(ConstantModel(0.7), ConstantModel(0.7), _frame(10), min_requests=50)

    assert result.ready is False
    assert any("shadow requests" in r for r in result.reasons)


def test_shadow_rejects_disagreement():
    result = evaluate_shadow(
        ConstantModel(0.9), ConstantModel(0.1), _frame(100), min_requests=50, min_agreement=0.8
    )

    assert result.ready is False
    assert result.agreement_rate == 0.0
    assert any("agreement" in r for r in result.reasons)


def test_shadow_accepts_moderate_disagreement():
    """A retrain is *supposed* to change some predictions."""

    class MostlySame(ConstantModel):
        def predict_proba(self, frame):
            out = []
            for i in range(len(frame)):
                p = 0.9 if i % 10 else 0.1  # 10% disagree
                out.append([1 - p, p])
            return out

    result = evaluate_shadow(
        ConstantModel(0.9), MostlySame(0.9), _frame(100), min_requests=50, min_agreement=0.8
    )

    assert result.agreement_rate == pytest.approx(0.9)
    assert result.ready is True


def test_shadow_flags_a_probability_scale_bug():
    """The ADR-001 defect looked like this: probabilities collapsed to 0."""
    result = evaluate_shadow(
        ConstantModel(0.5), ConstantModel(0.05), _frame(100), min_requests=50, min_agreement=0.0
    )

    assert result.ready is False
    assert any("scoring bug" in r for r in result.reasons)


def test_shadow_empty_frame_is_not_ready():
    result = evaluate_shadow(ConstantModel(0.5), ConstantModel(0.5), _frame(0))

    assert result.ready is False
    assert result.n_requests == 0


# --------------------------------------------------------------------------
# Canary ladder
# --------------------------------------------------------------------------


def test_canary_holds_without_challenger_traffic():
    verdict = canary_verdict([1, 0, 1], [])

    assert verdict.action == "hold"
    assert verdict.metrics["challenger_samples"] == 0


def test_canary_holds_below_minimum_sample():
    verdict = canary_verdict([1] * 30, [1] * 5)

    assert verdict.action == "hold"
    assert any("need" in r for r in verdict.reasons)


def test_canary_advances_when_healthy():
    # 40 rows, 90% agreement: enough traffic, tolerable disagreement.
    verdict = canary_verdict([1] * 36 + [0] * 4, [1] * 36 + [1] * 4)

    assert verdict.action == "advance"
    assert verdict.reasons == []
    assert verdict.metrics["challenger_samples"] == 40
    assert verdict.metrics["agreement_rate"] == pytest.approx(0.9)


def test_canary_holds_on_disagreement_rather_than_rolling_back():
    """Disagreement is not harm: a good retrain is supposed to change scores.

    Rolling back here would revert every genuinely improved model, so the ladder
    stops and asks a human instead.
    """
    verdict = canary_verdict([1, 0, 1, 1] * 10, [1, 0, 1, 0] * 10)

    assert verdict.action == "hold"
    assert verdict.metrics["agreement_rate"] == pytest.approx(0.75)
    assert any("review" in r for r in verdict.reasons)


def test_canary_rolls_back_on_challenger_errors():
    """Errors are the one thing that cannot be explained away."""
    verdict = canary_verdict([1] * 100, [1] * 100, challenger_errors=20, max_error_rate=0.05)

    assert verdict.action == "rollback"
    assert any("error rate" in r for r in verdict.reasons)


def test_canary_holds_when_only_the_champion_is_failing():
    verdict = canary_verdict([1] * 100, [1] * 100, champion_errors=20, max_error_rate=0.05)

    assert verdict.action == "hold"
    assert any("champion" in r for r in verdict.reasons)


def test_canary_rolls_back_when_measured_recall_falls():
    """The one quality signal that justifies an automatic rollback."""
    verdict = canary_verdict(
        [1] * 100,
        [1] * 100,
        champion_recall=0.55,
        challenger_recall=0.20,
        max_recall_drop=0.05,
    )

    assert verdict.action == "rollback"
    assert verdict.metrics["recall_drop"] == pytest.approx(0.35)
    assert any("recall" in r for r in verdict.reasons)


def test_canary_advances_when_recall_improves():
    verdict = canary_verdict([1] * 100, [1] * 100, champion_recall=0.30, challenger_recall=0.62)

    assert verdict.action == "advance"
    assert verdict.metrics["recall_drop"] == pytest.approx(-0.32)


def test_canary_advances_with_high_agreement():
    verdict = canary_verdict([1] * 95 + [0] * 5, [1] * 95 + [1] * 5, min_agreement=0.8)

    assert verdict.action == "advance"
    assert verdict.metrics["agreement_rate"] == pytest.approx(0.95)


def test_canary_error_rate_is_measured_not_guessed():
    verdict = canary_verdict([1] * 40, [1] * 40, challenger_errors=2, max_error_rate=0.05)

    assert verdict.metrics["challenger_error_rate"] == pytest.approx(0.05)
    assert verdict.action == "advance"  # exactly at the limit, not above it

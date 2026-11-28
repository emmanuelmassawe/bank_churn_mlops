"""Shadow evaluation and the canary ladder decision (pure functions)."""

from __future__ import annotations

from typing import ClassVar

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


# --------------------------------------------------------------------------
# advance_canary and the full loop
# --------------------------------------------------------------------------


class _FakeStore:
    def __init__(self, rows=None, rollout=None, ladder=None):
        import time

        self.rows = rows or []
        self._rollout = rollout or {
            "mode": "canary",
            "canary_percent": 5.0,
            "challenger_version": "6",
            "champion_version": "1",
            "updated_ts": time.time(),
        }
        self._ladder = ladder or {"status": "canary", "step_index": 0, "history": []}
        self.retrain_events: list[tuple] = []

    def recent(self, limit=5000):
        return self.rows[:limit]

    def labelled(self, limit=5000):
        return [r for r in self.rows if r.actual is not None][:limit]

    def load_rollout_state(self):
        return dict(self._rollout)

    def save_rollout_state(self, state):
        self._rollout.update(state)
        self._rollout["mode"] = state.get("mode", self._rollout["mode"])

    def load_rollout_ladder(self):
        return dict(self._ladder)

    def save_rollout_ladder(self, ladder):
        self._ladder = dict(ladder)

    def record_retrain_event(self, trigger, passed, reason):
        self.retrain_events.append((trigger, passed, reason))

    def last_retrain_ts(self):
        return None

    def retrains_today(self):
        return 0


def _row(served_by, prediction, actual, ts=0.0):
    from src.monitoring.store import PredictionRecord
    from src.schema import FEATURES

    return PredictionRecord(
        request_id=f"{served_by}-{prediction}-{actual}-{ts}",
        ts=ts,
        served_by=served_by,
        features=dict.fromkeys(FEATURES, 1.0),
        prediction=prediction,
        churn_probability=0.5,
        actual=actual,
    )


@pytest.fixture
def patched(monkeypatch):
    """Wire advance_canary to a fake store and record registry calls."""
    import src.monitoring.store as store_module
    import src.orchestration as orch
    import src.registry as registry

    calls: dict[str, list] = {"promote": [], "rollback": []}
    holder: dict[str, _FakeStore] = {}

    def install(store):
        holder["store"] = store
        monkeypatch.setattr(store_module, "make_store", lambda *a, **k: store)
        monkeypatch.setattr(orch, "_recall", orch._recall)
        monkeypatch.setattr(registry, "promote", lambda **kw: calls["promote"].append(kw))
        monkeypatch.setattr(registry, "rollback", lambda **kw: calls["rollback"].append(kw))
        import api.deps as deps

        class _Cache:
            def invalidate(self):
                pass

        monkeypatch.setattr(deps, "get_rollout_cache", lambda: _Cache())
        return calls

    return install


def test_recall_ignores_unlabelled_rows():
    from src.orchestration import _recall

    rows = [_row("champion", 1, 1), _row("champion", 0, 1), _row("champion", 0, None)]
    assert _recall(rows) == pytest.approx(0.5)


def test_recall_is_none_without_positives():
    from src.orchestration import _recall

    assert _recall([_row("champion", 0, 0)]) is None
    assert _recall([]) is None


def test_advance_is_a_noop_when_no_canary_is_running(patched):
    from src.orchestration import advance_canary

    store = _FakeStore(rollout={"mode": "off", "canary_percent": 0.0})
    patched(store)

    assert advance_canary()["action"] == "noop"


def test_advance_steps_the_ladder_and_updates_routing(patched):
    from src.orchestration import advance_canary

    # 60 healthy labelled rows on both sides, full agreement.
    rows = [_row("champion", 1, 1, i) for i in range(60)]
    rows += [_row("challenger", 1, 1, i) for i in range(60)]
    store = _FakeStore(rows=rows)
    patched(store)

    result = advance_canary()

    assert result["action"] == "advance"
    assert result["percent"] == 25.0
    assert store._rollout["canary_percent"] == 25.0
    assert store._ladder["step_index"] == 1


def test_advance_promotes_at_the_top_of_the_ladder(patched):
    from src.orchestration import advance_canary

    rows = [_row("champion", 1, 1, i) for i in range(60)]
    rows += [_row("challenger", 1, 1, i) for i in range(60)]
    ladder = {"status": "canary", "step_index": 3, "history": []}
    store = _FakeStore(rows=rows, ladder=ladder)
    calls = patched(store)

    result = advance_canary()

    assert result["action"] == "promote"
    assert calls["promote"] == [{"version": "6"}]
    assert store._rollout["mode"] == "off"
    assert store._ladder["status"] == "promoted"


def test_advance_rolls_back_and_disables_routing_on_harm(patched):
    from src.orchestration import advance_canary

    rows = [_row("champion", 1, 1, i) for i in range(100)]  # recall 1.0
    rows += [_row("challenger", 0, 1, i) for i in range(100)]  # recall 0.0
    store = _FakeStore(rows=rows)
    calls = patched(store)

    result = advance_canary()

    assert result["action"] == "rollback"
    assert calls["rollback"], "rollback() must be called on proven harm"
    assert store._rollout["mode"] == "off"
    assert store._rollout["canary_percent"] == 0.0
    assert store._ladder["status"] == "rolled_back"


def test_advance_holds_without_challenger_traffic(patched):
    from src.orchestration import advance_canary

    store = _FakeStore(rows=[_row("champion", 1, 1, i) for i in range(60)])
    calls = patched(store)

    result = advance_canary()

    assert result["action"] == "hold"
    assert not calls["promote"]
    assert not calls["rollback"]


def test_advance_records_history_so_a_ladder_is_auditable(patched):
    from src.orchestration import advance_canary

    rows = [_row("champion", 1, 1, i) for i in range(60)]
    rows += [_row("challenger", 1, 1, i) for i in range(60)]
    store = _FakeStore(rows=rows)
    patched(store)

    advance_canary()

    events = [h["event"] for h in store._ladder["history"]]
    assert "step_evaluated" in events


def test_final_decision_recorded_for_every_verdict(patched):
    """A verdict that is not persisted cannot be investigated afterwards."""
    from src.orchestration import advance_canary

    rows = [_row("champion", 1, 1, i) for i in range(100)]
    rows += [_row("challenger", 0, 1, i) for i in range(100)]
    store = _FakeStore(rows=rows)
    patched(store)

    advance_canary()

    verdict = store._ladder["history"][-1]["verdict"]
    assert verdict["action"] == "rollback"
    assert verdict["metrics"]["recall_drop"] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# run_retrain_and_rollout — the whole loop, with fakes for the expensive parts
# --------------------------------------------------------------------------


class _Gate:
    def __init__(self, passed: bool) -> None:
        self.passed = passed
        self.reasons = ["all guardrails satisfied"] if passed else ["ROC-AUC dropped"]


def _bootstrap_frame():
    import pandas as pd

    from src.schema import FEATURES, TARGET

    row = dict.fromkeys(FEATURES, 1.0)
    return pd.DataFrame([row, row], columns=[*FEATURES, TARGET]).assign(**{TARGET: [0, 1]})


def _decision(trigger: bool, reason: str = "no actionable drift detected"):
    from src.monitoring.decision import Decision

    return Decision(trigger=trigger, reason=reason, severity="high" if trigger else "none")


@pytest.fixture
def loop(monkeypatch):
    """Fake every I/O boundary in run_retrain_and_rollout."""
    import src.monitoring.decision as decision
    import src.monitoring.store as store_module
    import src.orchestration as orch
    import src.train_flow as train_flow

    state: dict = {"gate_passed": True, "trigger": True, "shadow_ready": True}

    class _Model:
        def predict_proba(self, frame):
            return [[0.5, 0.5] for _ in range(len(frame))]

        def get_raw_model(self):
            return self

    class _Result:
        version = "7"
        metrics: ClassVar[dict] = {"roc_auc": 0.71, "recall": 0.40}
        holdout = _bootstrap_frame()

    # A full loop starts with no canary running, like a fresh deployment.
    store = _FakeStore(
        rows=[_row("champion", 1, 1, i) for i in range(60)],
        rollout={
            "mode": "off",
            "canary_percent": 0.0,
            "challenger_version": None,
            "champion_version": "1",
            "updated_ts": 0.0,
        },
    )
    monkeypatch.setattr(store_module, "make_store", lambda *a, **k: store)
    monkeypatch.setattr(orch, "run_retrain_and_rollout", orch.run_retrain_and_rollout)
    monkeypatch.setattr(decision, "run_monitoring_cycle", lambda **k: _decision(state["trigger"]))
    monkeypatch.setattr(train_flow, "train", lambda **k: _Result())
    # The loop builds its training frame from the bootstrap dataset plus labelled
    # rows; both must be fakes or the test would need the real CSV.
    monkeypatch.setattr(train_flow, "load_dataset", lambda *a, **k: _bootstrap_frame())
    monkeypatch.setattr("src.evaluate.compare_models", lambda *a, **k: _Gate(state["gate_passed"]))
    monkeypatch.setattr("src.evaluate.evaluate", lambda *a, **k: {"roc_auc": 0.71, "recall": 0.4})
    monkeypatch.setattr(
        "src.registry.get_alias_versions", lambda: {"champion": "1", "challenger": "7"}
    )
    monkeypatch.setattr(
        orch,
        "evaluate_shadow",
        lambda *a, **k: ShadowResult(
            60,
            0.9,
            0.5,
            0.52,
            0.1,
            state["shadow_ready"],
            [] if state["shadow_ready"] else ["agreement 10% below 80%"],
        ),
    )

    import mlflow.pyfunc

    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: _Model())

    class _Cache:
        def invalidate(self):
            pass

    import api.deps as deps

    monkeypatch.setattr(deps, "get_rollout_cache", lambda: _Cache())
    return state, store


def test_loop_skips_when_there_is_no_drift(loop):
    from src.orchestration import run_retrain_and_rollout

    state, _ = loop
    state["trigger"] = False

    result = run_retrain_and_rollout()

    assert result["status"] == "skipped"
    assert [s["stage"] for s in result["stages"]] == ["monitor"]


def test_loop_force_runs_without_a_drift_signal(loop):
    from src.orchestration import run_retrain_and_rollout

    state, _ = loop
    state["trigger"] = False

    result = run_retrain_and_rollout(force=True)

    assert result["status"] == "canary"


def test_loop_stops_at_the_gate_and_leaves_the_champion_alone(loop):
    from src.orchestration import run_retrain_and_rollout

    state, store = loop
    state["gate_passed"] = False

    result = run_retrain_and_rollout(force=True)

    assert result["status"] == "gate_failed"
    assert result["reasons"] == ["ROC-AUC dropped"]
    assert store._rollout.get("mode", "off") == "off"
    # The failure must be recorded, or nothing can be investigated later.
    assert store.retrain_events and store.retrain_events[0][1] is False


def test_loop_stops_at_shadow_when_the_challenger_is_not_understood(loop):
    from src.orchestration import run_retrain_and_rollout

    state, store = loop
    state["shadow_ready"] = False

    result = run_retrain_and_rollout(force=True)

    assert result["status"] == "shadow_rejected"
    assert store._rollout.get("mode", "off") == "off"


def test_loop_opens_the_canary_at_the_first_step(loop):
    from src.orchestration import run_retrain_and_rollout

    _, store = loop

    result = run_retrain_and_rollout(force=True)

    assert result["status"] == "canary"
    assert result["challenger_version"] == "7"
    assert store._rollout["mode"] == "canary"
    assert store._rollout["canary_percent"] == 5.0
    assert store._ladder["step_index"] == 0
    assert store.retrain_events and store.retrain_events[0][1] is True


def test_loop_stages_are_in_order(loop):
    """The demo and the CI summary both render these in sequence."""
    from src.orchestration import run_retrain_and_rollout

    result = run_retrain_and_rollout(force=True)

    stages = [s["stage"] for s in result["stages"]]
    assert stages == ["monitor", "train", "gate", "shadow", "canary_started"]


def test_loop_errors_without_a_champion(monkeypatch, loop):
    from src.orchestration import run_retrain_and_rollout

    monkeypatch.setattr("src.registry.get_alias_versions", lambda: {})

    result = run_retrain_and_rollout(force=True)

    assert result["status"] == "error"
    assert "champion" in result["reason"]

# Architecture Decision Records

Each ADR lists the options considered, the measurement or constraint that
decided it, the decision, and the consequence. Written as they were made.

---

## ADR-001 — Predict on the wrapped sklearn estimator, not the PyFuncModel

**Context.** `mlflow.pyfunc.load_model()` returns a `PyFuncModel` that exposes
only `predict()` — hard class labels. The API contract needs a probability, and
the drift monitor compares probability distributions.

**Options.** (a) Use `PyFuncModel.predict()` and call the output a probability;
(b) unwrap with `get_raw_model()` and call `predict_proba()`.

**Measurement.** With option (a) a live `/v1/predict` returned
`"probability": 0.0` for every row. Unwrapping gave a real distribution:
mean 0.350, max 0.874 over the 7,000-row reference set.

**Decision.** Option (b), centralised in `api/inference._raw_estimator()` and
mirrored in `src/monitoring/decision._raw()` and `scripts/simulate_drift._raw()`.

**Consequence.** Probabilities are real, so prediction drift and canary
comparison work. Every `predict_proba` call site must go through a `_raw()`
helper — a test covers this.

---

## ADR-002 — PSI/Jensen-Shannon instead of K-S/chi-square for drift

**Context.** Evidently's default `DataDriftPreset` uses p-value tests (K-S for
numeric, chi-square/Z for categorical).

**Options.** (a) Keep p-value tests at α = 0.05; (b) use effect-size measures:
PSI for numeric, Jensen-Shannon for categorical.

**Measurement.** On genuinely undrifted data (reference 7,000 rows, "none" window
800 rows), option (a) flagged **4 of 9 columns** (share 0.44) — a false positive
on the `--mode none` demo. The p-value shrinks with sample size, so it measures
"is there any difference", not "is the difference big enough to matter".
Switching to PSI/JS on the same data gave **share 0.00**; on the deliberately
drifted window it gave the 4 expected columns (share 0.44).

**Decision.** `DataDriftPreset(num_method="psi", cat_method="jensenshannon")`,
with threshold 0.1 read from the snapshot rather than assumed.

**Consequence.** No false alarms at the documented window size. Documented limit:
tiny but structural shifts stay undetected, which is the intended trade-off for
a retrain trigger.

---

## ADR-003 — Trigger on drift *share*, not "any column drifted"

**Context.** With 13 features, testing each independently at α = 0.05 gives a
~48% chance of at least one false positive per evaluation.

**Decision.** `DRIFT_SHARE_THRESHOLD = 0.3` — at least 30% of columns must drift.
`MIN_WINDOW_SIZE = 500` skips undersized windows entirely.

**Consequence.** Stable at the cost of sensitivity to single-feature drift.
Both values are env-configurable.

---

## ADR-004 — Async prediction logging with drop-on-overflow

**Context.** Every prediction must be logged for monitoring, but a slow disk or
locked SQLite file must not become a serving outage.

**Options.** (a) Synchronous insert per request; (b) bounded in-memory queue plus
a background batch writer.

**Measurement.** With (b), `/metrics` showed `churn_log_queue_depth 103` while
the API kept answering at ~2.3 ms — the write never sat on the hot path. A
saturated queue returns from `log()` in **< 50 ms in the worst case** and is
covered by `test_logger_drops_instead_of_blocking_when_full`.

**Decision.** Option (b). Overflow increments `dropped_logs_total`; the queue is
flushed on SIGTERM/lifespan shutdown.

**Consequence.** Under extreme load some telemetry is lost — deliberately, and
counted. Losing monitoring data is better than failing a customer request.

---

## ADR-005 — SQLite by default, Postgres when `DATABASE_URL` is set

**Context.** The demo must run with no cloud account; production needs
concurrency.

**Decision.** `make_store()` returns a SQLite adapter (WAL mode) unless
`DATABASE_URL` starts with `postgres`, in which case the Postgres adapter is used
behind the same `PredictionStore` Protocol.

**Consequence.** One interface, two adapters, no code change at the call site.
SQLite is single-writer: fine for a demo and for one replica, not for many.

---

## ADR-006 — Application-level router is primary, K8s canary is an alternative

**Context.** A canary needs traffic splitting. NGINX Ingress / Argo Rollouts can
do it, but only on Kubernetes.

**Decision.** `api/routing.py` implements shadow and canary in the app, driven by
sticky SHA-256 buckets and a TTL-cached state row. K8s-level canary is documented
as an alternative for a real cluster.

**Consequence.** The full demo runs on docker-compose or a laptop. The trade-off:
hash bucketing is statistically accurate (5/25/50% verified within 1% over 20,000
ids) but not as precise as an ingress controller for very small percentages.

---

## ADR-007 — Aliases, not stages, and a fixed holdout

**Context.** MLflow 3.x deprecates stages. Comparing retrains needs a stable
evaluation set.

**Decision.** `@champion` / `@challenger` / `@previous_champion` aliases are the
single source of truth. The holdout split is persisted to
`data/monitoring/holdout.parquet` and reused by every retrain.

**Measurement.** `test_holdout_is_fixed_between_runs` asserts the persisted
holdout is identical across runs.

**Consequence.** Promotion is one alias flip; rollback is another. Without a
fixed holdout, gate decisions would compare models on different rows and mean
nothing.

---

## ADR-008 — Cooldown and daily cap on retraining

**Context.** An unfixed drift signal fires on every monitoring tick.

**Decision.** A retrain is suppressed if the last one was < 24 h ago or if
`MAX_RETRAINS_PER_DAY` has been reached. Both are checked in the pure
`should_retrain()` function, after the signal is evaluated (so the reason still
records what was detected).

**Consequence.** A persistent drift costs at most N retrains per day. Tests cover
the cooldown, its expiry, the cap, and the boundary.

---

## ADR-009 — Never `predict_proba` on an imblearn pipeline at eval time

**Context.** SMOTE must resample training data only.

**Decision.** SMOTE lives inside the `imblearn.Pipeline`, so `predict` is
resampling-free by construction. Evaluation always calls the fitted pipeline on
untouched data, and gates use PR-AUC/recall rather than accuracy.

**Consequence.** No evaluation-time leakage. Class imbalance is handled at
training and measured with the right metrics.

---

## ADR-010 — `Complain` stays dropped

**Context.** `Complain` is almost co-linear with `Exited`.

**Measurement.** In the generated fixture, `P(churn | Complain = 1) = 0.87`.

**Decision.** It stays in `COLUMNS_TO_DROP`, with a regression test asserting it
is never a feature.

**Consequence.** Reported metrics reflect the real predictive signal instead of a
leaked label.

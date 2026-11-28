# Runbook

Operational procedures, written for 3 a.m. Each section says what you will see,
what it means, and what to do — in that order.

Quick links: [health](#1-is-it-alive) · [drift alert](#2-drift-alert) ·
[gate failed](#3-gate-failed) · [canary stuck](#4-canary-is-stuck) ·
[rollback](#5-roll-back-now) · [no model](#6-api-has-no-model) ·
[high latency](#7-latency-is-high) · [disk full](#8-prediction-log-is-growing)

---

## 0. First, get oriented

```bash
kubectl -n churn get pods,svc,cronjobs
kubectl -n churn logs deploy/churn-api --tail=100
python -m src.cli model-info          # who is champion, who is challenger
curl -s localhost:8000/v1/admin/rollout -H "authorization: Bearer $ADMIN_TOKEN"
```

The last two answer 80% of "why is it behaving like that" questions.

---

## 1. Is it alive?

| endpoint | meaning | probe uses it |
|---|---|---|
| `/healthz` | process is up. Always 200 if the process answers. | liveness, startup |
| `/readyz` | **a model is loaded** and predictions can be served. | readiness |
| `/metrics` | counters, including log-queue depth and drops | Prometheus |

`/healthz` 200 + `/readyz` 503 means the pod is running but has no usable model.
That is the intended state after a registry outage: the container is not
restarted in a loop, it is kept out of the load balancer. Go to
[§6](#6-api-has-no-model).

---

## 2. Drift alert

You will see it as a non-zero exit (10) from `python -m src.cli monitor`, a
CronJob in `Error`, or a GitHub Actions CT run reporting `status: canary`.

```bash
python -m src.cli monitor            # prints the full decision JSON
```

`trigger: false` with a `reason` mentioning **cooldown** or **daily cap** is not a
fault — it is ADR-008 doing its job. The drift is real and already handled.

`trigger: true` gives you a severity and a cause:

| reason | means | what to do |
|---|---|---|
| `data drift: share N >= 0.3` | inputs moved | let the retrain run; check `data_drift_columns` for plausibility |
| `prediction drift: PSI ...` | scores moved but inputs did not | retrain will not help much — suspect a feature-pipeline change |
| `concept drift: live performance dropped` | the label relationship changed | **highest priority**; retrain is required, and check the feedback system is honest |

**Before believing a concept-drift alert**, confirm labels are arriving and are
sane:

```bash
sqlite3 /data/monitoring/predictions.db "select count(*) from predictions where actual is not null"
```

A sudden drop in labelled volume makes recall noisy; a *rise* in churn rate in the
feedback stream usually means the labelling job broke, not that the world changed.

---

## 3. Gate failed

```
status: gate_failed
reasons: ["ROC-AUC dropped 0.021 (max 0.005)"]
```

This is the gate doing its job. **The champion is unchanged; nothing is broken**
except that the new model is not better. Actions, in order:

1. Read the reasons. A recall gain with an ROC-AUC loss usually means the
   challenger traded ranking quality for a threshold shift.
2. Compare the runs in MLflow (`holdout_roc_auc`, `val_recall`, `data_source`).
3. If the challenger trained on `bootstrap+production`, check the production rows
   for label noise — a bad labelling batch poisons a retrain.
4. Do **not** lower `GATE_MAX_ROC_AUC_DROP` to make it pass. If the policy is
   genuinely wrong, change it in a commit with a measurement that justifies it.

---

## 4. Canary is stuck

`python -m src.cli canary-advance` returning `action: hold`:

| reason | meaning | action |
|---|---|---|
| `only N shadow requests, need 50` | not enough traffic | wait, or drive traffic (a 5% step on low traffic collects nothing) |
| `N challenger samples, need 20` | likewise | wait |
| `agreement 61.0% below 80%` | challenger behaves very differently | inspect both models on the same rows — **do not** roll back reflexively |
| `champion error rate ... elevated` | the *champion* is failing | fix the champion; this is not a canary verdict |

A hold is deliberately not a rollback: a retrain is supposed to change
predictions, so disagreement alone proves nothing. If the hold is blocking you and
you have verified the challenger, promote manually:

```bash
python -m src.cli promote --version <N>
```

---

## 5. Roll back now

One alias flip; no redeploy, no rebuild.

```bash
python -m src.cli rollback
python -m src.cli model-info         # champion should now be the previous version
```

`rollback()` is **idempotent** — running it twice will not flip forward again.
It is also what the canary calls automatically when it proves harm.

If the API does not pick it up within `ROLLOUT_STATE_TTL_SECONDS` (default 5 s):

```bash
curl -X POST localhost:8000/v1/admin/reload -H "authorization: Bearer $ADMIN_TOKEN"
```

To roll back the *deployment* (not the model):

```bash
kubectl -n churn rollout undo deployment/churn-api
kubectl -n churn rollout status deployment/churn-api
```

---

## 6. API has no model

`/readyz` returns 503. Check what it says — the error is deliberately specific:

```bash
curl -s localhost:8000/readyz | jq
kubectl -n churn logs deploy/churn-api | grep -i "load\|registry" | tail -20
```

| log line | cause | fix |
|---|---|---|
| `no champion registered` | empty registry | `python -m src.cli train --bootstrap` |
| `Failed to connect to tracking server` | `MLFLOW_TRACKING_URI` wrong or unreachable | check the Secret and the network policy |
| `401 Unauthorized` | bad `MLFLOW_TRACKING_USERNAME`/`PASSWORD` | rotate the Secret |
| `No such artifact` | the registry row survived but the artifact store did not | re-register from a run |

The pod stays up and unhealthy on purpose. Fixing the registry does not need a
restart — `POST /v1/admin/reload` re-reads it.

---

## 7. Latency is high

Confirm the scale first:

```bash
python scripts/load_test.py --url http://localhost:8000 --requests 500 --concurrency 8
```

Baseline on 2 vCPU, 2 workers: **p50 ~18 ms at concurrency 1, ~68 ms at
concurrency 8** (`docs/PERFORMANCE.md`). If you are far above that:

1. **Check `n_jobs`.** If predictions were after a retrain and latency jumped
   10×, the challenger was loaded with `n_jobs=-1`. `_tune_for_serving()` should
   prevent it; verify the log line `serving n_jobs=1`.
2. **Check queue depth:** `/metrics` → `churn_log_queue_depth`. A rising queue
   with rising latency means the **disk** is slow, not the model — the writer is
   blocking somewhere it should not (ADR-004).
3. **Check the model itself:** the forest is ~65% of a request. A larger
   `n_estimators` costs proportionally more; that is a training-time decision.
4. **Scale out**, do not scale up: throughput saturates per worker. `kubectl scale
   deploy/churn-api --replicas=4`, or let the HPA do it at 70% CPU.

---

## 8. Prediction log is growing

```bash
du -h /data/monitoring/predictions.db
sqlite3 /data/monitoring/predictions.db "select count(*) from predictions"
```

The table is append-only by design; nothing prunes it. Safe maintenance:

```bash
sqlite3 /data/monitoring/predictions.db <<'SQL'
-- Keep everything labelled (training + drift need it) plus the last 30 days.
DELETE FROM predictions
WHERE actual IS NULL AND ts < strftime('%s','now') - 30*86400;
VACUUM;
SQL
```

Run it off-peak: `VACUUM` takes a write lock. In production, switch to Postgres
via `DATABASE_URL` and let retention be a scheduled `DELETE` — the same Protocol,
no code change.

Check drops first — if `churn_log_dropped_total` is climbing, the queue is
overflowing and you are losing monitoring data:

```bash
curl -s localhost:8000/metrics | grep dropped
```

---

## 9. Routine operations

| task | command |
|---|---|
| serve a prediction by hand | `curl -X POST localhost:8000/v1/predict -H 'content-type: application/json' -d '{"data":[{...}]}'` |
| feed a real outcome back | `curl -X POST localhost:8000/v1/feedback -H 'content-type: application/json' -d '{"request_id":"...","actual":1}'` |
| see the whole loop | `./scripts/e2e_demo.sh` |
| check the demo end to end | `python -m src.cli cycle --force` |
| local cluster | `./scripts/kind-up.sh` / `./scripts/kind-up.sh --delete` |
| cost of a prediction | `python scripts/cost_report.py` |

## 10. Known limits (read before paging anyone)

- **SQLite is single-writer.** Multiple API replicas writing to one SQLite file
  on a shared volume is fine at demo volume and wrong at scale — use Postgres.
- **Canary percentages need traffic.** At 5% on 100 req/min you get ~5 samples a
  minute; the ladder will legitimately hold.
- **The drift threshold is a share, not a per-column test.** One badly shifted
  feature among 13 will not trigger a retrain (that is ADR-003, deliberate).
- **Docker, kubectl and kind are unavailable in the environment this repo was
  built in.** Everything in `k8s/` is statically validated (see
  `tests/unit/test_k8s_manifests.py`) but has never been applied to a real
  cluster here — `docs/VERIFICATION.md` marks those steps `NOT RUN HERE`.

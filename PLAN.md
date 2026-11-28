# PLAN.md — Completing `bank-churn-mlops`

One page. Scope, order, and the evidence required for each phase.
Full instructions live in `AGENT_BRIEF.md`; this is the execution plan.

## Baseline (verified before writing code)

- `pytest` → **12 passed**
- `ruff` → **7 errors** (baseline to burn down)
- No `data/`, no model artifacts, no DVC
- Sandbox: Python 3.11.2, **2 vCPU**, 4 GB RAM, **no docker / kubectl / kind**
- Installed stack verified by import, not memory:
  `mlflow 3.18.0`, `prefect 3.9.5`, `evidently 0.7.23`, `pandas 2.2.3`,
  `numpy 2.1.3`, `scikit-learn 1.9.1`, `imbalanced-learn 0.14.2`

### Version traps found by probing (not assumed)

| Attempt | Result |
|---|---|
| `evidently 0.7.10` + `pandas 3.1.1` | `ImportError: infer_dtype_from_object` |
| `imbalanced-learn 0.14.0` + `sklearn 1.9.1` | `ImportError: _is_pandas_df` |
| `evidently 0.7.23` + `pandas 2.2.3` + `imblearn 0.14.2` | **works** |

Pins in `requirements.txt` are the working set above; every Evidently/Prefect/
MLflow API used is read from the installed package first (`inspect.signature`,
`help`), never from memory.

## Environment constraint and how it is handled

`docker`, `kubectl` and `kind` **are not available** in this sandbox. The brief
says to verify by running, so each phase records exactly what was executed and
what was only authorable:

- **Executed for real:** `pytest`, `ruff`, `uvicorn`, synthetic-data training,
  MLflow registry (sqlite), drift detection on real data, full
  drift → retrain → gate → shadow → canary → promote/rollback cycle, load test
  and cost numbers measured on this 2 vCPU box.
- **Written and statically validated, not executed here:** `Dockerfile`,
  `docker-compose.yml`, `k8s/` manifests` (`kubectl --dry-run` unavailable, so
  YAML is parsed and schema-checked), GitHub workflows.
- `docs/VERIFICATION.md` marks **every** claim as `MEASURED` or `NOT RUN HERE`
  with the command and output. No claim is silently upgraded.

## Phase order

| # | Scope | Key deliverable |
|---|---|---|
| 0 | Hygiene: fill `evaluate.py`, kill dead code, fix `readme.d`, DVC + `download_data.py`, `Makefile`, `pyproject.toml`, pre-commit | clean baseline |
| 1 | Training + Registry: fixed holdout, aliases `champion`/`challenger`, reference dataset artifact, `promote.py`/`rollback.py` | `make train` registers `@champion` |
| 2 | API v1: routers, `/healthz`, `/readyz`, `/v1/predict{,/batch}`, `/v1/feedback`, `/v1/model`, RFC 7807, async prediction log (queue + batch writer), no PII | old endpoints still pass |
| 3 | Drift: data / prediction / concept via Evidently 0.7.23 snapshot API, `simulate_drift.py`, reports | `--mode covariate` triggers, `none` does not |
| 4 | Orchestration: `monitoring_flow` → `should_retrain` (pure, cooldown) → `retrain_flow` → gate | cycle runs locally |
| 5 | Rollout: app-level router, shadow (background), canary 5/25/50/100, auto-rollback, `rollout_flow` | promote + rollback both demonstrated |
| 6 | CI/CD/CT: `ci.yml` (ruff, contract, perf guard, coverage ≥80%, gitleaks), `cd.yml`, `ct.yml` | workflows parse; CI steps run locally |
| 7 | Docker + K8s: multi-stage, worker image, compose with mlflow/postgres/prefect, kustomize base + kind/prod overlays | authored + YAML-validated |
| 8 | Observability: `/metrics`, JSON logs, SLO alerts, `Server-Timing`, `X-Model-Version` | metrics scraped locally |
| 9 | Perf + cost: `load_test.py`, honest p50/p95/p99, `cost_report.py` + `pricing.yaml`, `docs/PERFORMANCE.md`, `docs/COST.md` | numbers measured here |
| 10 | Tests + quality: unit/integration/contract/perf, coverage ≥ 80%, no network | `pytest` green |
| 11 | Docs: README (EN), ARCHITECTURE, RUNBOOK, DECISIONS (ADRs for 3.6), API_DESIGN, MWONGOZO_SW, DEMO, INTERVIEW_NOTES, VERIFICATION | interview-ready |

## Non-negotiables

1. The 12 existing tests and `/predict`, `/health`, `/ui/` keep working;
   API changes are additive only.
2. No secrets in the repo — env vars + `.env.example` only.
3. Every latency/cost figure is measured, with the box it was measured on.
4. One entrypoint (`python -m src.cli`) shared by Prefect, Actions and K8s.
5. Domain logic stays free of FastAPI/MLflow/Prefect (hexagonal); `src/schema.py`
   is the single source of truth for features.
6. `Complain` stays dropped (leakage) — with a regression test.
7. One Conventional Commit per phase.

## Risk register

| Risk | Mitigation |
|---|---|
| Latency budget (15 ms p50) unattainable on 2 vCPU | measure, report the real number, state the gap honestly |
| `docker`/`kind` absent | author + validate YAML; label `NOT RUN HERE` |
| cloudpickle cross-version breakage | pin identical versions in train + serve; add a load-model test |
| Retraining loops | cooldown + `MAX_RETRAINS_PER_DAY` + pure `should_retrain` unit tests |
| Drift false alarms on small windows | `MIN_WINDOW_SIZE` + `drift_share` threshold |
| Scope is very large | phase-gated commits; each phase independently runnable |

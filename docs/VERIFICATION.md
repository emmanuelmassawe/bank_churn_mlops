# VERIFICATION.md — evidence log

Every claim in this repo is tagged. Nothing is upgraded silently.

- **MEASURED** — executed in the dev sandbox; command and output recorded here.
- **NOT RUN HERE** — authored and statically validated only (no docker/kubectl
  in the sandbox). Never described as working.

## Environment used for all measurements

| Item | Value |
|---|---|
| Sandbox CPU | 2 vCPU |
| RAM | 3.9 GB |
| Python | 3.11.2 |
| Container runtime | **none** (`docker`, `kubectl`, `kind` absent) |
| Network allowlist | pypi, github.com only — **no Kaggle, no DagsHub** |

Pinned stack (verified by import, see `PLAN.md`):
`mlflow 3.18.0`, `prefect 3.9.5`, `evidently 0.7.23`, `pandas 2.2.3`,
`numpy 2.1.3`, `scikit-learn 1.9.1`, `imbalanced-learn 0.14.2`,
`fastapi 0.150.0`, `pydantic 2.14.4`.

---

## Phase 0 — hygiene and foundation

### Baseline before changes (MEASURED)

```
$ pytest tests -q
12 passed
$ ruff check api src
Found 7 errors
```

### After Phase 0 (MEASURED)

```
$ pytest tests
33 passed, 1 warning in 2.89s

$ ruff check src api scripts tests
All checks passed!

$ ruff format --check src api scripts tests
12 files already formatted
```

### Dataset generation (MEASURED)

```
$ python scripts/download_data.py --out data/customer-churn-Records.csv
INFO wrote data/customer-churn-Records.csv rows=10000 churn_rate=0.207
```

Sanity of the synthetic generator against the real schema:

| Check | Result |
|---|---|
| shape | `(10000, 18)` — matches `RAW_COLUMNS` |
| churn rate | **0.207** (real dataset ≈ 0.20) |
| churn by `IsActiveMember` | 0 → 0.291, 1 → 0.124 |
| churn by `Satisfaction Score` | ≤2 → 0.291, ≥4 → 0.156 |
| `P(churn | Complain=1)` | **0.87** — reproduces the real leakage, which is why `Complain` is dropped |

### Dead code / misplaced files

| Action | Evidence |
|---|---|
| `front-end/script.js`, `style.css` deleted | `ls front-end/` → `index.html` only; `index.html` keeps inline CSS/JS, so `/ui/` is unaffected (asserted in `tests/unit/test_schema.py` and `test_api.py`) |
| `.github/workflows/readme.d` moved | `ls .github/workflows/` → `ci-cd.yml` only; content preserved at `docs/archive_README_legacy.md` |

### New unit tests (MEASURED)

`tests/unit/test_evaluate.py` (12 tests): metric keys, threshold behaviour,
model without `predict_proba`, single-class AUC, and every gate branch —
AUC drop, PR-AUC drop, missing recent-recall gain, all-failures-at-once,
configurable policy, serialisation.

`tests/unit/test_schema.py` (9 tests): feature count, `Complain` leakage guard,
PII guarantee, target/feature disjointness, API↔CSV mapping symmetry,
category enums, generator schema conformance.

### Not run here

`pre-commit install` (needs network to fetch hook repos) — the config is
authored and `check-yaml` compatible.

---

## Phase 1 — repeatable training + model registry

### Training and registry cycle (MEASURED)

Real sqlite MLflow backend, synthetic dataset (10,000 rows):

```
$ export MLFLOW_TRACKING_URI=sqlite:////tmp/mlflowtest/mlflow.db
$ python -m src.train_flow --bootstrap
Created version '1' of model 'bank-churn-model'.
alias @challenger -> version 1
alias @champion   -> version 1 (bootstrap)
{
  "roc_auc": 0.7037, "pr_auc": 0.3626,
  "recall": 0.3839, "precision": 0.4103, "f1": 0.3967
}

$ python -m src.train_flow            # challenger only
Created version '2' of model 'bank-churn-model'.
alias @challenger -> version 2

$ python scripts/promote.py
before: {'champion': 1, 'challenger': 2, 'previous_champion': None}
after:  {'champion': 2, 'challenger': None, 'previous_champion': 1}

$ python scripts/rollback.py
before: {'champion': 2, 'challenger': None, 'previous_champion': 1}
after:  {'champion': 1, 'challenger': None, 'previous_champion': 2}
rolled back to version 1
```

### Bug found and fixed by writing the test

The first `rollback()` implementation **swapped** champion and
previous_champion, so calling it twice flipped forward again
(`test_rollback_twice_is_idempotent` failed with `assert 1 == 2`). Rollback now
records `rolled_back_from` and no-ops when the champion is already the previous
champion. The test was kept as the regression guard.

A second real bug surfaced at the same time: `train_flow.__main__` called
`train(set_champion=True)` unconditionally, which overwrote `champion` on every
run and destroyed the `previous_champion` alias rollback depends on. Bootstrap
is now opt-in via `--bootstrap`.

### Test suite (MEASURED)

```
$ pytest tests
48 passed, 3 warnings in 12.76s
$ ruff check src api scripts tests
All checks passed!
```

Phase 1 added 15 tests: `tests/unit/test_split.py` (6 — stratified, disjoint,
deterministic, PII-free, target carried) and `tests/integration/test_registry.py`
(9 — two versions registered, **fixed holdout identical across runs**, alias
assignment, promote keeps `previous_champion`, rollback restores it, rollback
idempotency, model loads by alias through `pyfunc` (cloudpickle round-trip),
reference artefact logged, unknown version raises).

### Artefacts verified in the registry

| Artefact / tag | Present |
|---|---|
| `reference/reference.parquet` on the version | yes (`test_reference_artifact_is_logged`) |
| `signature` + `input_example` | yes |
| tags `git_sha`, `data_hash`, `n_rows`, `churn_rate` | yes |
| aliases `champion`, `challenger`, `previous_champion` | yes |

### Not run here

DagsHub as the remote registry: the sandbox cannot reach `dagshub.com`. The
sqlite backend exercises the identical MLflow client code paths, which is why
the integration tests run against it.

---

## Phase 2 — API v1, prediction logging, feedback

### Live server checks (MEASURED)

Ran `uvicorn api.app:app` against the real sqlite MLflow registry.

```
$ curl /healthz          -> {"status":"alive"}                      # no model dependency
$ curl /readyz           -> HTTP 200 {"status":"ready","champion_version":"1"}
$ curl -X POST /v1/predict
{"status":"success","predictions":[{"request_id":"edd7023f-...","customer_index":1,
 "prediction":0,"probability":0.0,"label":"Will Stay","model_version":"1",
 "served_by":"champion"}],"model_version":"1"}
headers: x-request-id: dadd968a...  x-model-version: 1  server-timing: total;dur=2.34
```

| Check | Result |
|---|---|
| legacy `POST /predict` | 200, original shape **plus** additive `request_id`/`probability`/`model_version` |
| `POST /v1/predict/batch` (100 rows) | 200, `n_rows=100` |
| batch over limit (1001) | 422 |
| `/v1/feedback` with a real request id | `{"stored":true}`, upsert verified twice |
| feedback for unknown id | `{"stored":false}` (not an error) |
| `/metrics` | counters + histogram + `churn_log_queue_depth 103` |
| PII in the live SQLite DB | `CustomerId present: False`, `Surname present: False` (105 rows logged) |

### Four real bugs found by running it

| Bug | Symptom | Fix |
|---|---|---|
| Category validator | every `/predict` returned **422**: `KeyError: 'Card_Type'` | field name mapped through `API_TO_CSV` before the `VALID_CATEGORIES` lookup |
| MLflow signature strictness | `readyz` 503: *"cannot safely convert float64 to int64"* | `frame_from_rows` casts `INTEGER_FEATURES` back to `int64`, matching training dtypes |
| Pydantic type | `500`: `model_version` was `int` from the registry | `_as_version()` normalises aliases to `str` |
| Legacy alias wiring | `500`: `Depends(...)` object used as a model | legacy handler passes `registry` explicitly; `Depends` is not resolved on a plain call |

Two further fixes came from tests: `/predict` is now **vectorised** (one frame +
one inference call, not a per-row loop) so multi-row requests keep correct
ordering, and `/v1/feedback` flushes the log queue first (cold path) because the
log write is asynchronous.

### Test suite (MEASURED)

```
$ pytest tests
97 passed, 3 warnings in 13.97s
$ ruff check src api scripts tests ; ruff format --check ...
All checks passed! / all files already formatted
```

Phase 2 added 49 tests: `tests/unit/test_store.py` (13 — insert idempotency,
feedback upsert, **no PII persisted**, rollout-state roundtrip, cooldown queries,
async flush, drop-instead-of-block on a full queue, flush on stop, store-failure
tolerance), `tests/unit/test_routing.py` (15 — off/shadow/canary, 5/25/50%
within 1% of target over 20k ids, stickiness, TTL cache efficiency, invalid
state rejection) and `tests/integration/test_api_v1.py` (21 — contracts,
RFC 7807, `Retry-After`, headers, admin auth, metrics, OpenAPI surface).

The original 12 tests still pass untouched in intent; they were rewired to the
new dependency-injected registry because the old module-level `app.model` global
no longer exists.

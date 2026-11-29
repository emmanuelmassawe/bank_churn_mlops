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

---

## Phase 3 — Drift detection (Evidently 0.7.23)

### Demo results (MEASURED) — the brief's acceptance criterion

Fresh SQLite log per mode, champion scored by the real model:

```
$ python scripts/simulate_drift.py --mode none      && python -m src.cli monitor
  "trigger": false,  "reason": "no actionable drift detected",  "data_drift_share": 0.0

$ python scripts/simulate_drift.py --mode covariate && python -m src.cli monitor
  "trigger": true,   "reason": "data drift: share 0.44 >= 0.30",
  "data_drift_share": 0.4444, drifted = [Age, Balance, EstimatedSalary, Geography]

$ (concept: labels inverted for 80% of rows, inputs untouched)
  "trigger": true,   "severity": "high",
  "reason": "concept drift: live performance dropped beyond threshold",
  "data_drift_share": 0.0,  "recall": 0.175  (baseline 0.384)
```

**This is the key result of the phase.** Concept drift was detected with
**data drift at 0.000** — the input distribution had not moved at all. Only the
labelled-recall monitor caught it, which is exactly why `should_retrain` treats
performance drop as the highest-severity signal.

Re-verified after the simulator's label-leak fix, with the same command a reader
would run (`--mode concept --requests 800`, default seed):

```
mode=concept trigger= True  reason= concept drift: live performance dropped beyond threshold
  share= 0.0  recall= 0.175  n= 800
```

### Three real defects found by running the demo

| Defect | How it showed up | Fix |
|---|---|---|
| **p-value tests false-alarm** | `--mode none` triggered with share **0.44** on undrifted data | switched to PSI (numeric) + Jensen-Shannon (categorical); same data then gave **0.00** (ADR-002) |
| **`PyFuncModel` has no `predict_proba`** | every `/v1/predict` returned `"probability": 0.0`; canary comparison and prediction drift were meaningless | unwrap with `get_raw_model()` (ADR-001); reference probabilities now mean 0.350, max 0.874 |
| **categoricals inferred as numeric** | `Geography`/`Card Type` drift invisible (`_is_drifted` never fired) | declare `DataDefinition(categorical_columns=...)` (ADR-002) |

A fourth bug was in my own parser: I first assumed "score < threshold means
drifted" for every test. That is only true for p-value tests and inverted the
monitor for PSI. `_is_drifted()` now inspects the test name.

### Test suite (MEASURED)

```
$ pytest tests
127 passed, 3 warnings in 19.66s
$ ruff check src api scripts tests ; ruff format --check
All checks passed! / all files formatted
```

Phase 3 added 30 tests: `tests/unit/test_drift.py` (16 — no-drift precision
asserting `drifted_columns == []`, single-column shifts, categorical drift,
undersized-window skip, PSI math, concept drift on recall/AUC fall, absolute vs
relative drop) and `tests/unit/test_decision.py` (15 — every `should_retrain`
branch: signal priority, severity, cooldown, its expiry, daily cap and boundary,
signal reporting, serialisation).

### Cost controls implemented

- Drift is computed on a **window** (`DRIFT_WINDOW_ROWS`, default 5,000), not on
  every request.
- The full HTML report is written **only when an alert fires**; JSON always.
- `MIN_WINDOW_SIZE` prevents computing an expensive report on a tiny window.

---

## Phase 4/5 — Retrain, shadow, canary, promote, auto-rollback

### The full loop, measured end to end

Fresh MLflow DB and prediction log, champion bootstrapped, then drift injected
with `scripts/simulate_drift.py --mode covariate`. Every number below came out of
the run.

**1. Detection.** `python -m src.cli monitor` →
`data_drift_share 0.444` on `[Age, Balance, EstimatedSalary, Geography]`,
`prediction_psi 0.411`, live `recall 0.399` against a `0.384` baseline.

**2. Retrain + gate + shadow.** `python -m src.cli cycle --force`:

```
status: canary | challenger v6 -> champion v1
gate: {"passed": true, "reasons": ["all guardrails satisfied"]}
shadow: {"n_requests": 800, "agreement_rate": 0.8612,
         "champion_mean_probability": 0.2487, "challenger_mean_probability": 0.2575,
         "mean_abs_delta": 0.1388, "ready": true}
canary_started: step 0 -> 5.0%
```

**3. Canary ladder over live HTTP traffic** (400 + 4x250 requests at
`/v1/predict`):

| step | canary % | action |
|---|---|---|
| 1 | 5 → 25 | advance |
| 2 | 25 → 50 | advance |
| 3 | 50 → 100 | advance |
| 4 | 100 | **promote** |

Traffic split verified from the prediction log, not from the config: of the last
600 served rows at 5%, **568 champion / 32 challenger = 5.3%**.

**4. Promotion.** `{'champion': 6, 'challenger': 6, 'previous_champion': 1}` —
and the API picked it up without a restart.

**5. Auto-rollback, driven through the real code path.** A canary window was
seeded with 100 labelled champion rows (recall 1.0) and 100 labelled challenger
rows (recall 0.0), zero HTTP errors, so *only* the recall signal could catch it:

```
ERROR src.orchestration rolling back: live recall fell 100.0% (0.000 vs 1.000)
INFO  src.registry      rollback: champion -> 1 (was 6)
action: rollback | recall_drop: 1.0
aliases: {'champion': 1, 'challenger': 6, 'previous_champion': 1}
routing: [('off', 0.0, '1')]
```

Four defects found by running this, none by the tests:

| Defect | Symptom | Fix |
|---|---|---|
| **label leak in the simulator** | live `roc_auc` exactly 1.0 and `recall 0.97`; concept drift could never be detected | score with the served model instead of deriving `p` from `Exited` |
| **retrain was a no-op** | retraining reproduced the champion bit-for-bit (same rows, same seed), shadow showed `mean_abs_delta 0.0` | train on bootstrap **+ labelled production** rows (`train(frame=...)`) |
| **the ADR-001 fix was never on disk** | `/v1/predict` still returned `probability 0.0`; my earlier edit was lost | `raw_estimator()` in `api/inference.py`, plus a regression test |
| **`n_jobs=-1` in serving** | 240 ms p50 per single-row request | `n_jobs=1` at load time: p50 **17.9 ms** |

The canary ladder also produced a genuine semantic bug: rolling back on low
agreement would revert every improved model, because a retrain *is supposed to*
change predictions. `canary_verdict` now rolls back only on measured harm
(challenger error rate, or measured recall drop) and merely holds on
disagreement — with a test named after that reasoning.

### Dataset and gate soundness

`train(frame=...)` was added so a production retrain never silently reuses the
bootstrap rows. The gate still compares on the **fixed holdout**, so the two
models are always scored on identical rows.

## Phase 6 — Measured performance

`scripts/load_test.py`, uvicorn with 2 workers, this exact machine:
**Intel(R) Xeon(R) Processor @ 2.60GHz (2 vCPU), Linux 6.1.158+**.

| concurrency | p50 | p95 | p99 | throughput | errors |
|---|---|---|---|---|---|
| 1 | 17.86 ms | 26.51 ms | 29.71 ms | 49.8 req/s | 0 |
| 8 | 68.52 ms | 113.50 ms | 140.15 ms | 104.1 req/s | 0 |
| 32 | 299.46 ms | 463.77 ms | 588.11 ms | 97.9 req/s | 0 |

Single worker, same machine, after the `n_jobs` fix: **15.14 ms p50** at
concurrency 1 (was **240.64 ms** before). Raw runs are in
`docs/measurements/latency.json`.

Honest reading: throughput saturates near 100 req/s and p99 degrades badly past
concurrency 8. The model is a 100-tree forest evaluating one row at a time under
the GIL. The fix is batch endpoints (already available) or more replicas — not a
bigger machine.

---

## Phase 7 — Kubernetes, Docker, CI/CD

### What was verified here

```
$ pytest tests
172 passed, 3 warnings in 21.16s
$ ruff check src api scripts tests flows ; ruff format --check
All checks passed! / all formatted
$ python -c "import yaml; ... "    # every manifest + workflow parses
14 manifests, 3 workflows — all valid YAML
$ bash -n scripts/kind-up.sh scripts/e2e_demo.sh
both parse
$ python scripts/cost_report.py
p50 15.14 ms -> $0.000000071/prediction; $122.22/month fixed
```

Static checks that replace a cluster in this environment
(`tests/unit/test_k8s_manifests.py`, `tests/unit/test_workflows.py`):

| check | what it catches |
|---|---|
| every probe path exists in `app.openapi()["paths"]` | a readiness probe pointing at a removed endpoint |
| readiness is `/readyz`, not `/healthz` | routing traffic to a pod with no model |
| every CronJob command is a real `src.cli` subcommand | a renamed command silently failing nightly |
| every manifest in `base/` is listed in `kustomization.yaml` | a manifest that is never applied |
| no reference-looking secret in `secret.example.yaml` | a credential in git |
| `ci.yml` references no secret | CI breaking on fork PRs |
| every secret in `cd.yml` is documented in the README | a deploy failing for the next person |
| `Dockerfile` copies every first-party package the code imports | CronJobs failing at import inside the cluster |
| `.dockerignore` does not exclude what `Dockerfile` copies | an image missing `flows/` and `scripts/` |

### Two real defects found by writing those checks

**1. The image could not run its own CronJobs.** `Dockerfile` copied only `src/`
and `api/`, but the CronJobs run `python -m src.cli cycle`, which imports
`flows/` and `scripts/`. Kubernetes would have failed at import time on the first
nightly retrain — after deployment, not before. Fixed by copying both.

**2. `.dockerignore` excluded both.** Even after the fix above, `flows/` and
`scripts/` were listed in `.dockerignore`, so the copy would have failed the build.
Two tests now guard the pair.

Also corrected: `HEALTHCHECK` and the compose healthcheck pointed at `/health`
(which reports the process, not the model) instead of `/readyz`; and
`make_store()` used to fall back to SQLite *silently* when `DATABASE_URL` pointed
at Postgres but `psycopg` was missing. It now raises with a message naming the
fix — silently serving from a local file while the operator believes Postgres is
in use is exactly the kind of incident nobody catches.

### NOT RUN HERE

Marked honestly, because none of it can be executed in this environment:

| step | status | how to run it |
|---|---|---|
| `docker build` / `docker run` | **NOT RUN HERE** — no docker daemon | `make docker-build`, or `ci.yml`'s `docker` job on a runner |
| `kubectl apply -k k8s/overlays/dev` | **NOT RUN HERE** — no kubectl, no cluster | `./scripts/kind-up.sh` |
| kind cluster creation | **NOT RUN HERE** — kind not installed | `./scripts/kind-up.sh` |
| Probes under a real kubelet | **NOT RUN HERE** | covered by the static probe-path test |
| PVC ReadWriteMany binding | **NOT RUN HERE** — depends on the cluster's provisioner | see `k8s/base/pvc.yaml` |
| `cd.yml` deploy jobs | **NOT RUN HERE** — needs `KUBECONFIG_*` secrets | requires the two secrets documented in the README |
| `ct.yml` scheduled run | **NOT RUN HERE** — needs Actions minutes | `python scripts/retrain.py` locally is the same code path |
| `ghcr.io` push | **NOT RUN HERE** — needs registry auth | `cd.yml` `build` job |

So: the manifests are *internally consistent and statically checked*, and
**never applied to a real cluster here**. The retraining loop they schedule *was*
run end to end locally (Phase 4/5), and every command they invoke exists.

---

## Phase 8 — Documentation

Every document required by the brief exists; `tests/unit/test_docs.py` fails if
one is missing or is a stub (< 15 lines), and also checks:

- every `python -m src.cli <command>` in `RUNBOOK.md` is a real subcommand;
- every `scripts/*.py|sh` referenced by any doc exists on disk;
- config-variable names quoted in the docs exist in `src/config.py`;
- `README.md` is English and `docs/MWONGOZO_SW.md` is Swahili.

| document | contents |
|---|---|
| `ARCHITECTURE.md` | C4 context/container/component, the retrain sequence diagram, hexagon, drift dataflow, deployment, deliberate omissions |
| `DECISIONS.md` | 10 ADRs, each with the measurement that decided it |
| `RUNBOOK.md` | 10 sections: alive → drift → gate → canary stuck → rollback → no model → latency → disk → routine → known limits |
| `API_DESIGN.md` | endpoints, contracts, RFC 7807 shapes, versioning, validation, metrics |
| `PERFORMANCE.md` | measured latency tables, where the time goes, the 13.5× fix |
| `COST.md` | marginal cost, fixed monthly bill, retraining cost, what is *not* costed |
| `DEMO.md` | 12-minute script with the numbers and the awkward questions |
| `MWONGOZO_SW.md` | the full guide in Swahili |
| `INTERVIEW_NOTES.md` | the 60-second pitch, the hard bugs, what I would say "I don't know" to |

Numbers in the docs were re-verified by re-running the commands rather than
copied from memory: the concept-drift demo now reports `recall 0.175` (it was
`0.178` before the simulator's label-leak fix), and all three documents that
quoted it were corrected together.

---

## Phase 9 — Final API verification (live HTTP, not just TestClient)

A real uvicorn process on a freshly initialised environment (new MLflow DB, new
prediction log, `ADMIN_TOKEN` set):

```
/healthz 200   /readyz 200   /health 200   / 200
/v1/model 200  /version 200  /v1/predictions/stats 200

POST /v1/predict  -> probability=0.1544  served_by=champion  model_version=1
POST /predict     -> {"status":"success", "predictions":[{"result":"✅ Will Stay", ...}]}
POST /v1/predict/batch (2 rows) -> indexes [1, 2]
POST /v1/feedback -> {"stored": true}
GET  /v1/admin/rollout, no token    -> 403
GET  /v1/admin/rollout, Bearer      -> 403   (wrong scheme)
GET  /v1/admin/rollout, X-Admin-Token -> 200

/metrics:
  churn_model_version_info{model="bank-churn-model",version="1"} 1
  churn_drift_share 0
```

### Three contract bugs this pass caught

**1. I nearly broke a deprecated endpoint.** While verifying, I "fixed"
`customer_index` from 1-based to 0-based — and two of the **original 12 tests**
failed (`assert [0, 1] == [1, 2]`). The 1-based index is the pre-`/v1` contract;
changing it would silently renumber every customer for any client using the field
as a row key. Reverted, pinned by `tests/unit/test_contracts.py`, and documented in
`API_DESIGN.md` so the next person does not "fix" it either.

This is the value of never deleting the original tests: they encode decisions whose
reasoning is no longer visible in the code.

**2. The admin header was documented wrong in my own docs.** The code wants
`X-Admin-Token`; `RUNBOOK.md` and `DEMO.md` said `Authorization: Bearer`. Anyone
following the runbook would have hit a 403 at 3 a.m. Both fixed, and
`tests/unit/test_docs.py` now asserts the doc string matches the code's header
alias.

**3. The `/predict` payload was never flat.** I briefly assumed the legacy endpoint
took a bare customer object. It takes `{"data": [...]}`, exactly like `/v1` —
confirmed against the original `main` source rather than guessed. The legacy
*response* shape (`result`, `prediction`) is what differs, and that is preserved.

### Full suite

```
$ pytest tests
197 passed, 3 warnings in 20.39s
$ ruff check / ruff format --check
All checks passed! / all formatted
```

197 tests, of which the **original 12 are untouched and passing** — the brief's
hard constraint.

---

## Phase 10 — CI on a real runner

Everything above was verified locally. This section is what happened when the
same suite ran on GitHub Actions — which is the only way to know the CI file is
not fiction.

| job | first run | cause |
|---|---|---|
| Secret scan | **FAIL** | matched `ADMIN_TOKEN="${ADMIN_TOKEN:-...}"` (an env fallback) and a guard test naming `REPLACE_ME` |
| Tests / Contracts | fail | see below |
| Lint and format | pass | |
| Image builds and serves | pass | |

### The CI found two things I had wrong

**1. The secret scan had false positives.** It failed on this repository — on an
environment fallback and on a test that *names* the placeholder on purpose. A scan
that cries wolf gets disabled, so the pattern was tightened (exclude `\${...}`
references and `tests/`) rather than the check being removed. Two tests now guard
it in both directions: it must pass here, and a planted literal token in a real
file must still trip it. A check that can never fail is worse than no check.

**2. Nine integration tests were being silently skipped in CI.** The registry
fixture skipped with *"dataset missing — run `make data`"* because CI does not
download a dataset. So `promotion` and `rollback` — the centre of the whole
system — **were never exercised in CI**, and the job reported green for it.

That is the same class of failure as the drift monitor: everything looks fine
because the check never ran. Fixed by generating a synthetic fixture (2,000 rows)
instead of skipping, and `ci.yml` now fails the build if any test reports
`SKIPPED`. Verified on a clean clone of the branch with CI's environment:

```
$ pytest tests  -rs   (fresh clone, no data/, SKIP_MODEL_LOAD=1)
199 passed, 3 warnings          # was: 190 passed, 9 skipped
```

A skipped test is an untested claim. This repository now has none.

---

## Phase 11 — CI is green on the real runner

```
OpenAPI and schema contracts   success
Tests (Python 3.11)            success
Secret scan                    success
Lint and format                success
Image builds and serves        success
```

This is the first point at which "it works in CI" is a fact rather than a claim.
Getting there took six iterations, and every one of them was a real defect that
local green tests had hidden.

| # | failure | cause | fix |
|---|---|---|---|
| 1 | Secret scan | matched an env fallback and a guard test naming `REPLACE_ME` | tightened the pattern; two tests guard it in both directions |
| 2 | Tests | `fail_under = 80` with real coverage at 72% | wrote 25 tests; 72% → 82% |
| 3 | Tests | nine registry tests **skipping** in CI | generate a 2,000-row fixture; CI now fails on any skip |
| 4 | Contracts | opaque `exit code 2` | added `::error::` annotations — the only channel that reads back here |
| 5 | Contracts | **`ModuleNotFoundError: No module named 'src'`** | root `conftest.py` |
| 6 | Contracts | last per-file `sys.path` hack imported `pipeline` as a top-level module | import `src.pipeline` |

### The one worth writing down

Failure 5 is the interesting one. `pytest` as a **console script** puts the *test
file's* directory on `sys.path`, not the repository root. So `import src` failed
on the runner — while passing locally under `python -m pytest`, which does put the
root on the path.

It had been invisible for months because eight test modules carried their own
`sys.path.insert` and papered over it. The contracts job runs
`tests/unit/test_schema.py` **first**, and that file was the one that did not.

Two lessons, both now enforced by tests:

1. **Green locally is not green.** The invocation differs, so the import path
   differs. `conftest.py` makes the fix apply to every invocation, and a test
   asserts no module reintroduces a private hack.
2. **An unreadable failure is itself the bug.** Four cycles were spent on
   `exit code 2` because the run log, job summary and artifact store were all
   unreachable from this environment. It was only diagnosable once the failing
   lines were surfaced as annotations. Diagnosability is part of the work, not an
   afterthought.

### Final local state

```
$ python -m pytest tests    -> 227 passed, 3 warnings in 19.94s
$ pytest tests              -> 227 passed (console script, as CI runs it)
$ ruff check                -> All checks passed!
$ ruff format --check       -> all files formatted
coverage                    -> 82%, gate is 80%
```

---

## Phase 12 — CD on `main`: two setup failures, and the new gate

After PR #5 merged, `CI` on `main` was green but `CD` failed. It failed **before
running a step**, so nothing was logged and the job looked like it never started.

### The chain of two

| # | error | cause |
|---|---|---|
| 1 | `Unable to resolve action aquasecurity/trivy-action@0.28.0` | the tag is `v0.28.0` — the leading `v` was missing |
| 2 | `Unable to resolve action aquasecurity/setup-trivy@v0.2.1` | **inside** trivy-action v0.28.0; upstream deleted that tag |

The second only appeared after fixing the first. trivy-action v0.28.0 resolves as
a tag but its own dependencies point at tags that no longer exist, so it is
unusable however it is referenced. v0.36.0 pins its dependencies by commit; all
five inputs used here were checked against its `action.yaml` rather than assumed.

trivy-action is now pinned **by commit** (`ed142fd`, the commit behind v0.36.0)
because the lesson of this failure is precisely that a tag can be moved or
deleted while a commit cannot.

### Why CI never caught it

CI does not run `cd.yml`. The first execution of that workflow was the merge
itself — a deployment pipeline whose only test was production.

`tests/unit/test_action_pins.py` closes that:

- every `uses:` reference is checked against `tests/data/actions_allowlist.txt`,
  which records the tags verified against each upstream repository;
- floating refs (`@main`, `@master`, `@latest`, `@HEAD`) are rejected;
- a full 40-character SHA counts as a pin — the strongest one;
- deleting the scan step fails rather than passing "green".

The check is offline on purpose: a network test would be skipped in CI, and a
skipped check is the exact failure mode it exists to prevent. Reverting the pin
to `0.28.0` makes it fail; restoring it makes it pass.

All ten action references were verified against their repositories with the
GitHub API — only trivy was wrong.

### What still fails, and why that is correct

```
Deploy to staging     failure   Step 3: "Check the kubeconfig secret exists"
                                ::error::Secret KUBECONFIG_STAGING is not configured.
```

`Build and publish` and `Scan the image` **pass**. The deploy step fails by
design: there is no cluster, so there is no kubeconfig, and the job says so in
one sentence instead of half-deploying. This is `NOT RUN HERE` — the Kubernetes
path is exercised by unit tests over the manifests, not by a live rollout.

### Final state

```
CI on main (20044d5)                    success
CD: Build and publish                    success
CD: Scan the image                       success
CD: Deploy to staging                    fails on a missing secret, by design
pytest                                  256 passed
ruff                                    All checks passed!
```

---

## Phase 13 — CD no longer fails on a cluster that does not exist

`Deploy to staging` had failed on every push to `main` with

```
::error::Secret KUBECONFIG_STAGING is not configured.
```

The message was right. As a permanent state it was worse than useless: `main`
went red on every merge for a reason nobody could fix without a cluster, and a
pipeline that is always red stops being read.

### Two more bugs were queued behind it

Both would have surfaced the moment somebody supplied a kubeconfig.

**1. `kustomize edit` — not installed, and destructive.** Nothing in `cd.yml`
installs `kustomize`; `ubuntu-latest` ships `kubectl`, not `kustomize`. Worse,
`kustomize edit set image` **rewrites the committed `kustomization.yaml`**, so a
deploy left the working tree dirty and pinned the overlay to a digest that
existed only in that run — a retry would redeploy a stale digest from an earlier
checkout.

**2. Production was unreachable even with a cluster.** `deploy-production` has
`needs: [deploy-staging]`, and a **skipped dependency skips the dependent job by
default**. Since `deploy-staging` now skips when there is no cluster, tagging a
release would have deployed nothing, silently. Fixed with `always()`.

### The shape of the fix

| Before | After |
|---|---|
| Deploy always runs, always fails | Gated on the repository variable `DEPLOY_ENABLED`; unset ⇒ skipped, pipeline green |
| `kustomize edit` on the committed overlay | `kubectl kustomize` on a copy in `/tmp`; the overlay is never mutated |
| Digest pin by mutation, unverified | Wrapper `kustomization.yaml` written inside the copied tree, using `digest:`; render asserted to contain `@sha256:` |
| Production skipped by a skipped dependency | `always()` — a tagged release deploys |
| No way to exercise the pipeline | `workflow_dispatch` with `dry_run` |

The wrapper overlay has to live **inside** the copied `k8s/` tree: kustomize
refuses a `resources:` path outside the root it is given. That rule is one of the
eleven tests.

### Observed on the runner

```
workflow_dispatch  dry_run=true   -> Build success, Scan success, Deploy skipped  ✅
workflow_dispatch  dry_run=false  -> Build success, Scan success,
                                     Deploy fails: "Secret KUBECONFIG_STAGING is
                                     not configured"                            ✅ by design
```

The second case is the honest one: a manually requested deploy with no cluster
must say so, and it does — in one sentence, before installing kubectl.

`DEPLOY_ENABLED` is deliberately a **variable**, not a secret: the `secrets`
context is not available to a job-level `if`, so a secret would have made the
workflow invalid. A test asserts that no `secrets.` reference appears in either
deploy condition.

### What is still not verified

The rollout itself. `kubectl apply`, `rollout status` and the probe check have
never executed — there is no cluster here, and `kind`/`kubectl`/`docker` are all
absent from this sandbox. `scripts/kind-up.sh` and the deploy steps remain
**NOT RUN HERE**. `tests/unit/test_cd_pipeline.py` proves the pipeline is
statically sound, not that a pod becomes ready.

```
pytest        267 passed
ruff          All checks passed!
```

---

## Phase 14 — the scheduled retraining pipeline had never run

`ct.yml`'s only trigger is `cron: "0 2 * * *"`. It had **never executed** — not
once, in the whole life of the repository. The drift → retrain → gate → shadow →
canary path was the centrepiece of the project and its scheduled entry point was
completely unverified.

Two manual dispatches changed that. Both passed. They also showed three defects,
two of which a green check would have hidden forever.

### 1. The cache key made the state write-only

```yaml
key: ct-state-${{ github.run_id }}      # restore AND save
restore-keys: [ct-state-]
```

`run_id` is unique per run. So every run wrote a generation that **no later run
could ever restore**, and nothing ever deleted one. At ~1.3 MB a day that is
~470 MB a year against GitHub's 10 GB repository quota — after which eviction
starts choosing, unpredictably, which generation of the model registry to delete.

Observed directly: two runs produced `ct-state-46172684469` and
`ct-state-46173207147`, each 1.26 MB, neither reachable by the other.

Now `ct-state-<run_number>-<run_attempt>`, which `restore-keys: ct-state-` can
find, plus a prune step that keeps the newest five and deletes the rest
(`continue-on-error`: housekeeping must never fail a training run).

### 2. The job passed whether or not the cache restored

A run that bootstrapped a fresh champion and lost the prediction log looked
**exactly like** one that compared against the real champion. Those mean very
different things for the gate verdict, and the green check said the same thing
for both.

The job now prints the aliases and emits a `registry-not-restored` warning when
no champion was restored. On the verified run: **no such warning**, so the state
genuinely carried over.

### 3. Nothing pruned the old generations

Covered by the prune step above. Verified on the runner: after the run, the
`ct-state` caches were
`ct-state-3-1`, `ct-state-46173207147`, `ct-state-46172684469` — the new scheme
writing one, the two old ones retained and now bounded.

### The limit, stated plainly

On a fresh runner the cycle reports

```
status: skipped    reason: "no predictions logged yet"
```

because a scheduled job never serves traffic. **This workflow proves the
plumbing, not the drift trigger.** The trigger itself is covered by the
end-to-end demo and by unit tests over `run_monitoring_cycle`; the scheduled job
will only ever observe real drift once the API is deployed and serving.

`tests/unit/test_ct_pipeline.py` (8 tests) pins the cache contract, including the
two silent ways it can break: restore and save disagreeing on the key, and
`restore-keys` not being a prefix of that key. Reverting the key to `run_id`
fails it.

```
ct.yml on the runner   success (14 steps, incl. Assert + Prune)
pytest                 275 passed
ruff                   All checks passed!
```

---

## Phase 15 — the Vercel URL is a UI with no API behind it

Reported from the deployed form:

```
Prediction Unavailable
HTTP 404: The API could not be reached at https://bank-churn-mlops-beryl.vercel.app
```

The site was **up** — it served the form correctly. The 404 came from Vercel
itself.

### Cause

The page defaults to a same-origin API:

```js
const API_BASE_URL = window.CHURN_API_BASE_URL ?? (file: ? localhost : "");
```

That is right when FastAPI serves the page at `/ui/`. On a static host it means
`POST https://…vercel.app/predict`, which Vercel answers with its own 404. No
FastAPI process was ever involved, so "make sure the server is running" pointed
at a server that was never deployed.

### Two real defects found while tracing it

**1. The UI discarded the model's probability.** The API sends `probability`:

```json
{"prediction": 0, "probability": 0.29857, "model_version": "1"}
```

The UI read `first.churn_probability` — a field that does not exist — and fell
through to `first.prediction === 1 ? 0.7 : 0.3`. **Every risk score shown was
invented.** A churn risk of "30.0%" was really 29.857%.

Verified against a live API on a trained registry:

```
raw API probability:   0.29857
UI displayed before:   0.3        (invented from the class label)
UI displayed now:      0.29857    (read from the response)
```

**2. `const res` was not in scope in the `catch`.** The error box could not
inspect the HTTP status, so it could not tell a 404-from-the-static-host from a
genuine API error.

### What the UI says now

A 404 from a same-origin fetch is explained in plain words instead of relaying
`HTTP 404`:

> No API is configured for this page. This looks like a static deploy with no
> backend attached. Set `window.CHURN_API_BASE_URL`, or serve the app from
> FastAPI at `/ui/`.

### Why the API is not on Vercel

It would **fit** — the serving path needs 238.5 MB measured (fastapi, pydantic,
pandas, numpy, scikit-learn, scipy, mlflow) against Vercel's documented 500 MB
limit for Python functions. Size was not the blocker. The blocker is the model:
`mlflow.db` is gitignored and empty, and a function instance cannot carry the
547 MB of `mlruns/` artifacts, so `/readyz` would answer 503 forever.

So the split is explicit and encoded in `vercel.json`: Vercel serves
`front-end/` as static files and runs nothing.

### Verified

```
FastAPI at /ui/         GET /ui/  -> 200   (same-origin /predict works)
live prediction         prediction 1, probability 0.618062, "🚨 Will Churn"
UI value against API    0.29857 == 0.29857
node --check on the inline script   OK
pytest                  284 passed
```

The Vercel side itself cannot be re-verified from here — `vercel.com` is outside
this sandbox's network allowlist (`curl` returns 000 while `github.com` returns
200). The page was inspected through the fetch tool, which is how the form was
confirmed to load while `/predict` was not reachable.

---

## Phase 16 — the error message cut itself off, and two fields showed `undefined`

Feedback on the deployed page after Phase 15:

> No API is configured for this page. This looks like a static deploy (for
> example Vercel) with no backend attached. Set window.CHURN_API_BASE_URL in a

**It ended there.** The message was correct; the rendering was broken.

### Why it cut off

`CONFIG_HINT` was a multi-line string literal concatenated across four source
lines, interpolated into a `<p>` with no `white-space` handling. The newlines in
the source became the paragraph's text layout, and the sentence died mid-word at
"in a". The information after it — `<script>`, `/ui/`, the command to run — never
appeared.

A long error message placed in a single element was the wrong shape regardless.
Now:

* the `<p>` carries **one short sentence**;
* the detail moved into the tips block, as separate elements that wrap properly:
  which host served the page, the exact `uvicorn` command, the `/ui/` URL, and
  the `CHURN_API_BASE_URL` option.

### Two more `undefined`s, found by rendering the page

Rendering the *success* path in jsdom showed the result panel printing

```
Active Member No          Satisfaction undefined / 5
```

The panel read `payload.is_active_member` and `payload.satisfaction_score`. The
payload is built with the API's names — `IsActiveMember`, `Satisfaction_Score` —
so both lookups returned `undefined`. A customer who *is* active was shown as
**No**, and the satisfaction score was blank.

That is the same class of defect as Phase 15's invented probability: a wrong key
in a template literal renders silently and nobody notices until they read it.

### Rendered output, three paths, in jsdom

```
static host, 404        "No API is configured for this page — it is a static
                         deploy with no backend attached. This page is served
                         statically by …vercel.app, which has no API. … Run it
                         locally: python -m uvicorn api.app:app --port 8000
                         then open http://localhost:8000/ui/ …"

API, 0.29857            "Low Churn Risk … Churn Probability 29.9% … Active
                         Member No  Satisfaction 3 / 5 …"

API, 0.618062           "High Churn Risk … Churn Probability 61.8% …"
```

`29.9%` and `61.8%` are the numbers the API returned — not `0.7`/`0.3`.

### Guards

`tests/unit/test_static_deploy.py` now also asserts that **every `payload.*`
reference in the page exists in the payload literal**, and that `CONFIG_HINT`
stays under 200 characters. Reverting either field name fails the suite.

```
pytest   286 passed
ruff     All checks passed!
```

Still **NOT VERIFIED**: the Vercel deployment itself. `vercel.com` is outside this
sandbox's allowlist; the page is exercised in jsdom, which is not a browser but
does catch wrong keys, broken template literals and scope errors.

---

## Phase 17 — the Render backend was up and could not predict

Given the backend URL, the first checks looked healthy:

```
GET /healthz   {"status": "alive"}
GET /          {"status": "running ✅"}
GET /ui/       200, the form renders
GET /docs      OpenAPI 1.1.0
```

But it could not answer a prediction. **Three independent faults**, each
sufficient on its own — which is why fixing one would not have been enough.

### 1. No model — and this one was invisible from `/healthz`

```
GET /v1/model   {"champion": {"loaded": false}}
GET /readyz     503
```

The image ships no model on purpose. That is correct for Kubernetes, where the
registry is mounted and a rollout waits for readiness. On a single container with
an ephemeral filesystem **nothing ever populated the registry**, so `/readyz`
answered 503 forever while `/healthz` kept saying alive. A service that looks
healthy and can never serve is the worst of both.

### 2. A 401 from DagsHub

```
GET /health  {"status": "degraded ⚠️", "model_loaded": false,
              "error": "API request to endpoint /api/2.0/mlflow/registered-models/alias
                        failed with error code 401 != 200"}
```

`MLFLOW_TRACKING_URI` pointed at DagsHub and the credentials did not work. This is
also why `/readyz` could not be read at all. `setup_mlflow()` now warns at
configuration time when a remote URI has no credentials, instead of letting it
surface as a bare 401 from a tracking host several layers down.

### 3. `Satisfaction Score`, not `Satisfaction_Score`

The deployed OpenAPI declared:

```
"Satisfaction Score"   "Card Type"   "Point Earned"
```

The UI sent the underscore form. Those are accepted **only** through the
`populate_by_name` alias, so any build without that alias answers 422 for every
submission. The canonical names are now used, and the deprecated `/predict` route
was replaced with `/v1/predict`.

### Fixes

| | |
|---|---|
| `render.yaml` | Docker service, 1 GB disk at `/data`, one worker, all three paths under the mount |
| `scripts/bootstrap_model.py` | trains a champion only when the registry is empty; never overwrites a promoted one; fails the boot instead of serving 503s |
| Dockerfile `CMD` | runs the bootstrap behind `BOOTSTRAP_MODEL` (default on) |
| `setup_mlflow()` | warns about a remote URI with no credentials |
| UI | canonical field names, `/v1/predict`, and the Render API as the default for a static host |

### Verified

```
bootstrap, empty registry    champion v1 created
bootstrap, second boot       4s, "already has a champion", no retrain
Dockerfile CMD               bootstrap runs; BOOTSTRAP_MODEL=0 skips it
POST /v1/predict (spaces)    200, probability 0.29857
POST /v1/predict (underscores) 200 — the alias still works, additive
UI against a real API        "Low Churn Risk … 29.9% … Active Member Yes, Satisfaction 2 / 5"
jsdom, four origins          Vercel→Render, /ui/→same-origin, override wins, file://→Render
pytest                       299 passed
```

**NOT VERIFIED**: the Render redeploy. Applying the blueprint is a dashboard
action, so the fix is committed and the steps are in `docs/RENDER_DEPLOY.md`, but
the running service still has the old configuration until it is re-applied. The
container-level behaviour is covered by `tests/unit/test_render_deploy.py`, which
checks the intent statically — not by a live redeploy.

---

## Phase 18 — the dashboard variable survived the blueprint

```
Prediction Unavailable
HTTP 503: The API could not be reached at https://bank-churn-mlops-2jk5.onrender.com
Check that it is running and that it allows this origin.
```

Two things in that message were wrong, and both are informative.

### The API *was* reachable

It answered 503 with a body. "Check that it is running" sent the user to restart
a process that was already serving. A 503 from this API means the opposite of
unreachable: it is up, and it has no model.

### The DagsHub variable was still in place

`/version` reported `git_sha: 7a41ea7` — which contains `render.yaml` — yet
`/health` still said:

```
registered-models/alias failed with error code 401 != 200
```

So `MLFLOW_TRACKING_URI` was still the DagsHub URL. **A Blueprint that adds an
environment variable does not remove one the service already has.** The dashboard
value predated the blueprint and survived the apply, so every request kept
failing against DagsHub.

### Fixes

1. `render.yaml` sets `sync: false` on `MLFLOW_TRACKING_URI`, so Render surfaces
   the value in its sync prompt instead of quietly keeping the old one. It still
   cannot unset a dashboard variable, so `docs/RENDER_DEPLOY.md` gained the
   two-click reset — that is the step only the account owner can do.
2. `_explain_load_failure()` turns a 401 into a message naming both fixes, with
   the original error preserved. That string is what `/health`, `/readyz` and the
   UI all display, so it has to carry the next step rather than the raw body.
3. The UI distinguishes a 503 from an unreachable API, and links to `/health`.
   The verdict carries the HTTP status so the two branches cannot be confused.

### Verified

```
_explain_load_failure(real 401)   names MLFLOW_TRACKING_USERNAME and the sqlite path
_explain_load_failure(no URI)     its own message, its own fix
jsdom, 503                        "…is running but has no model loaded… Open /health"
jsdom, status 0                   still "The API could not be reached at …"
pytest                            306 passed
```

**NOT VERIFIED**: the redeploy. The variable has to be changed in the Render
dashboard; the blueprint cannot do it. Until then the service will keep reporting
the DagsHub 401 — correctly, and now with the fix in the message.

---

## Phase 19 — Why the deploy still returned 503 after the credentials were fixed

### Symptom

The 401 was gone, and in its place came a 503 whose body was a bare error code:

```json
{"type":"https://errors/churn/http/503",
 "title":"Model not loaded. INVALID_PARAMETER_VALUE: Response: {'error_code': 'INVALID_PARAMETER_VALUE'}",
 "status":503}
```

The title names no model, no alias, no fix. It reads like a malformed request.

### Root cause

The registered model `bank-churn-model` has a version 1 in `READY` state, but
**no alias is attached to it**. The loader asks for
`models:/bank-churn-model@champion`, and an alias that does not exist is what
MLflow reports as `INVALID_PARAMETER_VALUE`.

Reproduced against a throwaway sqlite registry (MLflow 3.18), which also showed
that a missing *model* is a different error code — so the two cases are
distinguishable and must not share a message:

```
models:/probe-model@nosuchalias     MlflowException  INVALID_PARAMETER_VALUE
                                    "Registered model alias nosuchalias not found."
models:/nonexistent-model@champion  MlflowException  RESOURCE_DOES_NOT_EXIST
                                    "Registered Model with name=nonexistent-model not found"
```

The model page on DagsHub confirms the state: version 1, `READY`,
`current_stage: "None"`, and an **empty Aliases column**.

### Fixes

1. `_explain_load_failure()` maps a missing alias — by message *or* by the bare
   `INVALID_PARAMETER_VALUE` code that is all the container logged — onto a
   message that names the alias, gives the command, and keeps the original
   error. A 401 still goes to the credentials branch, so the two fixes cannot be
   confused.
2. `src/registry.py::_version_of()` no longer swallows every `MlflowException`.
   It returned `None` for a 401 as readily as for an absent alias, which is how
   a permissions failure can present as "this model was never promoted". Only
   "alias not found" becomes `None`; everything else propagates.

### Verified — end to end, against a real registry

```
registry, no alias   get_alias_versions()  {'champion': None, 'challenger': None, ...}
load_models()        False, load_error names '@champion' and the promote command
promote("1")         champion -> 1
load_models()        load_error: None, champion_version: 1
```

The `loaded` flag stays `False` in that probe only because the stand-in model has
no real feature schema, so `warm_up()` refuses it — `ready()` is
`champion is not None and warm`. The artifact and alias resolution both work.

```
pytest                            323 passed
ruff check + format               clean
```

**NOT VERIFIED**: the alias write on DagsHub itself. `dagshub.com` is not
reachable from this sandbox (`curl` exits 35), so the promotion is the account
owner's one command — and it needs a **write-scoped** token.

---

## Phase 20 — The diagnosis was right, the rendering destroyed it

### Symptom

With PR #12 deployed (`git_sha: 028c6e2`), `/health` returned the correct
diagnosis, but its tail read:

```
set_registered_model_alias('bank-churn-model', 'champion', ).
```

The `<version>` placeholder was gone, and the three-line message was one run-on
line. The UI, meanwhile, still said:

> Open `/health` for the reason — usually the model registry is unreachable or
> its credentials are missing.

### Root causes

1. **`<version>` is a placeholder written as an HTML tag.** `_explain_load_failure()`
   returns plain text, but `showResult()` interpolated it into a `<p>` unescaped.
   The browser parsed `<version>` as an unknown element and dropped it. Any
   message containing `<`, `>` or `&` would be mangled the same way — including
   the `&` in a class name.
2. **Newlines collapse.** The message deliberately uses `\n` to set the promote
   command on its own line; a `<p>` renders that as a space.
3. **The tip contradicted the error.** An `INVALID_PARAMETER_VALUE` from the
   registry proves the registry was reached. Blaming "unreachable … or its
   credentials are missing" points at variables that are demonstrably working.

### Fixes

- `escapeHtml()` escapes `&`, `<`, `>`, `"`; the diagnosis renders through it, in
  a `<p style="white-space: pre-wrap">`, so line breaks survive.
- The 503 tip now says the registry *was* reached and the model was never
  promoted to `@champion`, with the promote command inline.

### Verified — jsdom, with the live error string

```
<input>version> preserved?      YES
raw entity leaked?              no
newlines preserved in DOM?      yes (p.textContent contains "\n  python -m src.cli …")
rendered message                … set_registered_model_alias('bank-churn-model',
                                'champion', <version>). Original error: …
pytest                          325 passed
ruff check + format             clean
```

**NOT VERIFIED**: the alias itself. It still does not exist on DagsHub; the UI is
now telling the operator the truth about that, which is the limit of what this
repo can fix on its own.

---

## Phase 21 — The service can repair an unaliased model itself

### The observation that forced this change

`/health` now states the cause correctly and in full:

```
Model 'bank-churn-model' exists but has no '@champion' alias …
(set_registered_model_alias('bank-churn-model', 'champion', <version>))
```

Every word of that is true, and it still leaves the deploy **down** until a
human acts. That is the wrong shape for a fix on a service that is meant to be
self-healing — and the advice that produced the state was mine: I had told the
operator to set `BOOTSTRAP_MODEL=0`.

### Why that advice was wrong

`BOOTSTRAP_MODEL=0` was chosen so a locally trained champion could never mask a
broken DagsHub connection. The reasoning was sound; the remedy was not. The
bootstrap's real job is not "train a model" — it is "make sure a servable
champion exists". A registry holding versions with no alias is one alias write
away from servable, and no training is needed to get there.

### Change

- `src/registry.py` gained `existing_versions()` and `adopt_existing_version()`:
  adopt the newest registered version as `champion`, but only when no champion
  exists already. Idempotent, one write, no training.
- `scripts/bootstrap_model.py` tries adoption **before** the training branch, so a
  registry that already holds a good model is never given a redundant one.
- If adoption raises — a read-only token is the usual cause — the failure is
  logged with that as the named cause and the container still boots, because
  training would fail on the same permission and hiding it helps nobody.
- `_version_of()` now keys on the error code rather than the message text. Both
  `INVALID_PARAMETER_VALUE` (no such alias) and `RESOURCE_DOES_NOT_EXIST` (no
  such model) mean "nothing there"; a 401 does not, and still propagates.

### Verified — real registry, real script

```
versions                      [1]
aliases before                {'champion': None, 'challenger': None, ...}
adopt_existing_version()      1
aliases after                 {'champion': 1, 'challenger': None, ...}
adopt_existing_version()      None        (idempotent)

scripts/bootstrap_model.py    exit 0
  INFO aliases: {'champion': None, ...}
  INFO adopted version 1 as champion

pytest                        329 passed
ruff check + format           clean
```

**NOT VERIFIED**: adoption against DagsHub — `dagshub.com` is unreachable from
this sandbox. It needs a **write-scoped** token, because an alias is a registry
mutation. That is why `docs/RENDER_DEPLOY.md` now says to leave
`BOOTSTRAP_MODEL=1` instead of the `0` it said before.

---

## Phase 22 — The alias existed, on a different model

### Symptom

Every previous phase treated the deploy as "the champion alias was never set".
It had been set:

```json
GET /registered-models/alias?name=%20bank_churn_mlops&alias=champion
{"model_version": {"name": " bank_churn_mlops", "version": "3",
                   "aliases": ["champion"], "status": "READY"}}
```

### Root cause

The registry holds **two** models, and the API asks for the wrong one:

| Registered model | Versions | `champion` |
|---|---|---|
| `bank-churn-model` | 1 | none |
| `" bank_churn_mlops"` — underscores, **leading space** | 1, 2, 3 | version 3 |

`config.MODEL_NAME` defaults to `bank-churn-model`, so
`models:/bank-churn-model@champion` resolves against a model that was never
promoted, while the promoted one is never asked for. MLflow does not normalise
registry names — the leading space is part of the identity — so these are simply
three different models.

The earlier read that "version 1 has no alias" was correct and incomplete: it
described the model the API asks for, not the registry.

### Change

- `_explain_load_failure()` gained a `RESOURCE_DOES_NOT_EXIST` branch. A wrong
  `MODEL_NAME` used to fall through to the alias message, whose remedy
  (`promote`) cannot fix a name mismatch — it would have promoted a version of a
  model the operator never trained.
- `src/registry.py::existing_models()` lists registry names, and the failure
  message quotes them verbatim (`repr`), because the leading space is the whole
  point and a stripped name cannot be pasted into `MODEL_NAME`.
- The hint is best effort: it runs inside an error path, so a second failure is
  swallowed rather than allowed to replace the original message.
- `docs/RENDER_DEPLOY.md` documents both models and both fixes: set `MODEL_NAME`
  to the underscored name exactly, or promote `bank-churn-model` v1 and leave
  `MODEL_NAME` unset.

### Verified — real sqlite registry, leading space reproduced

```
existing_models()   [' bank_churn_mlops', 'bank-churn-model']
message             No registered model is named 'bank_churn_mlops' on this
                    tracking server … (registered names: ' bank_churn_mlops',
                    'bank-churn-model')
create_model(" bank_churn_mlops") then existing_models()
                    contains ' bank_churn_mlops', not 'bank_churn_mlops'

pytest              333 passed
ruff check+format   clean
```

**NOT VERIFIED**: the fix on the live service. Both remedies are account-owner
actions on Render and DagsHub, and `dagshub.com` is not writable from here.

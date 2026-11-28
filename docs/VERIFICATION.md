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

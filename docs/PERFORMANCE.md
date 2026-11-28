# Performance

Every number here was measured on the machine named below with
`scripts/load_test.py`, then stored in `docs/measurements/latency.json`. Raw runs
are re-runnable:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --workers 2
python scripts/load_test.py --url http://localhost:8000 --requests 500 --concurrency 1 --json
```

**Hardware:** Intel(R) Xeon(R) Processor @ 2.60GHz, **2 vCPU**, 3.9 GB RAM,
Linux 6.1.158+ (container). This is a small cloud sandbox, not a laptop and not a
production node — the numbers are honest but modest, and the *shape* of the
curve is what transfers.

---

## End-to-end HTTP latency

`POST /v1/predict`, one customer per request, 2 uvicorn workers, after warm-up.

| concurrency | p50 | p95 | p99 | throughput | errors |
|---:|---:|---:|---:|---:|---:|
| 1 | 17.86 ms | 26.51 ms | 29.71 ms | 49.8 req/s | 0 |
| 8 | 68.52 ms | 113.50 ms | 140.15 ms | 104.1 req/s | 0 |
| 32 | 299.46 ms | 463.77 ms | 588.11 ms | 97.9 req/s | 0 |

Read it as: **a single request is comfortable at ~18 ms**, throughput saturates
around **100 req/s on 2 vCPU**, and beyond concurrency 8 queues dominate so p99
degrades badly. The knee is at concurrency ≈ 8, i.e. 4× the worker count.

The single-worker run, for comparison:

| concurrency | p50 | p95 | p99 | throughput |
|---:|---:|---:|---:|---:|
| 1 | 15.14 ms | 19.39 ms | 23.97 ms | 56.6 req/s |
| 8 | 176.15 ms | 285.47 ms | 376.46 ms | 44.1 req/s |

Two workers beat one on throughput at concurrency 8 (104 vs 44 req/s) and cost
about 3 ms of p50 at concurrency 1. That is the reason `WEB_CONCURRENCY` defaults
to 2 and the Deployment runs 2 replicas.

---

## Where the time goes

Measured in-process, one row, 100-tree RandomForest with `max_depth=10`:

| stage | time |
|---|---|
| `predict_proba` on the raw estimator, `n_jobs=1` | **11.45 ms** |
| `predict_proba` on the raw estimator, `n_jobs=-1` | **28.25 ms** |
| `PyFuncModel.get_raw_model()` | ~0.0 ms (cached reference) |
| `frame_from_rows` + validation + JSON | ~4 ms |

So **~65% of the request is the forest itself**, and the single biggest
optimisation was not the model — it was turning off joblib's thread pool.

### The `n_jobs` bug

The initial image served at **p50 240.64 ms** per request. The cause: the model
was trained with `n_jobs=-1` and loaded unchanged, so every one-row prediction
spawned a thread pool, distributed 100 trees over it, and waited. For a single
row that is pure overhead.

`api/app._tune_for_serving()` now sets `classifier__n_jobs=1` at load time:

| | p50 | p95 | p99 |
|---|---:|---:|---:|
| before (`n_jobs=-1`) | 240.64 ms | 286.27 ms | 379.84 ms |
| after (`n_jobs=1`) | **17.86 ms** | 26.51 ms | 29.71 ms |

**13.5× faster** on the same hardware, same model, same payload. Training keeps
`n_jobs=-1` where parallelism does help.

---

## Batch endpoint

`POST /v1/predict/batch` (up to `MAX_BATCH_ROWS=1000`) amortises the per-request
overhead of validation, logging and JSON. Per-row cost falls because the forest
predicts the whole frame in one call — the fixed cost is paid once per batch
instead of once per row. For anything above a handful of customers per call the
batch endpoint is the correct choice; it is also what makes the CPU cost per
prediction in `docs/COST.md` an upper bound.

---

## What this does *not* prove

- No load test against a real Kubernetes cluster; `kubectl` is not available in
  the environment this was built in (see `docs/VERIFICATION.md`: `NOT RUN HERE`).
- No multi-node or network-effects measurement. The numbers above are one process
  tree on one host, so they exclude network latency and any ingress.
- No p99 target is claimed for a real workload; 588 ms at concurrency 32 would be
  unacceptable for a latency-critical API, which is why the HPA scales on CPU at
  70% rather than relying on one pod to absorb bursts.

## Cost consequences

Derived directly from the numbers above in `docs/COST.md`: at 15.14 ms p50, one
prediction costs **$0.000000071** of CPU at on-demand list price — about 14
million predictions per dollar. Inference is not the cost driver; the idle
control plane is.

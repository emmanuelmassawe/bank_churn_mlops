# Architecture

## 1. The one idea

**The hot path predicts. The cold path decides.**

A request must never wait for drift detection, a retrain, or a quality gate. Those
run on a schedule, on their own compute, and only ever change *which model* the
hot path loads. Everything else in this document follows from that split.

```
                          ┌──────────────────────────────┐
   customer ──────────────▶│  HOT PATH  (milliseconds)    │
                          │  validate → predict → log    │
                          └───────────────┬──────────────┘
                                          │ predictions (async, bounded queue)
                                          ▼
                          ┌──────────────────────────────┐
                          │  prediction log              │
                          └───────────────┬──────────────┘
                                          │
   ┌──────────────────────────────────────▼──────────────────────────────┐
   │  COLD PATH  (minutes, scheduled)                                    │
   │  drift → decide → retrain → gate → shadow → canary → promote/rollback│
   └─────────────────────────────────────────────────────────────────────┘
```

---

## 2. C4 — Context

Who and what the system talks to.

```mermaid
C4Context
    title Bank churn MLOps — system context

    Person(analyst, "Risk analyst", "Reads churn scores and feeds back real outcomes")
    Person(engineer, "ML engineer", "Watches drift, approves or investigates holds")

    System(churn, "Churn MLOps system", "Serves churn probability and keeps the model honest")

    System_Ext(client, "Bank application", "Calls the API")
    System_Ext(mlflow, "MLflow tracking + registry", "Experiments, artifacts, model versions, aliases")
    System_Ext(ghcr, "GHCR", "Container images")
    System_Ext(gh, "GitHub Actions", "CI, CD, scheduled retraining")
    System_Ext(grafana, "Prometheus / Grafana", "Scrapes /metrics")

    Rel(client, churn, "POST /v1/predict", "HTTPS/JSON")
    Rel(analyst, churn, "POST /v1/feedback", "HTTPS/JSON")
    Rel(engineer, churn, "GET /v1/admin/rollout", "HTTPS + bearer token")
    Rel(churn, mlflow, "Reads models by alias, logs runs/artifacts", "HTTP")
    Rel(gh, ghcr, "Pushes images", "OCI")
    Rel(gh, churn, "kubectl apply, scheduled CLI runs", "k8s API")
    Rel(churn, grafana, "Exposes /metrics", "HTTP scrape")
```

---

## 3. C4 — Container

```mermaid
C4Container
    title Bank churn MLOps — containers

    Container_Boundary(k8s, "Kubernetes namespace: churn") {
        Container(api, "Churn API", "FastAPI, Python 3.11, uvicorn", "Serves /v1, validates, routes champion/challenger, logs predictions")
        Container(store, "Prediction store", "SQLite on PVC / Postgres", "Predictions, feedback, rollout state, retrain events")
        ContainerCron(monitor_job, "churn-monitor", "CronJob", "Drift evaluation every 6h")
        ContainerCron(retrain_job, "churn-retrain", "CronJob", "Retrain + gate, nightly")
        ContainerCron(canary_job, "churn-canary-step", "CronJob", "Canary ladder every 15 min")
        Container(files, "Artifacts PVC", "Volume", "reference.parquet, holdout.parquet, drift reports")
    }

    System_Ext(mlflow, "MLflow", "Tracking + registry")
    System_Ext(client, "Bank application")
    System_Ext(prom, "Prometheus")

    Rel(client, api, "HTTPS /v1/predict")
    Rel(api, store, "Writes predictions async, reads rollout state (TTL cache)")
    Rel(api, mlflow, "Loads @champion / @challenger at start-up")
    Rel(api, prom, "GET /metrics")
    Rel(monitor_job, files, "Reads reference, writes reports")
    Rel(monitor_job, store, "Reads the prediction window")
    Rel(retrain_job, mlflow, "Registers challenger, compares with champion")
    Rel(retrain_job, store, "Reads labelled rows, writes retrain events")
    Rel(canary_job, store, "Reads window, writes rollout + ladder state")
    Rel(canary_job, mlflow, "Promotes or rolls back aliases")
```

---

## 4. C4 — Component (the API)

```mermaid
C4Component
    title Churn API — components

    Container_Boundary(api, "api/") {
        Component(app, "app.py", "FastAPI", "Lifespan, middleware, probes, legacy aliases, /ui mount")
        Component(routing, "routing.py", "Pure module", "bucket(), route(), TTL state cache")
        Component(inference, "inference.py", "Pure module", "frame_from_rows(), raw_estimator(), predict_frame()")
        Component(deps, "deps.py", "Composition root", "ModelRegistry, store, admin auth")
        Component(v1pred, "v1/predict.py", "Router", "/v1/predict, /v1/predict/batch, shadow mirror")
        Component(v1fb, "v1/feedback.py", "Router", "/v1/feedback — the source of labels")
        Component(v1admin, "v1/admin.py", "Router", "/v1/admin/rollout, /v1/admin/reload")
        Component(v1sys, "v1/system.py", "Router", "/v1/model-info")
        Component(errors, "errors.py", "RFC 7807", "Every error has one shape")
    }

    Component(store, "monitoring/store.py", "Adapter", "PredictionStore Protocol + async writer")
    Component(registry, "src/registry.py", "Adapter", "MLflow aliases")
    Component(schema, "src/schema.py", "Domain", "The only definition of the feature set")

    Rel(app, v1pred, "includes")
    Rel(v1pred, routing, "route(request_id, state)")
    Rel(v1pred, inference, "predict_frame()")
    Rel(v1pred, store, "log() — never blocks")
    Rel(inference, schema, "FEATURES")
    Rel(registry, schema, "FEATURES")
    Rel(app, registry, "loads at start-up")
```

---

## 5. The retraining loop

This is the sequence the brief requires, and it is implemented in
`src/orchestration.py`.

```mermaid
sequenceDiagram
    autonumber
    participant CJ as CronJob / Prefect
    participant MON as monitor
    participant DEC as should_retrain()
    participant TR as train()
    participant GATE as compare_models()
    participant SH as evaluate_shadow()
    participant LAD as advance_canary()
    participant REG as MLflow aliases
    participant API as Churn API

    CJ->>MON: run_monitoring_cycle()
    MON->>MON: data drift (PSI/JS), prediction drift, concept drift
    MON->>DEC: signals
    DEC->>DEC: cooldown? daily cap?
    alt no drift, or suppressed
        DEC-->>CJ: trigger=false, stop
    else drift confirmed
        DEC-->>CJ: trigger=true (severity)
        CJ->>TR: train on bootstrap + labelled production
        TR->>REG: register challenger, set @challenger
        CJ->>GATE: champion vs challenger on fixed holdout
        alt gate fails
            GATE-->>CJ: passed=false, champion unchanged
        else gate passes
            CJ->>SH: score recent traffic with both models
            alt agreement too low
                SH-->>CJ: hold for a human
            else shadow healthy
                CJ->>REG: routing row -> canary at 5%
                loop 5% → 25% → 50% → 100%
                    CJ->>LAD: evaluate window
                    LAD->>LAD: error rate? recall drop? agreement?
                    alt harm proven
                        LAD->>REG: rollback() -> @previous_champion
                    else healthy
                        LAD->>REG: next alias/routing step
                    end
                end
                LAD->>REG: promote() at 100%
                API->>REG: picks up the new @champion without a restart
            end
        end
    end
```

### Why each gate exists

| gate | protects against |
|---|---|
| `should_retrain` (share ≥ 0.3, concept drift, cooldown, cap) | retraining on noise, and retraining in a loop |
| quality gate on the **fixed holdout** | a challenger that is worse on data neither model has seen |
| shadow agreement | a challenger whose behaviour nobody understands |
| shadow probability-shift check | a *scoring bug* rather than a better model (this is exactly what ADR-001 looked like) |
| canary error rate | breaking requests |
| canary measured recall | worse decisions |
| canary agreement | ambiguity — hold, do not roll back |

---

## 6. Hexagonal shape

The domain never imports FastAPI, MLflow, SQLite or Evidently.

```mermaid
flowchart LR
    subgraph domain["Domain — pure, no I/O"]
        S[schema.py]
        E[evaluate.py<br/>evaluate, compare_models]
        R[routing.py<br/>bucket, route]
        D[decision.py<br/>should_retrain]
        O[orchestration.py<br/>canary_verdict]
    end
    subgraph ports["Ports — Protocols"]
        PS[PredictionStore]
        PR[Predictor]
    end
    subgraph adapters["Adapters — swap without touching the domain"]
        SQ[SQLiteStore]
        PG[PostgresStore]
        ML[MLflow registry]
        EV[Evidently reports]
        AS[Async writer]
    end

    E --> PR
    D --> PS
    O --> PR
    SQ -.implements.-> PS
    PG -.implements.-> PS
    AS -.wraps.-> SQ
    ML -.satisfies.-> PR
    EV -.feeds.-> D
```

`PredictionStore` has two adapters (`SQLiteStore`, `PostgresStore`) selected by
`make_store()`. `Predictor` is satisfied by any estimator with `predict`, so the
gate and the shadow check are testable with a three-line stub — see
`tests/unit/test_orchestration.py`.

---

## 7. Data flow around drift

```mermaid
flowchart TB
    CSV[bootstrap CSV / synthetic] --> REF[reference.parquet<br/>7000 rows]
    API[served requests] --> LOG[(prediction log)]
    FB[POST /v1/feedback] --> LOG
    REF --> DD[data drift<br/>PSI + Jensen-Shannon]
    LOG --> DD
    REF --> PD[prediction drift<br/>PSI on probabilities]
    LOG --> PD
    LOG --> CD[concept drift<br/>rolling recall vs champion baseline]
    REF --> CD
    DD --> DEC{should_retrain}
    PD --> DEC
    CD --> DEC
    DEC -->|trigger| RT[retrain]
    LOG -->|labelled rows| RT
```

**Concept drift is the reason the label loop exists.** A model can be perfectly
calibrated against the old world while the world's labelling has changed; only
measured recall on labelled traffic shows it. Measured in this repo: live recall
**0.175** against a **0.384** baseline while data drift was **0.000**.

---

## 8. Deployment

```mermaid
flowchart LR
    subgraph dev["overlays/dev (kind)"]
        D1[1 replica, small limits<br/>monitor every 10 min]
    end
    subgraph prod["overlays/prod"]
        P1[3 replicas + HPA<br/>Postgres, TLS ingress, PDB minAvailable 2]
    end
    BASE[base/<br/>deployment, service, configmap,<br/>3 CronJobs, PDB, NetworkPolicy, PVCs] --> dev
    BASE --> prod
```

Manifests are checked against the code by `tests/unit/test_k8s_manifests.py`:
every probe path must exist in the OpenAPI schema, and every CronJob command must
be a real CLI subcommand.

---

## 9. Deliberate omissions

| not used | why | what it would cost |
|---|---|---|
| Redis for rollout state | one row + a TTL cache is enough for a single cluster; the DB is already a dependency | an extra stateful service to operate |
| Kafka for the prediction log | the log is a table, not a stream, at this volume | a cluster to run and monitor |
| Feature store | 13 columns, one source of truth in `src/schema.py` | a service whose consistency you must then maintain |
| Prometheus Python client | `/metrics` is a hand-written text endpoint with 6 counters | a dependency that duplicates what 100 lines already do |
| Argo Rollouts | the canary lives in the app, so it works on a laptop | a controller that only exists on a cluster |

Each of these is the right call at this scale and the wrong call at ten times the
traffic; `docs/DECISIONS.md` records the reasoning so the trade-off is visible
rather than accidental.

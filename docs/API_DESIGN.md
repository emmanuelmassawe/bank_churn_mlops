# API design

Base URL `/v1`. Legacy `/predict`, `/health` and `/` are **deprecated aliases**
that still work — no client was ever forced to migrate (verified by
`tests/test_api.py`).

---

## 1. Endpoints

| method | path | purpose | auth |
|---|---|---|---|
| `POST` | `/v1/predict` | score 1..N customers | none |
| `POST` | `/v1/predict/batch` | explicit batch, capped at `MAX_BATCH_ROWS=1000` | none |
| `POST` | `/v1/feedback` | attach the real outcome to a `request_id` | none |
| `GET` | `/v1/model-info` | champion/challenger metadata | none |
| `GET` | `/v1/admin/rollout` | current routing (mode, canary %) | `X-Admin-Token` |
| `POST` | `/v1/admin/rollout` | set shadow/canary mode | `X-Admin-Token` |
| `POST` | `/v1/admin/reload` | re-read the registry without a restart | `X-Admin-Token` |
| `GET` | `/healthz` | liveness — process is up | none |
| `GET` | `/readyz` | readiness — **a model is loaded** | none |
| `GET` | `/metrics` | Prometheus text format | none |
| `GET` | `/` , `/health`, `/predict` | deprecated aliases | none |
| `GET` | `/ui/` | bundled demo frontend | none |

**Why `/readyz` is separate from `/healthz`:** a pod whose registry lookup failed
is alive but useless. Readiness pulls it out of the load balancer; liveness would
restart it in a loop for a fault that restarting cannot fix.

**Why the admin routes need a token at all:** a `canary_percent` is a production
switch. Without `ADMIN_TOKEN` set, they return **503** rather than being open —
fail closed, not open.

The header is **`X-Admin-Token`**, not `Authorization: Bearer`. A bearer token is
a different scheme and is rejected with 403; `tests/unit/test_contracts.py`
asserts both, including that an unset token disables the routes (503) rather than
opening them.

---

## 2. Predict

```http
POST /v1/predict
Content-Type: application/json

{"data": [{"CreditScore": 619, "Geography": "France", "Gender": "Female",
           "Age": 42, "Tenure": 2, "Balance": 0.0, "NumOfProducts": 1,
           "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 101348.88,
           "Satisfaction Score": 3, "Card_Type": "DIAMOND", "Point_Earned": 464}]}
```

```json
{
  "status": "success",
  "model_version": "6",
  "predictions": [
    {"request_id": "6f1a…", "customer_index": 0, "prediction": 0,
     "probability": 0.0421, "label": "not_churn", "model_version": "6",
     "served_by": "champion"}
  ]
}
```

| field | why it exists |
|---|---|
| `request_id` | the join key for `/v1/feedback`; generated server-side, echoed back |
| `probability` | the model's real `predict_proba`, not a class label (ADR-001) |
| `served_by` | `champion`, `challenger` or `shadow` — makes the canary visible in the response and in the log |
| `model_version` | traceability: which registry version produced this number |

**One `request_id` per request, not per row.** Feedback arrives per customer, so
`customer_index` disambiguates; the log stores one row per customer with a
`{request_id}-{index}` key.

**`customer_index` is 1-based** — `[1, 2, 3]` for a three-row request. That was
the pre-`/v1` behaviour and `tests/test_api.py` asserts it, so it is a frozen
part of the contract: changing it would silently renumber every customer for any
client using the field as a row key. `tests/unit/test_contracts.py` pins it and
also asserts `/predict` and `/v1/predict` agree, so the two cannot drift.

---

## 3. Feedback — the label loop

```http
POST /v1/feedback   {"request_id": "6f1a…", "actual": 1}
→ {"status": "ok", "request_id": "6f1a…", "stored": true}
```

This endpoint is what makes concept drift detectable at all: without labels, a
model can be perfectly calibrated to a world that no longer exists. `stored:
false` with **404** means the `request_id` is unknown or too old.

---

## 4. Errors — RFC 7807

Every error, from every route, has the same shape. There are no bare 500s with an
HTML body.

```json
{
  "type": "https://errors/churn/validation",
  "title": "Validation Error",
  "status": 422,
  "detail": "Request body failed validation.",
  "errors": [{"loc": ["body", "data", 0, "Age"], "msg": "Input should be <= 100"}]
}
```

| status | type suffix | when |
|---|---|---|
| 400 | `…/http/400` | malformed JSON |
| 404 | `…/http/404` | unknown `request_id`, unknown path |
| 422 | `…/validation` | Pydantic rejected the payload; `errors[]` says where |
| 429 | `…/http/429` | batch over `MAX_BATCH_ROWS` |
| 503 | `…/http/503` | no model loaded, or admin API disabled |
| 500 | `…/http/500` | anything unhandled — logged with a `request_id`, never with PII |

Validation is the one error with its own `type`; everything else uses
`https://errors/churn/http/{status}`, so a client can branch on `status` alone.

`type` is a URI so a client can branch on it without parsing prose.

---

## 5. Versioning policy

- **`/v1` is additive-only.** New optional fields: fine. Removing or retyping a
  field: a new major version.
- **Deprecated aliases stay.** `/predict` is frozen, not extended: it keeps its
  original response shape (`churn_probability`, etc.) so old clients keep working
  unchanged. New fields appear only under `/v1`.
- **`model_version` is a string.** MLflow returns integers; the API normalises
  them so a client never sees `"6"` in one response and `6` in another.
- **Contract tests.** `tests/integration/test_api_v1.py` and `tests/test_api.py`
  assert both shapes on every run, so a breaking change cannot land quietly.

---

## 6. Validation

Pydantic v2, `extra="forbid"` on every request model.

| rule | reason |
|---|---|
| unknown fields rejected | a typo like `Agee` would otherwise be silently ignored and produce a confident wrong answer |
| `Age` in `[18, 100]` | a negative age is a data bug upstream; failing loudly beats scoring it |
| `Geography`/`Card_Type` from `VALID_CATEGORIES` | an unseen category is not silently one-hot-encoded to all zeros |
| `data` length `>= 1`, batch `<= 1000` | one row per request is the hot path; batches are bounded so one client cannot monopolise a worker |
| integer columns cast to `int64` | the MLflow signature rejects `float64 → int64`; this is why `frame_from_rows` casts |

Every rule in `api/schemas.py` mirrors `src/schema.py`. `tests/unit/test_schema.py`
fails if the two drift apart — one feature set, one definition.

---

## 7. Metrics contract

`/metrics` in Prometheus text format, hand-written (no client library):

```
churn_requests_total{endpoint="predict",served_by="champion"} 568
churn_requests_total{endpoint="predict",served_by="challenger"} 32
churn_predictions_total{label="1",served_by="challenger"} 8
churn_log_queue_depth 103
churn_dropped_logs_total 0
churn_written_logs_total 6820
churn_errors_total{endpoint="predict",status="422"} 3
churn_drift_share 0.444
```

`churn_dropped_logs_total` is the one to alert on: a non-zero value means
monitoring data is being lost by design (ADR-004) and the drift signal is
degrading silently.

---

## 8. What the API deliberately does not do

| not done | why |
|---|---|
| no auth on `/v1/predict` | it is called by an internal service; a bearer token here would be security theatre without mTLS |
| no pagination | there is no list endpoint; batch is bounded instead |
| no `/v1/predict` streaming | single-row requests already return in ~18 ms |
| no gRPC | the client base is one bank app over JSON; gRPC would add a second contract to keep in sync |
| no built-in rate limiting | done at the ingress; the app-level batch cap is the only limit that must be enforced in-process |

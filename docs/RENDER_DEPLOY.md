# Deploying to Render

The API runs at https://bank-churn-mlops-2jk5.onrender.com. `render.yaml` in the
repository root defines the service; this file is the dashboard steps, because
applying a Blueprint is a manual action.

## Apply the blueprint

1. Render Dashboard → **New +** → **Blueprint**
2. Pick this repository and branch
3. Render reads `render.yaml` and shows: 1 web service (Docker), 1 disk (1 GB)
4. **Apply**

The first deploy takes several minutes: it installs the pinned requirements,
then `scripts/bootstrap_model.py` generates the dataset and trains a first
champion. Watch the log for:

```
INFO no dataset at /data/customer-churn-Records.csv; generating the synthetic set
INFO training a first champion (this runs once per empty registry)
INFO champion bootstrapped
```

Later boots skip all of it (`registry already has a champion; nothing to do`,
about four seconds).

## If the service already exists

A Blueprint that adds a variable does not remove one that the service already
has. If the deploy still reports a DagsHub 401 after applying it, the old value
is still in place:

1. Service → **Environment** → find `MLFLOW_TRACKING_URI`
2. Set it to `sqlite:////data/mlflow.db` (or delete it and re-apply the blueprint)
3. **Save** — Render redeploys automatically

Check it took: `/health` should stop mentioning DagsHub. `/readyz` returns 200
only once a model is loaded.

## Verify

```bash
curl https://<service>.onrender.com/healthz     # {"status":"alive"}
curl https://<service>.onrender.com/readyz      # {"status":"ready","champion_version":"1",...}
curl https://<service>.onrender.com/v1/model    # {"champion":{"loaded":true,...}}
```

`/readyz` is the one that matters: it is 503 until a model is loaded. A service
that answers `/healthz` and 503s on `/readyz` is running but cannot predict —
that is exactly the state this deploy was in before the bootstrap existed.

## Settings that are not optional

| Variable | Value | Why |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:////data/mlflow.db` | A remote URI needs credentials; without them every alias lookup is a 401 |
| `SQLITE_PATH` | `/data/monitoring/predictions.db` | Outside `/data` the prediction log dies on redeploy and drift never accumulates |
| `DATA_PATH` | `/data/customer-churn-Records.csv` | Same |
| `WEB_CONCURRENCY` | `1` | Two workers each bootstrap a champion into one sqlite file |

The disk is what makes the registry survive. Without it Render's filesystem is
ephemeral and the champion is retrained on every cold start — a working service
that quietly forgets everything.

## Using DagsHub instead

If you want the registry on DagsHub, set all three:

```
MLFLOW_TRACKING_URI=https://dagshub.com/<user>/<repo>.mlflow
MLFLOW_TRACKING_USERNAME=<user>
MLFLOW_TRACKING_PASSWORD=<token>
BOOTSTRAP_MODEL=0
```

`BOOTSTRAP_MODEL=0` because the registry already holds the model — bootstrapping
would train a local one and mask a broken DagsHub connection behind a model that
appears to work. If the token is wrong, `setup_mlflow()` now logs a warning
naming the missing credentials at start-up rather than letting a bare 401 appear
on the first request.

## Free tier

The free instance sleeps after inactivity; the first request afterwards takes
about a minute to wake. That is a cold start, not a failure. The disk and the
registry survive it.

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

## Using DagsHub as the registry

Your DagsHub repo `emmanuelmassawe200/bank_churn_mlops` holds **two** registered
models, and they are easy to confuse:

| Registered model | Versions | `champion` alias | This API uses it? |
|---|---|---|---|
| `bank-churn-model` (hyphens) | 1 | **none** | **yes** — this is `MODEL_NAME` |
| `" bank_churn_mlops"` (underscores, **leading space**) | 1, 2, 3 | **version 3** | no |

If you set the alias on `bank_churn_mlops`, nothing changes: the API never asks
for that model. MLflow does not normalise registry names, so
`bank_churn_mlops`, ` bank_churn_mlops` and `bank-churn-model` are three
different models. Paste names; do not retype them.

There are two ways to make the two agree — pick one.

**Option A — point the API at the model you promoted.** Set `MODEL_NAME` to the
underscored name **exactly**, including the leading space, quoting it in the
Render dashboard:

```
MODEL_NAME=" bank_churn_mlops"
```

The alias already exists, so this needs no registry write. The catch is that the
name carries a stray space, which is fragile to paste and easy to lose on a
later edit.

**Option B — promote the model the API already expects** (recommended, because
it cleans up the mismatch instead of encoding it):

```bash
python -c "
import mlflow
from mlflow import MlflowClient
mlflow.set_tracking_uri('https://dagshub.com/emmanuelmassawe200/bank_churn_mlops.mlflow')
c = MlflowClient()
c.set_registered_model_alias('bank-churn-model', 'champion', 1)
print(c.get_model_version_by_alias('bank-churn-model', 'champion'))
"
```

Then leave `MODEL_NAME` unset. Whichever you choose, the same token must have
**write** scope.

Two separate things stop the model from being served, and both are configuration.

### 1. The tracking URI is missing its suffix

| | |
|---|---|
| What the DagsHub UI copies | `https://dagshub.com/emmanuelmassawe200/bank_churn_mlops` |
| What MLflow needs | `https://dagshub.com/emmanuelmassawe200/bank_churn_mlops.mlflow` |

Without `.mlflow`, MLflow treats the URL as a plain web endpoint. Registry calls
land on DagsHub's web app, which replies **401** with a body about browser
tokens — so a wrong URL looks exactly like wrong credentials. `setup_mlflow()`
now appends the suffix, but set it correctly anyway: the deployed service runs
whatever is in the dashboard until it is redeployed on this code.

### 2. Version 1 has no `champion` alias

The API loads `models:/bank-churn-model@champion`. On DagsHub, `bank-churn-model`
has one version and its **Aliases column is empty** — the `champion` alias that
does exist sits on the *other* model. So the lookup fails even with valid
credentials and a correct URI.

You can recognise this one from the 503 body without opening DagsHub. MLflow
reports a missing alias as `INVALID_PARAMETER_VALUE`, and a missing *model* as
`RESOURCE_DOES_NOT_EXIST` — so if the message says **`INVALID_PARAMETER_VALUE`**,
the registry was reached, the model is there, and it was simply never promoted:

Fix it from the repo root, with a token that has write access:

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/emmanuelmassawe200/bank_churn_mlops.mlflow
export MLFLOW_TRACKING_USERNAME=emmanuelmassawe200
export MLFLOW_TRACKING_PASSWORD=<your DagsHub token>

python -c "
import mlflow
from mlflow import MlflowClient
mlflow.set_tracking_uri('$MLFLOW_TRACKING_URI')
c = MlflowClient()
c.set_registered_model_alias('bank-churn-model', 'champion', 1)
c.set_registered_model_alias('bank-churn-model', 'challenger', 1)
print(c.get_model_version_by_alias('bank-churn-model', 'champion'))
"
```

The token needs **write** scope: setting an alias is a registry mutation. A
read-only token fails here.

### 3. Environment variables on the Render service

| Key | Value |
|---|---|
| `MLFLOW_TRACKING_URI` | `https://dagshub.com/emmanuelmassawe200/bank_churn_mlops.mlflow` |
| `MLFLOW_TRACKING_USERNAME` | `emmanuelmassawe200` |
| `MLFLOW_TRACKING_PASSWORD` | the token (mark it **secret** in Render) |
| `BOOTSTRAP_MODEL` | `1` (the default — you do not need to set it) |

**Leave `BOOTSTRAP_MODEL` at `1`.** It is what lets the service repair itself:
on a cold start it finds the registered versions, sees that none of them carries
`@champion`, and adopts the newest one — one alias write, no retraining. With it
set to `0` the service boots, reports the missing alias accurately in `/health`,
and then sits there until a human runs a command.

The one thing it will not do is **train**. If the registry is unreachable or the
token is read-only, adoption fails, the failure is logged with its real cause,
and the container still boots so `/readyz` can report it. Nothing is ever
silently replaced by a locally trained model.

### Verify

```bash
curl https://<service>.onrender.com/health    # "status": "ok", "model_loaded": true
curl https://<service>.onrender.com/readyz    # {"status":"ready","champion_version":"1"}
```

If `/health` still reports 401, the token lacks write access or the URI is
missing `.mlflow` — the message now says which.

### sqlite is still the simpler option

DagsHub needs three variables, a write-scoped token and an alias set by hand.
The local registry needs one variable and no account:

```
MLFLOW_TRACKING_URI=sqlite:////data/mlflow.db
```

and the container trains a first champion on boot. The trade is that the model
lives on one disk instead of in a registry you can browse, and a second
replica could not see it — which is exactly why the Kubernetes manifests mount
the registry instead of bootstrapping.

## Free tier

The free instance sleeps after inactivity; the first request afterwards takes
about a minute to wake. That is a cold start, not a failure. The disk and the
registry survive it.

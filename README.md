# bank_churn_mlops
Complete MLOps System: Bank Customer Churn Prediction with Prefect, MLFlow, FastAPI, Docker &amp; CI/CD

# Bank Customer Churn Prediction — End-to-End MLOps Pipeline

[![CI](https://img.shields.io/github/actions/workflow/status/emmanuelmassawe/bank_churn_mlops/ci.yml?branch=main&label=CI&logo=github-actions)](https://github.com/emmanuelmassawe/bank_churn_mlops/actions)
[![CT](https://img.shields.io/github/actions/workflow/status/emmanuelmassawe/bank_churn_mlops/ct.yml?branch=main&label=CT&logo=github-actions)](https://github.com/emmanuelmassawe/bank_churn_mlops/actions)
[![Docker Pulls](https://img.shields.io/docker/pulls/emmanuely2000/bank-churn-api?logo=docker)](https://hub.docker.com/r/emmanuely2000/bank-churn-api)
[![MLflow](https://img.shields.io/badge/MLflow-tracked-blue?logo=mlflow)](https://dagshub.com/emmanuelmassawe200/bank_churn_mlops)
[![Python](https://img.shields.io/badge/python-3.11-blue?logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A production-grade MLOps system that predicts bank customer churn — built with the full lifecycle in mind: data versioning, experiment tracking, automated training, model serving, containerization, and CI/CD.

---

## Required secrets

CI needs **nothing** — it is offline and runs on a fork PR with no credentials.
That is deliberate. CD and the optional integrations need these, set under
*Settings → Secrets and variables → Actions*:

| Secret | Used by | Required | What it is |
|---|---|---|---|
| `GITHUB_TOKEN` | `cd.yml` | automatic | Provided by GitHub; pushes the image to GHCR and attests provenance. |
| `KUBECONFIG_STAGING` | `cd.yml` | only if you have a cluster | Base64 of a kubeconfig with write access to the staging cluster. |
| `KUBECONFIG_PRODUCTION` | `cd.yml` | only if you have a cluster | Same, for production. Only used on a `v*` tag or a manual dispatch. |
| `MLFLOW_TRACKING_USERNAME` | `ct.yml`, runtime | only for DagsHub/remote MLflow | Basic-auth user for the tracking server. |
| `MLFLOW_TRACKING_PASSWORD` | `ct.yml`, runtime | only for DagsHub/remote MLflow | Token/password for the tracking server. |
| `ADMIN_TOKEN` | runtime | yes, for admin API | Bearer token for `/v1/admin/*`. Without it those routes return 503 rather than being open. Set it in the cluster Secret, not here. |

### Yes, this clones and runs with no secrets at all

There is no cluster to deploy to, so deploys are **skipped, not failed**. Set the
repository *variable* `DEPLOY_ENABLED=true` (Settings → Secrets and variables →
Actions → Variables) when you do have one; until then `cd.yml` builds the image,
scans it, and stops — a green pipeline that means something.

A manually dispatched run always attempts the deploy, with a `dry_run` option
that stops after the scan. So the full path is reachable and testable either way.

The deploy renders the overlay with `kubectl kustomize` into `/tmp` and pins the
image by digest there. It never edits `k8s/`; `kustomize edit` is not installed on
the runner and would leave the checkout pinned to a digest that exists only in
that run.

Locally, copy `.env.example` to `.env`; nothing is read from a committed file.

> These are the only secrets the repository references. A test
> (`tests/unit/test_workflows.py`) fails if a workflow starts using one that is
> not documented in this table.


---

## What this system does

A churn model that notices when it has gone stale, retrains itself, and proves the
new model is better before a customer sees it — or refuses to and keeps serving
the old one.

```
drift detected → retrain → quality gate → shadow → canary 5→25→50→100% → promote
                                                                ↘ regression → auto-rollback
```

- **Hot path** (milliseconds): validate → predict → log. Never waits for a retrain.
- **Cold path** (scheduled): drift → decide → retrain → gate → shadow → canary.

The result that justifies the design: **concept drift detected with data drift at
0.000** — inputs unchanged, live recall fallen from 0.384 to 0.175. A monitor that
only watches inputs would have reported "all clear" while the model missed most of
the customers about to leave.

## Documentation

| document | for |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | C4 diagrams, the retrain sequence, hexagonal shape |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | 10 ADRs, each with the measurement that decided it |
| [`RUNBOOK.md`](RUNBOOK.md) | what to do when it breaks, at 3 a.m. |
| [`docs/API_DESIGN.md`](docs/API_DESIGN.md) | endpoints, contracts, versioning policy |
| [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) | measured latency, and the 13.5x fix |
| [`docs/COST.md`](docs/COST.md) | $0.000000071 per prediction; what actually costs money |
| [`docs/DEMO.md`](docs/DEMO.md) | a 12-minute walkthrough |
| [`docs/MWONGOZO_SW.md`](docs/MWONGOZO_SW.md) | the full guide in Swahili |
| [`docs/VERIFICATION.md`](docs/VERIFICATION.md) | every claim with the command and its output |
| [`docs/INTERVIEW_NOTES.md`](docs/INTERVIEW_NOTES.md) | the bugs, the trade-offs, what I would not claim |

## Honest limits

Stated here rather than buried, because a portfolio project that only claims
successes is not evidence of engineering judgement:

- **Docker, kubectl and kind were not available** in the environment this was
  built in. The Kubernetes manifests are statically checked (probe paths must
  exist in the OpenAPI schema; CronJob commands must be real CLI subcommands) but
  have **never been applied to a real cluster**. `docs/VERIFICATION.md` marks
  every such step `NOT RUN HERE`.
- **The data is synthetic.** It has the same shape as the customer-churn dataset,
  but the metrics validate the pipeline, not the modelling.
- **Performance was measured on 2 vCPU.** The shape of the curve transfers; the
  absolute numbers do not.


---

## Why I Built This

Churn prediction is one of those problems that sounds simple on paper but gets messy the moment you leave the notebook. I wanted to go beyond training a model and actually understand what it takes to build something that could run reliably in a real environment — versioned data, reproducible training, a real serving layer, and automated deployment.

This project covers the entire journey from raw CSV to a containerized REST API with a CI/CD pipeline pushing updated images to Docker Hub on every commit.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TRAINING PIPELINE                            │
│                                                                     │
│   ┌──────────┐    ┌──────────────┐    ┌─────────────────────────┐  │
│   │  DagsHub │    │   Prefect    │    │  MLflow Model Registry  │  │
│   │  (DVC)   │───▶│  Training    │───▶│  (hosted on DagsHub)    │  │
│   │  Data    │    │  Flow        │    │                         │  │
│   └──────────┘    └──────────────┘    └────────────┬────────────┘  │
└──────────────────────────────────────────────────── │ ─────────────┘
                                                      │ Production model
┌─────────────────────────────────────────────────────▼───────────────┐
│                          SERVING LAYER                              │
│                                                                     │
│   ┌──────────────┐    ┌──────────────┐    ┌────────────────────┐   │
│   │   Browser /  │    │   FastAPI    │    │   Docker           │   │
│   │   Frontend   │◀───│   REST API   │◀───│   Container        │   │
│   │  (HTML/JS)   │    │   /predict   │    │   emmanuely2000/   │   │
│   └──────────────┘    └──────────────┘    │   bank-churn-api   │   │
│                                           └────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼─────────────────────────────────┐
│                          CI/CD PIPELINE                             │
│                                                                     │
│        GitHub Push ──▶ GitHub Actions ──▶ Build ──▶ Docker Hub     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Stack

| Layer | Tool | Purpose |
|---|---|---|
| Data versioning | DVC + DagsHub | Track dataset versions alongside code |
| Orchestration | Prefect | Run and monitor the training flow |
| ML framework | scikit-learn Pipeline | Bundle preprocessing + classifier into one artifact |
| Experiment tracking | MLflow on DagsHub | Log params, metrics, and register models |
| Serving | FastAPI + uvicorn | REST API for real-time predictions |
| UI | HTML / CSS / JS | Browser-based form to interact with the API |
| Containerization | Docker | Reproducible, portable runtime |
| Registry | Docker Hub | Versioned image storage |
| CI/CD | GitHub Actions | Automated test → build → push on every commit |

---

## Model Performance

**Algorithm:** Random Forest Classifier inside a scikit-learn Pipeline

The pipeline bundles preprocessing and classification as a single serializable object — one artifact logged, one artifact loaded, one artifact served.

| Metric | Score |
|---|---|
| Accuracy | 84.0% |
| F1-score (weighted) | 63.1% |


Top churn predictors:Age → Number of products → Balance → Geography → Active membership status



## Project Layout

```
bank-churn-mlops/
├── src/
│   ├── config.py          # MLflow + DagsHub config
│   ├── pipeline.py        # sklearn Pipeline definition
│   ├── train_flow.py      # Prefect training flow
│   └── evaluate.py        # Metric helpers
├── api/
│   └── app.py             # FastAPI application
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── tests/
│   ├── test_api.py
│   └── test_pipeline.py
├── .github/
│   └── workflows/
│       └── ci-cd.yml
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

**Run with Docker**

```bash
docker pull emmanuely2000/bank-churn-api:latest

docker run -d -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=<your-mlflow-uri> \
  -e MLFLOW_TRACKING_USERNAME=<username> \
  -e MLFLOW_TRACKING_PASSWORD=<password> \
  emmanuely2000/bank-churn-api:latest
```

API docs available at [http://localhost:8000/docs](http://localhost:8000/docs)

**Run locally**

```bash
git clone https://github.com/emmanuelmassawe200/bank-churn-mlops.git
cd bank-churn-mlops
pip install -r requirements.txt

# Credentials come from the environment — never hardcoded in the repo
cp .env.example .env    # then fill in your DagsHub values

python -m uvicorn api.app:app --host 0.0.0.0 --port 8000
```

`python api/app.py` also works (it delegates to the same module on port 8000).

Then open **http://localhost:8000/ui/** — FastAPI serves the demo UI itself, from
the same origin, so `POST /predict` just works with no configuration.

### The Render deployment runs the API

https://bank-churn-mlops-2jk5.onrender.com — `/docs` for Swagger, `/ui/` for the
same frontend, `/v1/predict` for the API. `render.yaml` defines it: a Docker
service with a 1 GB persistent disk at `/data`, because the registry, the
prediction log and the dataset must outlive a redeploy.

Two things that bit the first deploy, both now handled:

* **The image ships no model**, which is right for Kubernetes (the registry is
  mounted) and wrong for a single container with ephemeral disk. Nothing
  populated the registry, so `/v1/model` said `"loaded": false` forever. The
  container now runs `scripts/bootstrap_model.py` before serving: it trains a
  first champion only if the registry is empty, and never overwrites a promoted
  one. Set `BOOTSTRAP_MODEL=0` to opt out.
* **`MLFLOW_TRACKING_URI` pointed at DagsHub** without working credentials, so
  every alias lookup returned 401. The blueprint uses the local sqlite registry;
  `setup_mlflow()` now warns at configuration time when a remote URI has no
  credentials, instead of letting it surface as a bare 401 later.

`/healthz` is liveness only (no dependencies). `/readyz` is readiness (503 until a
model is loaded), so Render's health check points at `/healthz` — pointing it at
`/readyz` would restart the service during the bootstrap.

### The Vercel deployment is a UI-only demo

https://bank-churn-mlops-beryl.vercel.app hosts the **form**, not the model.
Submitting it returns *Prediction Unavailable* because there is no API behind
that URL, and pressing the button tells you so.

This is a deployment limitation, not a bug in the app:

| | |
|---|---|
| Vercel serves | `front-end/` as static files (`vercel.json`) |
| Vercel runs | nothing. `api/` is the Python package path, not a function directory |
| The API lives in | the container image / `k8s/`, or your laptop |

The hosted form now calls the Render API by default, so it works as-is. To point
it somewhere else, add one line above the app's `<script>` block:

```html
<script>
  window.CHURN_API_BASE_URL = "https://your-api-host";
</script>
```

and set `ALLOWED_ORIGINS=https://bank-churn-mlops-beryl.vercel.app` on that API
(CORS defaults to `*`, which already allows it).

Why not host the API on Vercel too? The serving path needs fastapi, pydantic,
pandas, numpy, scikit-learn, scipy and mlflow — **238.5 MB measured**, against
Vercel's 500 MB limit for Python functions, so it would fit. But it would boot
with no model: the registry is `mlflow.db`, which is gitignored and empty, and a
function instance cannot hold the ~547 MB of `mlruns/` artifacts. A deploy there
would answer `/readyz` with 503 forever. The container path exists for this
reason.

**Retrain the model**

Training needs the dataset at `data/customer-churn-Records.csv`. It is
**not committed** (`*.csv` is gitignored), so download it first:

```bash
mkdir -p data
# place customer-churn-Records.csv in ./data/
# or point at it directly:
export DATA_PATH=/absolute/path/to/customer-churn-Records.csv

python src/train_flow.py
```

**Run the tests**

```bash
pip install pytest httpx
python -m pytest tests -v
```

The tests stub the MLflow model, so no tracking server or network is required.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API info and status |
| GET | `/health` | Health check and model status |
| POST | `/predict` | Predict churn for one or more customers |
| GET | `/docs` | Interactive Swagger UI |

---

## What I Ran Into

Building this end-to-end exposed a few things that tutorials don't usually warn you about.

**scikit-learn version mismatch** — I trained with scikit-learn 1.8.0 but the Docker base image pulled 1.3.2. The model would load but predictions failed on some estimators. The fix was removing pinned versions from `requirements.txt` and letting pip resolve compatible versions. Lesson: version constraints in ML serving are more fragile than they look.

**Docker and secrets** — Early on I put MLflow credentials directly in the Dockerfile. That bakes them into the image layers and exposes them to anyone who pulls the image. Switched to runtime environment variables via `docker run -e`, which keeps the image clean and shareable. All credentials now come from the environment (`.env` locally, Docker/GitHub Secrets in CI), and CI fails the build if a hardcoded token creeps back in.

**CORS between frontend and API** — Opening `index.html` directly from the filesystem uses `file://` as the origin, which browsers block when making requests to `localhost`. Added `CORSMiddleware` to FastAPI. Simple fix once you know what's causing it.

**MLflow staging confusion** — The API was configured to load the model by stage (`Production`), but the model hadn't been promoted yet and sat at stage `None`. This gave a `RESOURCE_DOES_NOT_EXIST` error with no helpful context. Switched to loading by version number while building out the promotion workflow.

---

## What I'd Add Next

- Model drift detection with Evidently — compare incoming prediction distributions against training data over time
- Scheduled retraining via a Prefect deployment with a weekly cron trigger
- SHAP values on `/predict` responses so the business can see what drove each prediction
- Cloud deployment on GCP Cloud Run or AWS ECS for a public endpoint

---

## Links

- [Docker Hub Image](https://hub.docker.com/r/emmanuely2000/bank-churn-api)
- [MLflow Experiments on DagsHub](https://dagshub.com/emmanuelmassawe200/bank_churn_mlops)

---

## Author

**Emmanuel Massawe**  
[GitHub](https://github.com/emmanuelmassawe200) · [LinkedIn](https://linkedin.com/in/emmanuel-massawe) · [Docker Hub](https://hub.docker.com/u/emmanuely2000)

---

*Built as a portfolio project to demonstrate the full MLOps lifecycle — not just model training.*

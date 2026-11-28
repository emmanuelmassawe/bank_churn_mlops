# Multi-stage build for the churn API.
#
# Why two stages: the wheel stage needs gcc to build anything without a prebuilt
# wheel, but the runtime image must not ship a compiler. The final image runs as
# a non-root user and is roughly half the size of a single-stage build.
#
# The image contains src/, api/ and front-end/ only — no tests, no datasets, no
# MLflow artifacts. The model is pulled from the registry at start-up
# (MODEL_URI / MLFLOW_TRACKING_URI), so a new model never needs a new image.

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
# --prefix installs into a plain directory we can copy wholesale.
RUN pip install --prefix=/install -r requirements.txt


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    PATH="/usr/local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        libgomp1 \
        && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

WORKDIR /app
COPY src/ ./src/
COPY api/ ./api/
# The CronJobs run `python -m src.cli cycle`, and that path imports the Prefect
# flows and the scripts helpers. Without these the monitoring and retraining
# CronJobs would fail at import time inside the cluster.
COPY flows/ ./flows/
COPY scripts/ ./scripts/
COPY front-end/ ./front-end/

# The prediction log and monitoring artifacts are written here; in Kubernetes a
# volume is mounted over it so data survives the pod.
RUN mkdir -p /app/data/monitoring /app/reports \
    && useradd --create-home --shell /usr/sbin/nologin app \
    && chown -R app:app /app
USER app

EXPOSE 8000

# /readyz, not /health: a container that is up but has no model loaded must not
# receive traffic. The legacy /health alias still exists for old clients.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/readyz || exit 1

# Bootstraps a champion when the registry is empty, then serves. The image still
# ships no model: on Kubernetes the registry is mounted and already holds one, so
# this is a no-op there. On a single-container host with ephemeral disk it is the
# difference between a service that can predict and one that answers 503 forever
# (/v1/model showed "loaded": false on the Render deploy).
#
# Set BOOTSTRAP_MODEL=0 to opt out when a registry is provided some other way.
#
# exec form so uvicorn receives SIGTERM directly and can drain in-flight requests
# (the async log writer flushes on lifespan shutdown — see ADR-004).
CMD ["sh", "-c", "if [ \"${BOOTSTRAP_MODEL:-1}\" = \"1\" ]; then python scripts/bootstrap_model.py || exit 1; fi; exec uvicorn api.app:app --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY:-2} --timeout-graceful-shutdown 20"]

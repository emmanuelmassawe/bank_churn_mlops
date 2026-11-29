"""FastAPI application.

Layout
------
* ``/v1/*``      — current API (routers under ``api/v1``)
* ``/predict``, ``/health``, ``/`` — **deprecated aliases**, kept so the
  existing UI and the original 12 tests keep working unchanged.
* ``/healthz``   — liveness, no external dependencies
* ``/readyz``    — readiness: model loaded **and warmed up**
* ``/metrics``   — Prometheus
* ``/ui/``       — bundled static frontend

Hot path rules enforced here: no MLflow call, no synchronous DB write and no
Evidently inside a request. Prediction logging goes through a queue; the
rollout state is cached with a TTL.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.deps import get_registry, get_state, reset_registry
from api.errors import install_error_handlers
from api.inference import warm_up
from api.schemas import HealthResponse, PredictionResponse
from src import config

logger = logging.getLogger("churn.api")


def _tune_for_serving(model) -> object:
    """Set ``n_jobs=1`` on the forest: thread fan-out costs more than it saves.

    Measured on the demo model (100 trees, max_depth 10), one row:
    ``n_jobs=-1`` 28.3 ms vs ``n_jobs=1`` 11.5 ms. The joblib thread pool is
    pure overhead for a single row, and with several uvicorn workers the pools
    also fight over the same cores.
    """
    with contextlib.suppress(Exception):
        estimator = model.get_raw_model() if hasattr(model, "get_raw_model") else model
        estimator.set_params(classifier__n_jobs=1)
        logger.info("serving n_jobs=1 for lower single-row latency")
    return model


def load_models() -> bool:
    """Load champion (+ challenger if present) from the registry.

    Never raises: on failure the app still starts so ``/healthz`` and
    ``/readyz`` can report the reason. Returns True when the champion is warm.
    """
    import mlflow.pyfunc

    from src.train_flow import setup_mlflow

    registry = get_registry()
    try:
        setup_mlflow()
        champion_uri = os.getenv(
            "MODEL_URI", f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}"
        )
        registry.champion = _tune_for_serving(mlflow.pyfunc.load_model(champion_uri))
        registry.champion_version = _as_version(_alias_version(config.CHAMPION_ALIAS))
        registry.loaded_at = time.time()

        try:
            challenger_uri = f"models:/{config.MODEL_NAME}@{config.CHALLENGER_ALIAS}"
            registry.challenger = _tune_for_serving(mlflow.pyfunc.load_model(challenger_uri))
            registry.challenger_version = _as_version(_alias_version(config.CHALLENGER_ALIAS))
        except Exception:
            registry.challenger = None
            registry.challenger_version = None

        registry.warm = warm_up(registry.champion)
        registry.load_error = None
        logger.info(
            "loaded champion=%s challenger=%s warm=%s",
            registry.champion_version,
            registry.challenger_version,
            registry.warm,
        )
        return registry.ready()
    except Exception as exc:
        registry.champion = None
        registry.champion_version = None
        registry.warm = False
        registry.load_error = _explain_load_failure(exc)
        logger.warning("model not loaded: %s", registry.load_error)
        return False


def _known_models_hint(wanted: str) -> str:
    """Return " (registered names: a, b)" — or "" if the registry cannot be read.

    Best effort on purpose: this runs inside an error path, so a second failure
    here must never replace the original message with a confusing one.
    """
    try:
        from src.registry import existing_models

        names = [n for n in existing_models() if n != wanted]
    except Exception:
        return ""
    if not names:
        return ""
    shown = ", ".join(repr(n) for n in names[:5])
    return f" (registered names: {shown})"


def _explain_load_failure(exc: BaseException) -> str:
    """Turn a registry failure into something an operator can act on.

    A bare 401 from a tracking host is the most common way this deploy breaks,
    and the raw message names neither the cause (the tracking URI points at a
    remote server) nor the fix. /readyz and /health both surface this string, and
    it is what the UI shows the user, so it has to carry the next step.
    """
    message = str(exc)
    lowered = message.lower()

    # A missing alias is the most common state of a fresh registry: the model
    # versions exist, but nothing has been promoted. MLflow reports it as
    #   INVALID_PARAMETER_VALUE: Registered model alias champion not found.
    # which names neither the model nor the fix, and reads like a bad request
    # rather than "this model was never promoted".
    # `INVALID_PARAMETER_VALUE` from the registry is, in practice, this one case:
    # the model exists and the alias does not. A missing model reports
    # RESOURCE_DOES_NOT_EXIST instead. Both were confirmed against MLflow 3.18:
    #   models:/probe-model@nosuchalias      -> INVALID_PARAMETER_VALUE
    #   models:/nonexistent-model@champion   -> RESOURCE_DOES_NOT_EXIST
    alias_missing = ("alias" in lowered and "not found" in lowered) or (
        "invalid_parameter_value" in lowered and "alias" not in lowered
    )
    if alias_missing:
        model = os.getenv("MODEL_NAME", config.MODEL_NAME)
        alias = config.CHAMPION_ALIAS
        return (
            f"Model '{model}' exists but has no '@{alias}' alias, so there is "
            "nothing to serve. Promote a version first:\n"
            "  python -m src.cli promote --version 1\n"
            "or set it directly with MlflowClient().set_registered_model_alias("
            f"'{model}', '{alias}', <version>). "
            "Original error: " + message
        )

    # A wrong MODEL_NAME is a different fault with a different fix, and the raw
    # error ("Registered Model with name=X not found") invites the reader to
    # create X rather than to point the API at what they already registered.
    # Listing the names that do exist turns a dead end into a one-line fix.
    model_missing = "resource_does_not_exist" in lowered or (
        "registered model" in lowered and "not found" in lowered
    )
    if model_missing:
        wanted = os.getenv("MODEL_NAME", config.MODEL_NAME)
        return (
            f"No registered model is named '{wanted}' on this tracking server, so "
            "there is nothing to load. Set MODEL_NAME to a name that exists"
            f"{_known_models_hint(wanted)}. Original error: " + message
        )

    if "401" in message or "unauthorized" in lowered or "authentication" in lowered:
        uri = os.getenv("MLFLOW_TRACKING_URI", "")
        host = "the configured tracking server"
        if "dagshub" in uri.lower():
            host = "DagsHub"
        return (
            f"{host} rejected the credentials (401) while reading the champion "
            "alias. Either set MLFLOW_TRACKING_USERNAME and "
            "MLFLOW_TRACKING_PASSWORD for that server, or point "
            "MLFLOW_TRACKING_URI at a local registry "
            "(sqlite:////data/mlflow.db) and let the container train a first "
            "champion on boot. Original error: " + message
        )

    if not os.getenv("MLFLOW_TRACKING_URI"):
        return (
            "MLFLOW_TRACKING_URI is not set, so no registry was contacted. Set it "
            "to sqlite:////data/mlflow.db to use a local registry (a persistent "
            "disk is required, or the model is retrained on every boot). "
            "Original error: " + message
        )

    return message


def _as_version(value) -> str | None:
    """Alias lookups may return ints; the API contract is a string."""
    return None if value is None else str(value)


def _alias_version(alias: str) -> str | None:
    from src.registry import get_alias_versions

    try:
        return get_alias_versions().get(alias)
    except Exception:
        return None


def reload_models() -> bool:
    """Hot reload hook used by ``POST /v1/admin/reload``."""
    return load_models()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the log writer, load models, warm up; flush on shutdown."""
    from api.deps import get_log_writer

    state = get_state()
    state.log_writer = get_log_writer()
    state.log_writer.start()

    if os.getenv("SKIP_MODEL_LOAD", "").lower() in {"1", "true", "yes"}:
        logger.info("SKIP_MODEL_LOAD set; deferring model load")
    else:
        load_models()

    from src.monitoring.metrics import set_drift_metrics, set_model_info

    set_model_info(config.MODEL_NAME, get_registry().champion_version)
    set_drift_metrics(0.0, 0.0)
    yield

    # Graceful shutdown: flush buffered predictions before exiting.
    try:
        state.log_writer.stop()
        logger.info("log writer flushed on shutdown: %s", state.log_writer.stats())
    except Exception:
        logger.exception("failed to flush log writer on shutdown")
    reset_registry()


app = FastAPI(
    title="bank-churn-mlops",
    description="Bank churn prediction with drift detection and automated retraining",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
install_error_handlers(app)


@app.middleware("http")
async def correlation_and_timing(request: Request, call_next):
    """Propagate/generate X-Request-ID and expose Server-Timing + model version."""
    request_id = request.headers.get("X-Request-ID") or os.urandom(16).hex()
    request.state.request_id = request_id
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    response.headers["X-Request-ID"] = request_id
    version = get_registry().champion_version
    if version:
        response.headers["X-Model-Version"] = str(version)
    timing = getattr(request.state, "server_timing", None)
    server_timing = timing or f"total;dur={elapsed_ms:.2f}"
    response.headers["Server-Timing"] = server_timing
    return response


# --- v1 routers ------------------------------------------------------------
from api.v1 import admin, feedback, predict, system  # noqa: E402

app.include_router(predict.router, prefix="/v1")
app.include_router(feedback.router, prefix="/v1")
app.include_router(admin.router, prefix="/v1")
app.include_router(system.router)

# --- static UI -------------------------------------------------------------
_FRONTEND_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "front-end"
)
if os.path.isdir(_FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=_FRONTEND_DIR, html=True), name="ui")


# --- health / readiness ----------------------------------------------------
@app.get("/healthz", tags=["system"])
def healthz() -> dict:
    """Liveness: no external dependency, never fails while the process runs."""
    return {"status": "alive"}


@app.get("/readyz", tags=["system"])
def readyz():
    """Readiness: model loaded and warmed up."""
    registry = get_registry()
    if not registry.ready():
        from api.errors import problem

        return problem(
            503,
            "Not Ready",
            registry.load_error or "model not loaded",
            type_="https://errors/churn/not-ready",
        )
    return {
        "status": "ready",
        "champion_version": registry.champion_version,
        "challenger_version": registry.challenger_version,
    }


@app.get("/metrics", tags=["system"])
def metrics():
    """Prometheus exposition."""
    from fastapi.responses import Response

    from src.monitoring import metrics

    state = get_state()
    if state.log_writer is not None:
        stats = state.log_writer.stats()
        metrics.set_gauge("churn_written_logs_total", stats["written_total"])
        metrics.set_gauge("churn_log_queue_depth", stats["queue_depth"])
        metrics.set_gauge("churn_dropped_logs_total", float(stats["dropped_logs_total"]))
    return Response(content=metrics.render_latest(), media_type="text/plain; version=0.0.4")


# --- legacy endpoints (kept for the UI + existing tests) -------------------
@app.get("/", tags=["legacy"])
def home() -> dict:
    return {
        "message": "🏦 Bank Churn Prediction API",
        "status": "running ✅",
        "docs": "Go to /docs for Swagger UI",
        "ui": "/ui/ (if the frontend is bundled)",
        "api": "v1 available under /v1",
    }


@app.get("/health", response_model=HealthResponse, tags=["legacy"])
def health() -> HealthResponse:
    """Deprecated alias of ``/readyz``; kept for the UI and old clients."""
    registry = get_registry()
    healthy = registry.ready()
    return HealthResponse(
        status="ok ✅" if healthy else "degraded ⚠️",
        model_loaded=registry.champion is not None,
        model_name=config.MODEL_NAME,
        model_stage=str(registry.champion_version or ""),
        model_uri=os.getenv("MODEL_URI", f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}"),
        error=registry.load_error,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["legacy"])
def predict_legacy(payload: dict, request: Request) -> dict:
    """Deprecated alias of ``/v1/predict``.

    Accepts the original ``{"data": [{CreditScore, ...}]}`` body and returns the
    original response shape plus additive fields, so nothing that worked before
    breaks.
    """
    from api.deps import get_registry
    from api.schemas import PredictRequest
    from api.v1.predict import predict as predict_v1

    try:
        parsed = PredictRequest(**payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    # Call the v1 handler directly; Depends() defaults are not resolved on a
    # plain function call, so the registry is passed explicitly.
    response = predict_v1(parsed, request, _NoopBackgroundTasks(), registry=get_registry())
    return {
        "status": "success",
        "predictions": [
            {
                "customer_index": p.customer_index,
                "prediction": p.prediction,
                "result": "🚨 Will Churn" if p.prediction == 1 else "✅ Will Stay",
                # additive fields
                "request_id": p.request_id,
                "probability": p.probability,
                "model_version": p.model_version,
            }
            for p in response.predictions
        ],
    }


class _NoopBackgroundTasks:
    """Minimal BackgroundTasks stand-in for the legacy synchronous path."""

    def add_task(self, func, *args, **kwargs) -> None:  # pragma: no cover
        if os.getenv("RUN_SHADOW_INLINE", "").lower() in {"1", "true", "yes"}:
            func(*args, **kwargs)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("api.app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

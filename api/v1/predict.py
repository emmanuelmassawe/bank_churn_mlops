"""Prediction endpoints (v1)."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request

from api.deps import ModelRegistry, get_log_writer, get_registry
from api.inference import frame_from_rows, predict_frame
from api.routing import RolloutStateCache, route
from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictionItem,
    PredictRequest,
    PredictResponse,
)
from src import config
from src.monitoring.store import PredictionRecord
from src.schema import CSV_TO_API

logger = logging.getLogger(__name__)

router = APIRouter(tags=["predict"])


def _registry_cache(request: Request) -> RolloutStateCache:
    cache = getattr(request.app.state, "rollout_cache", None)
    if cache is None:
        from api.deps import get_store

        cache = RolloutStateCache(get_store(), ttl=config.ROLLOUT_STATE_TTL_SECONDS)
        request.app.state.rollout_cache = cache
    return cache


def _serve(
    registry: ModelRegistry,
    cache: RolloutStateCache,
    request_id: str,
) -> tuple[str, Any, str | None]:
    """Pick the serving model. Returns (served_by, model, version)."""
    state = cache.get()
    decision = route(request_id, state)
    if decision == "challenger" and registry.challenger is not None:
        return "challenger", registry.challenger, registry.challenger_version
    if decision == "shadow":
        return "shadow", registry.champion, registry.champion_version
    return "champion", registry.champion, registry.champion_version


def _mirror_shadow(
    registry: ModelRegistry,
    features: list[dict[str, Any]],
    request_id: str,
    log_writer: Any,
) -> None:
    """Run the challenger for comparison only. Never affects the response."""
    if registry.challenger is None:
        return
    try:
        frame = frame_from_rows(features)
        preds, probs, latency = predict_frame(registry.challenger, frame)
        log_writer.log(
            PredictionRecord(
                request_id=f"{request_id}-shadow",
                ts=time.time(),
                served_by="shadow",
                features=features[0],
                model_version=registry.challenger_version,
                churn_probability=probs[0],
                prediction=preds[0],
                latency_ms=latency,
            )
        )
    except Exception:
        logger.warning("shadow inference failed", exc_info=True)


@router.post("/predict", response_model=PredictResponse)
def predict(
    payload: PredictRequest,
    request: Request,
    background: BackgroundTasks,
    registry: ModelRegistry = Depends(get_registry),
) -> PredictResponse:
    """Predict churn for one or more customers."""
    if not registry.ready():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. " + (registry.load_error or ""),
        )

    cache = _registry_cache(request)
    log_writer = get_log_writer()
    started = time.perf_counter()

    # One frame for the whole request, one inference call (never a per-row loop
    # over the model). Rows of a single request share the same routing cohort.
    features = [customer.to_csv_names() for customer in payload.data]
    request_ids = [str(uuid.uuid4()) for _ in features]
    served_by, model, version = _serve(registry, cache, request_ids[0])

    frame = frame_from_rows(features)
    preds, probs, inference_ms = predict_frame(model, frame)
    (time.perf_counter() - started) * 1000.0

    log_writer.log_many(
        [
            PredictionRecord(
                request_id=request_ids[i],
                ts=time.time(),
                served_by="champion" if served_by == "shadow" else served_by,
                features=features[i],
                model_version=version,
                churn_probability=probs[i],
                prediction=preds[i],
                latency_ms=inference_ms / max(1, len(features)),
            )
            for i in range(len(features))
        ]
    )

    if served_by == "shadow":
        background.add_task(_mirror_shadow, registry, features, request_ids[0], log_writer)

    results = [
        PredictionItem(
            request_id=request_ids[i],
            customer_index=i + 1,
            prediction=preds[i],
            probability=round(probs[i], 6),
            label="Will Churn" if preds[i] == 1 else "Will Stay",
            model_version=version,
            served_by=served_by,
        )
        for i in range(len(features))
    ]

    response = PredictResponse(predictions=results, model_version=registry.champion_version)
    total_ms = (time.perf_counter() - started) * 1000.0
    request.state.server_timing = f"preprocess;dur={total_ms:.2f}"
    return response


@router.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(
    payload: BatchPredictRequest,
    request: Request,
    registry: ModelRegistry = Depends(get_registry),
) -> BatchPredictResponse:
    """Vectorised batch prediction (one DataFrame for all rows)."""
    if not registry.ready():
        raise HTTPException(
            status_code=503, detail="Model not loaded. " + (registry.load_error or "")
        )

    if len(payload.data) > config.MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=422,
            detail=f"batch size {len(payload.data)} exceeds maximum {config.MAX_BATCH_ROWS}",
        )

    started = time.perf_counter()
    features = [c.to_csv_names() for c in payload.data]
    frame = frame_from_rows(features)
    preds, probs, inference_ms = predict_frame(registry.champion, frame)

    log_writer = get_log_writer()
    base = uuid.uuid4().hex[:12]
    request_ids = [f"{base}-{i}" for i in range(len(features))]
    now = time.time()
    log_writer.log_many(
        [
            PredictionRecord(
                request_id=request_ids[i],
                ts=now,
                served_by="champion",
                features=features[i],
                model_version=registry.champion_version,
                churn_probability=probs[i],
                prediction=preds[i],
                latency_ms=inference_ms / max(1, len(features)),
            )
            for i in range(len(features))
        ]
    )

    items = [
        PredictionItem(
            request_id=request_ids[i],
            customer_index=i + 1,
            prediction=preds[i],
            probability=round(probs[i], 6),
            label="Will Churn" if preds[i] == 1 else "Will Stay",
            model_version=registry.champion_version,
            served_by="champion",
        )
        for i in range(len(features))
    ]
    total_ms = (time.perf_counter() - started) * 1000.0
    from src.monitoring import metrics

    metrics.inc("churn_requests_total", {"endpoint": "predict_batch", "served_by": "champion"})
    for p_ in preds:
        metrics.inc("churn_predictions_total", {"label": str(p_), "served_by": "champion"})
    metrics.observe_latency(total_ms / 1000.0, {"endpoint": "predict_batch"})
    request.state.server_timing = f"batch;dur={total_ms:.2f}"
    return BatchPredictResponse(
        predictions=items,
        model_version=registry.champion_version,
        n_rows=len(items),
        latency_ms=round(total_ms, 3),
    )


def _csv_to_api_features(features: dict[str, Any]) -> dict[str, Any]:
    """Helper for reports: CSV column names -> API names."""
    return {CSV_TO_API.get(k, k): v for k, v in features.items()}

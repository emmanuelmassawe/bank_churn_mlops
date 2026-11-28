"""Feedback and model-info endpoints (v1)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Request

from api.deps import ModelRegistry, get_registry, get_store
from api.schemas import FeedbackRequest, FeedbackResponse, ModelInfoResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    """Attach the real outcome to a prediction.

    Churn labels arrive weeks later, which is why concept drift is detected
    late. This endpoint is an **upsert**: sending the same label twice is safe.
    """
    from api.deps import get_log_writer

    store = get_store()
    # Label arrives later than the prediction; make sure the log row exists
    # before updating it. This is the cold path, so a synchronous flush is fine.
    try:
        get_log_writer().flush_now()
    except Exception:
        logger.warning("could not flush prediction log before feedback", exc_info=True)
    stored = store.set_feedback(payload.request_id, payload.actual)
    return FeedbackResponse(
        status="success" if stored else "unknown_request_id",
        request_id=payload.request_id,
        stored=stored,
    )


@router.get("/model", response_model=ModelInfoResponse)
def model_info(
    request: Request, registry: ModelRegistry = Depends(get_registry)
) -> ModelInfoResponse:
    """Champion/challenger metadata and current rollout state."""
    info: dict[str, Any] = {
        "champion": None,
        "challenger": None,
        "rollout": None,
    }
    try:
        from src.registry import model_info as registry_info
        from src.train_flow import setup_mlflow

        setup_mlflow()
        info.update(registry_info())
    except Exception as exc:
        logger.warning("registry unavailable: %s", exc)

    if info.get("champion") is None:
        info["champion"] = {
            "name": None,
            "version": registry.champion_version,
            "alias": "champion",
            "loaded": registry.champion is not None,
        }
    if info.get("challenger") is None and registry.challenger is not None:
        info["challenger"] = {
            "version": registry.challenger_version,
            "alias": "challenger",
            "loaded": True,
        }

    cache = getattr(request.app.state, "rollout_cache", None)
    if cache is not None:
        info["rollout"] = cache.get().as_dict()
    return ModelInfoResponse(**info)


@router.get("/predictions/stats")
def prediction_stats() -> dict[str, Any]:
    """Counts used by dashboards and the health of the log pipeline."""
    from api.deps import get_log_writer

    store = get_store()
    stats = store.stats()
    writer = get_log_writer()
    stats.update(writer.stats())
    return stats

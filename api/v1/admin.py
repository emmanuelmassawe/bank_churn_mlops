"""Admin endpoints: rollout control and hot model reload (v1)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from api.deps import ModelRegistry, get_registry, require_admin
from api.routing import RolloutState, RolloutStateCache
from api.schemas import RolloutState as RolloutStateModel

logger = logging.getLogger(__name__)

router = APIRouter(tags=["admin"], dependencies=[Depends(require_admin)])


def _cache(request: Request) -> RolloutStateCache:

    cache = getattr(request.app.state, "rollout_cache", None)
    if cache is None:
        # Share the process-wide cache so orchestration invalidating it is seen
        # here immediately (otherwise a canary change would take a TTL to apply).
        from api.deps import get_rollout_cache

        cache = get_rollout_cache()
        request.app.state.rollout_cache = cache
    return cache


@router.get("/admin/rollout")
def get_rollout(request: Request) -> dict:
    """Current rollout state."""
    return _cache(request).get().as_dict()


@router.post("/admin/rollout")
def set_rollout(request: Request, state: RolloutStateModel) -> dict:
    """Set rollout mode / canary percentage."""
    cache = _cache(request)
    new_state = RolloutState(
        mode=state.mode,
        canary_percent=state.canary_percent,
        challenger_version=state.challenger_version,
        champion_version=get_registry().champion_version,
    )
    try:
        cache.set(new_state)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    logger.info("rollout set: %s", new_state.as_dict())
    return new_state.as_dict()


@router.post("/admin/reload")
def reload_model(registry: ModelRegistry = Depends(get_registry)) -> dict:
    """Re-read the champion (and challenger) from the registry without a restart."""
    from api.deps import reload_models

    ok = reload_models()
    if not ok:
        raise HTTPException(status_code=503, detail=registry.load_error or "reload failed")
    return {
        "status": "reloaded",
        "champion_version": registry.champion_version,
        "challenger_version": registry.challenger_version,
    }

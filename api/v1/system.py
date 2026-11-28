"""Version-agnostic system router (health/metrics live on the app itself)."""

from __future__ import annotations

from fastapi import APIRouter

from src import config

router = APIRouter(tags=["system"])


@router.get("/version")
def version() -> dict:
    """Build + config identity, useful for deploy verification."""
    from src.train_flow import git_sha

    return {
        "api_version": "1.1.0",
        "model_name": config.MODEL_NAME,
        "champion_alias": config.CHAMPION_ALIAS,
        "git_sha": git_sha(),
    }

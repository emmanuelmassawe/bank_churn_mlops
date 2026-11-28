"""MLflow registry operations: aliases as the single source of truth.

Stages are not used — MLflow 3.x deprecated them. Aliases (``champion``,
``challenger``, ``previous_champion``) are the supported mechanism and can be
read with ``models:/<name>@<alias>``.
"""

from __future__ import annotations

import logging

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src import config

logger = logging.getLogger(__name__)


def client() -> MlflowClient:
    """Registry client bound to the configured tracking URI."""
    return MlflowClient()


def _version_of(client_: MlflowClient, alias: str) -> str | None:
    """Return the version an alias points at, or None when there is no such alias.

    Only "alias not found" means None. Swallowing every MlflowException hides a
    401, a missing model name and a network failure behind the same None — which
    is how a permission problem can look like "this model was never promoted".
    """
    try:
        mv = client_.get_model_version_by_alias(config.MODEL_NAME, alias)
        return mv.version
    except MlflowException as exc:
        message = str(exc).lower()
        if "not found" in message and "alias" in message:
            return None
        raise


def get_alias_versions() -> dict[str, str | None]:
    """Return ``{alias: version}`` for champion / challenger / previous_champion."""
    c = client()
    return {
        config.CHAMPION_ALIAS: _version_of(c, config.CHAMPION_ALIAS),
        config.CHALLENGER_ALIAS: _version_of(c, config.CHALLENGER_ALIAS),
        config.PREVIOUS_CHAMPION_ALIAS: _version_of(c, config.PREVIOUS_CHAMPION_ALIAS),
    }


def promote(version: str | None = None, *, alias: str = config.CHALLENGER_ALIAS) -> str:
    """Promote a version to ``champion``, remembering the old one.

    The current champion is moved to ``previous_champion`` first, so rollback is
    a single alias flip rather than a re-deploy.

    Returns:
        The version now serving as champion.
    """
    c = client()
    target = version or _version_of(c, alias)
    if not target:
        raise ValueError(f"No version found for alias @{alias} and none supplied.")

    current = _version_of(c, config.CHAMPION_ALIAS)
    if current and current != target:
        c.set_registered_model_alias(config.MODEL_NAME, config.PREVIOUS_CHAMPION_ALIAS, current)
        logger.info("previous_champion -> %s", current)

    c.set_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS, target)
    logger.info("champion -> %s", target)

    if _version_of(c, config.CHALLENGER_ALIAS) == target:
        c.delete_registered_model_alias(config.MODEL_NAME, config.CHALLENGER_ALIAS)
    return target


def rollback() -> str:
    """Point ``champion`` back at ``previous_champion``.

    **Idempotent.** Calling it twice must not flip forward again. The first
    call moves champion -> previous_champion and records the version it left
    behind in the ``rolled_back_from`` alias. Later calls detect that state and
    do nothing, so a retrying orchestrator cannot oscillate between two models.
    """
    c = client()
    previous = _version_of(c, config.PREVIOUS_CHAMPION_ALIAS)
    if not previous:
        raise ValueError("No @previous_champion alias set; nothing to roll back to.")

    current = _version_of(c, config.CHAMPION_ALIAS)
    if current == previous:
        logger.info("rollback: champion already at %s, nothing to do", previous)
        return previous

    # Remember what we left, without touching previous_champion (so a second
    # call is a no-op rather than a swap).
    if current:
        c.set_registered_model_alias(config.MODEL_NAME, "rolled_back_from", current)
    c.set_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS, previous)
    logger.info("rollback: champion -> %s (was %s)", previous, current)
    return previous


def model_info() -> dict[str, dict | None]:
    """Version, stage-free metadata and metrics for the champion/challenger."""
    c = client()
    out: dict[str, dict | None] = {}
    for alias in (config.CHAMPION_ALIAS, config.CHALLENGER_ALIAS):
        version = _version_of(c, alias)
        if not version:
            out[alias] = None
            continue
        mv = c.get_model_version(config.MODEL_NAME, version)
        run = c.get_run(mv.run_id) if mv.run_id else None
        out[alias] = {
            "name": config.MODEL_NAME,
            "version": version,
            "alias": alias,
            "run_id": mv.run_id,
            "creation_timestamp": mv.creation_timestamp,
            "tags": dict(mv.tags or {}),
            "metrics": dict(run.data.metrics) if run else {},
            "params": dict(run.data.params) if run else {},
        }
    return out

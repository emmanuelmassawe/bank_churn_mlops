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

# MlflowException.error_code normalises to the enum name as a plain string:
#   get_model_version_by_alias(unknown alias) -> "INVALID_PARAMETER_VALUE"
#   get_model_version_by_alias(unknown model) -> "RESOURCE_DOES_NOT_EXIST"
# Comparing the name is what works across mlflow versions; the protobuf constants
# are bare ints and do not compare equal to the string.
_MISSING_CODES = {"INVALID_PARAMETER_VALUE", "RESOURCE_DOES_NOT_EXIST"}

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
        # Two error codes mean "not there", and both are ordinary on a fresh
        # registry: no such alias (INVALID_PARAMETER_VALUE) and no such model
        # (RESOURCE_DOES_NOT_EXIST). Anything else — a 401 in particular — is a
        # real fault and must not be reported as an absent champion.
        if str(exc.error_code) in _MISSING_CODES:
            return None
        raise


def existing_models() -> list[str]:
    """Every registered model name on the tracking server.

    Used only to explain a failure: a wrong ``MODEL_NAME`` is indistinguishable
    from an empty registry until you can see the names that are there. Registry
    names are not normalised — " bank_churn_mlops" and "bank-churn-model" are
    different models, so the leading space has to survive into the message.
    """
    c = client()
    try:
        return [rm.name for rm in c.search_registered_models()]
    except MlflowException:
        return []


def existing_versions() -> list[str]:
    """Version numbers registered for ``config.MODEL_NAME``, newest last.

    Empty when the model has never been registered — that is not an error, it
    just means there is nothing to adopt.
    """
    c = client()
    try:
        versions = c.search_model_versions(f"name='{config.MODEL_NAME}'")
    except MlflowException:
        return []
    return sorted((mv.version for mv in versions), key=int)


def adopt_existing_version() -> str | None:
    """Point ``champion`` at the newest registered version, if there is one.

    A registry can hold a perfectly good model with no alias on it — that is the
    state a model lands in when someone registers it by hand instead of through
    this pipeline, and it is indistinguishable from "no model" to a loader that
    resolves ``models:/<name>@champion``.

    This repairs that state without retraining, so it costs nothing and needs no
    write beyond the one alias. Returns the adopted version, or None when there
    was nothing to adopt or the alias already exists.
    """
    c = client()
    if _version_of(c, config.CHAMPION_ALIAS) is not None:
        return None
    versions = existing_versions()
    if not versions:
        return None

    target = versions[-1]
    c.set_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS, target)
    logger.info("adopted version %s as champion", target)
    return target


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

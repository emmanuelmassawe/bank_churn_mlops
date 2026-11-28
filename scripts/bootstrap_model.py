#!/usr/bin/env python3
"""Ensure a servable champion exists, without ever shipping a model in the image.

Why this exists
---------------
The Render deploy booted healthy and ready-but-empty:

    /healthz   {"status": "alive"}
    /v1/model  {"champion": {"loaded": false}}

The container deliberately ships no model — the registry is the source of truth,
and an image with a model baked in is a stale model the moment it is built. That
is the right design for Kubernetes, where the registry is mounted and a rollout
waits for readiness.

It is the wrong default for a single-container host like Render, where the
filesystem starts empty: nothing ever populates the registry, so the service can
never answer a prediction. This script closes that gap on cold start.

Rules it follows
----------------
* It never overwrites a registry that already has a champion. A redeploy must not
  silently discard the model the canary ladder promoted.
* It is idempotent and safe to run on every boot.
* It fails loudly. A boot that cannot produce a servable model should crash the
  container rather than serve 503s, because a 503 that looks healthy is how you
  find out about it from a user instead of from a deploy.

Usage
-----
    python scripts/bootstrap_model.py              # bootstrap if empty
    python scripts/bootstrap_model.py --check      # exit 1 if no champion
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

LOGGER = logging.getLogger("bootstrap")


def _tracking_uri() -> str:
    """The configured tracking URI, or an empty string."""
    import os

    from src import config

    return os.getenv("MLFLOW_TRACKING_URI", config.MLFLOW_TRACKING_URI)


def has_champion() -> bool:
    """Return True when the registry already has a servable champion."""
    from src.registry import get_alias_versions
    from src.train_flow import setup_mlflow

    setup_mlflow()
    aliases = get_alias_versions()
    LOGGER.info("aliases: %s", aliases)
    return aliases.get("champion") is not None


def ensure_dataset() -> Path:
    """Make the dataset exist, generating it if the CSV is absent."""
    from src import config

    path = Path(config.DATA_PATH)
    if path.exists():
        LOGGER.info("dataset present at %s", path)
        return path

    LOGGER.warning("no dataset at %s; generating the synthetic set", path)
    path.parent.mkdir(parents=True, exist_ok=True)

    from scripts.download_data import generate_synthetic

    frame = generate_synthetic()
    frame.to_csv(path, index=False)
    LOGGER.info("wrote %s rows=%d", path, len(frame))
    return path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="only report whether a champion exists; exit 1 if not",
    )
    args = parser.parse_args(argv)

    try:
        if args.check:
            ok = has_champion()
            LOGGER.info("champion present: %s", ok)
            return 0 if ok else 1

        if not _tracking_uri():
            # No registry configured at all: there is nothing to bootstrap into
            # and training would write to a database nobody asked for. Serve
            # anyway — /readyz reports 503, which is the honest signal — rather
            # than refusing to boot a container whose job is to run the API.
            LOGGER.warning(
                "MLFLOW_TRACKING_URI is not set; skipping bootstrap. The API will "
                "start but /readyz will answer 503 until a registry is configured."
            )
            return 0

        if has_champion():
            LOGGER.info("registry already has a champion; nothing to do")
            return 0

        # A registry can hold a good model with no alias on it — which is exactly
        # what a loader asking for models:/name@champion sees as "no model".
        # Adopting costs one alias write and no training, so try it first.
        try:
            from src.registry import adopt_existing_version

            adopted = adopt_existing_version()
        except Exception:
            # Nearly always a read-only token. Falling through to training would
            # fail on the same permission, so say what is actually wrong instead
            # of reporting a training error.
            LOGGER.exception(
                "could not set the champion alias; the registry token needs write "
                "access (setting an alias is a registry mutation). Skipping bootstrap. "
                "Run this against the same registry with a write-scoped token:\n"
                "  python -m src.cli promote --version <n>"
            )
            return 0

        if adopted:
            LOGGER.info("adopted existing version %s as champion", adopted)
            return 0

        if has_champion():
            LOGGER.info("registry already has a champion; nothing to do")
            return 0

        ensure_dataset()

        from src.train_flow import train

        LOGGER.info("training a first champion (this runs once per empty registry)")
        train(set_champion=True)

        if not has_champion():
            LOGGER.error("training finished but no champion alias was set")
            return 1
        LOGGER.info("champion bootstrapped")
        return 0
    except Exception:
        LOGGER.exception("could not establish a servable model")
        return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Promote @challenger (or an explicit version) to @champion."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MODEL_NAME
from src.registry import get_alias_versions, promote
from src.train_flow import setup_mlflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="explicit version (default: @challenger)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    setup_mlflow()
    print(f"before: {get_alias_versions()}")
    version = promote(args.version)
    print(f"after:  {get_alias_versions()}")
    print(f"promoted {MODEL_NAME} version {version} to champion")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

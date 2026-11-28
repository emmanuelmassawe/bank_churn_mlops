#!/usr/bin/env python3
"""Roll @champion back to @previous_champion."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.registry import get_alias_versions, rollback
from src.train_flow import setup_mlflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    setup_mlflow()
    print(f"before: {get_alias_versions()}")
    version = rollback()
    print(f"after:  {get_alias_versions()}")
    print(f"rolled back to version {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

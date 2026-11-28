#!/usr/bin/env python3
"""Fetch or synthesise the churn dataset.

Two modes:

* **download** — if ``DATA_URL`` (or ``--url``) is set, fetch it. The real
  dataset is *Bank Customer Churn Records* (the Kaggle variant that adds
  ``Complain``, ``Satisfaction Score``, ``Card Type`` and ``Point Earned`` to
  the classic 10k-row file). That file is not publicly hotlinkable, so the
  URL must be supplied by the operator.
* **synthetic** (default) — generate a dataset with exactly the same schema and
  realistic relationships. This is what the demo, tests and CI use, so the
  whole pipeline runs with zero credentials and zero network.

The synthetic generator deliberately makes churn depend on the real drivers
(inactive members, high product counts, low satisfaction, Germany) so that a
model trained on it learns something and drift/retrain demos are meaningful.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from schema import RAW_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("download_data")

DEFAULT_PATH = "data/customer-churn-Records.csv"
DEFAULT_ROWS = 10_000
FIRST_NAMES = [
    "James",
    "Mary",
    "John",
    "Patricia",
    "Robert",
    "Jennifer",
    "Michael",
    "Linda",
    "William",
    "Elizabeth",
    "David",
    "Barbara",
    "Richard",
    "Susan",
    "Joseph",
    "Jessica",
    "Thomas",
    "Sarah",
    "Charles",
    "Karen",
]
LAST_NAMES = [
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Rodriguez",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Wilson",
    "Lee",
]


def generate_synthetic(n_rows: int = DEFAULT_ROWS, seed: int = 42) -> pd.DataFrame:
    """Generate a dataset matching the real schema and churn drivers."""
    rng = np.random.default_rng(seed)

    credit_score = np.clip(rng.normal(650, 97, n_rows), 350, 850).astype(int)
    geography = rng.choice(["France", "Germany", "Spain"], n_rows, p=[0.50, 0.25, 0.25])
    gender = rng.choice(["Male", "Female"], n_rows)
    age = np.clip(rng.normal(39, 10, n_rows), 18, 92).astype(int)
    tenure = rng.integers(0, 11, n_rows)
    balance = np.where(rng.random(n_rows) < 0.36, 0.0, rng.uniform(10_000, 250_000, n_rows))
    num_products = rng.choice([1, 2, 3, 4], n_rows, p=[0.50, 0.46, 0.03, 0.01])
    has_cr_card = rng.integers(0, 2, n_rows)
    is_active = rng.integers(0, 2, n_rows)
    salary = rng.uniform(11, 200_000, n_rows)
    satisfaction = rng.integers(1, 6, n_rows)
    card_type = rng.choice(
        ["SILVER", "GOLD", "PLATINUM", "DIAMOND"], n_rows, p=[0.55, 0.25, 0.15, 0.05]
    )
    point_earned = np.clip(rng.normal(600, 200, n_rows), 100, 1000).astype(int)

    # Latent churn propensity -> probability.
    logit = (
        -2.75
        + 1.15 * (is_active == 0)
        + 1.30 * (num_products >= 3)
        + 0.85 * (satisfaction <= 2)
        + 0.45 * (geography == "Germany")
        + 0.30 * (balance > 120_000)
        + 0.020 * (age - 39)
        - 0.0018 * (credit_score - 650)
        + rng.normal(0, 0.35, n_rows)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    exited = (rng.random(n_rows) < prob).astype(int)

    # A complaint is strongly associated with churn (this is why it leaks).
    complain = np.where(
        exited == 1,
        (rng.random(n_rows) < 0.98).astype(int),
        (rng.random(n_rows) < 0.04).astype(int),
    )

    df = pd.DataFrame(
        {
            "RowNumber": np.arange(1, n_rows + 1),
            "CustomerId": rng.integers(15_000_000, 15_999_999, n_rows),
            "Surname": [f"{rng.choice(LAST_NAMES)}" for _ in range(n_rows)],
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance.round(2),
            "NumOfProducts": num_products,
            "HasCrCard": has_cr_card,
            "IsActiveMember": is_active,
            "EstimatedSalary": salary.round(2),
            "Exited": exited,
            "Complain": complain,
            "Satisfaction Score": satisfaction,
            "Card Type": card_type,
            "Point Earned": point_earned,
        }
    )
    # Keep column order identical to the source file.
    return df[RAW_COLUMNS]


def download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s -> %s", url, dest)
    with urllib.request.urlopen(url, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.getenv("DATA_PATH", DEFAULT_PATH))
    parser.add_argument("--url", default=os.getenv("DATA_URL", ""))
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        choices=["auto", "synthetic", "download"],
        default="auto",
        help="auto: download if a URL is given, else synthesise",
    )
    args = parser.parse_args(argv)

    dest = Path(args.out)
    mode = args.mode
    if mode == "auto":
        mode = "download" if args.url else "synthetic"

    if mode == "download":
        if not args.url:
            logger.error("--mode download requires --url or DATA_URL")
            return 2
        download(args.url, dest)
    else:
        df = generate_synthetic(args.rows, args.seed)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)
        logger.info("wrote %s rows=%d churn_rate=%.3f", dest, len(df), df["Exited"].mean())

    logger.info("dataset ready at %s", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

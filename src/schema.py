"""Single source of truth for the feature schema.

Used by the API, training, monitoring and tests. Changing a feature means
changing it here and nowhere else.
"""

from __future__ import annotations

from typing import Final

# --- Raw columns as they appear in the source CSV -------------------------
RAW_COLUMNS: Final[list[str]] = [
    "RowNumber",
    "CustomerId",
    "Surname",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
    "Complain",
    "Satisfaction Score",
    "Card Type",
    "Point Earned",
]

NUMERIC_FEATURES: Final[list[str]] = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Satisfaction Score",
    "Point Earned",
]

CATEGORICAL_FEATURES: Final[list[str]] = ["Geography", "Gender", "Card Type"]

FEATURES: Final[list[str]] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET: Final[str] = "Exited"

# Dropped before training. `Complain` is dropped because it leaks the target
# (a complaint is almost co-linear with churn); the rest are identifiers/PII.
COLUMNS_TO_DROP: Final[list[str]] = ["RowNumber", "CustomerId", "Surname", "Complain"]

# Never persisted in prediction logs (PII).
PII_COLUMNS: Final[list[str]] = ["CustomerId", "Surname"]

GEOGRAPHY_VALUES: Final[list[str]] = ["France", "Germany", "Spain"]
GENDER_VALUES: Final[list[str]] = ["Male", "Female"]
CARD_TYPE_VALUES: Final[list[str]] = ["SILVER", "GOLD", "PLATINUM", "DIAMOND"]

VALID_CATEGORIES: Final[dict[str, list[str]]] = {
    "Geography": GEOGRAPHY_VALUES,
    "Gender": GENDER_VALUES,
    "Card Type": CARD_TYPE_VALUES,
}

# API field name -> CSV column name. The original API used underscores
# (Satisfaction_Score); the training pipeline uses the CSV spelling.
API_TO_CSV: Final[dict[str, str]] = {
    "Satisfaction_Score": "Satisfaction Score",
    "Card_Type": "Card Type",
    "Point_Earned": "Point Earned",
}
CSV_TO_API: Final[dict[str, str]] = {v: k for k, v in API_TO_CSV.items()}

# Columns that are integers in the source data. MLflow's inferred signature is
# strict about this ("cannot safely convert float64 to int64"), so the API must
# send the same dtype it trained on.
INTEGER_FEATURES: Final[list[str]] = [
    "CreditScore",
    "Age",
    "Tenure",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "Satisfaction Score",
    "Point Earned",
]

# Reasonable ranges for validation. Not used for clipping, only for validation.
NUMERIC_RANGES: Final[dict[str, tuple[float, float]]] = {
    "CreditScore": (300.0, 900.0),
    "Age": (18.0, 100.0),
    "Tenure": (0.0, 20.0),
    "Balance": (0.0, 1e7),
    "NumOfProducts": (1.0, 4.0),
    "HasCrCard": (0.0, 1.0),
    "IsActiveMember": (0.0, 1.0),
    "EstimatedSalary": (0.0, 1e8),
    "Satisfaction Score": (1.0, 5.0),
    "Point Earned": (0.0, 1000.0),
}

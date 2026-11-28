"""Training pipeline builder. SMOTE lives inside the pipeline (train only)."""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES

__all__ = [
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "build_pipeline",
    "build_serving_pipeline",
]


def _preprocessor() -> ColumnTransformer:
    numeric = SkPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    categorical = SkPipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(
    n_estimators: int = 100,
    max_depth: int = 10,
    max_samples: float = 0.8,
    n_jobs: int = -1,
    random_state: int = 42,
    use_smote: bool = True,
) -> Pipeline:
    """Full training pipeline: preprocess -> (SMOTE) -> RandomForest.

    Args:
        n_estimators / max_depth / max_samples: forest size controls.
        n_jobs: ``-1`` for training parallelism; **use 1 for serving**, where
            thread overhead costs more than it saves on single rows.
        random_state: seed.
        use_smote: resample the training split only. Never enabled at
            evaluation time.
    """
    steps: list[tuple[str, object]] = [("preprocessor", _preprocessor())]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
    steps.append(
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                max_samples=max_samples,
                class_weight="balanced",
                n_jobs=n_jobs,
                random_state=random_state,
            ),
        )
    )
    return Pipeline(steps=steps)


def build_serving_pipeline(**kwargs) -> Pipeline:
    """Training pipeline tuned for single-row inference (``n_jobs=1``)."""
    kwargs.setdefault("n_jobs", 1)
    return build_pipeline(**kwargs)

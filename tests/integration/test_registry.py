"""Integration tests: real MLflow registry on a temp sqlite backend.

No network, no credentials — the tracking URI is a throwaway sqlite file.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    """Point MLflow at a temp sqlite DB and train two versions once."""
    db = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
    return f"sqlite:///{db}"


@pytest.fixture(scope="module")
def trained(registry, tmp_path_factory):
    import os

    os.environ["MLFLOW_TRACKING_URI"] = registry
    os.environ["MONITORING_DIR"] = str(tmp_path_factory.mktemp("mon"))

    from src.train_flow import train

    data = Path("data/customer-churn-Records.csv")
    if not data.exists():
        # Generate a fixture instead of skipping. Skipping here meant CI never
        # exercised the MLflow registry at all: the whole point of this file is
        # to prove promotion and rollback work against a real registry.
        from scripts.download_data import generate_synthetic

        data = Path(tmp_path_factory.mktemp("data")) / "ci.csv"
        generate_synthetic(2000, seed=11).to_csv(data, index=False)

    v1 = train(data_path=data, set_champion=True)
    v2 = train(data_path=data, params={"n_estimators": 30})
    return v1, v2


def test_training_registers_two_versions(trained):
    v1, v2 = trained
    assert v1.version != v2.version


def test_holdout_is_fixed_between_runs(trained):
    """The whole point of a fixed holdout: identical rows for every run."""
    from src.train_flow import load_holdout

    a = load_holdout()
    b = load_holdout()
    assert len(a) == len(b)
    assert a.equals(b)


def test_aliases_after_training(trained):
    from src import config
    from src.registry import get_alias_versions

    v1, v2 = trained
    aliases = get_alias_versions()
    assert aliases[config.CHAMPION_ALIAS] == v1.version
    assert aliases[config.CHALLENGER_ALIAS] == v2.version


def test_promote_moves_champion_and_keeps_previous(trained):
    from src import config
    from src.registry import get_alias_versions, promote

    v1, v2 = trained
    promote(v2.version)
    aliases = get_alias_versions()
    assert aliases[config.CHAMPION_ALIAS] == v2.version
    assert aliases[config.PREVIOUS_CHAMPION_ALIAS] == v1.version


def test_rollback_restores_previous_champion(trained):
    from src import config
    from src.registry import get_alias_versions, rollback

    v1, _ = trained
    rollback()
    assert get_alias_versions()[config.CHAMPION_ALIAS] == v1.version


def test_rollback_twice_is_idempotent(trained):
    from src import config
    from src.registry import get_alias_versions, rollback

    rollback()
    first = get_alias_versions()[config.CHAMPION_ALIAS]
    rollback()
    assert get_alias_versions()[config.CHAMPION_ALIAS] == first
    assert first is not None


def test_model_can_be_loaded_by_alias(trained):
    """Guards the cloudpickle round-trip and the imblearn path."""
    import mlflow.pyfunc

    from src import config

    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")

    from src.schema import FEATURES
    from src.train_flow import load_holdout

    holdout = load_holdout()
    preds = model.predict(holdout[FEATURES].head(5))
    assert len(preds) == 5


def test_reference_artifact_is_logged(trained):
    """Monitoring needs the reference set attached to the model version."""
    from mlflow import MlflowClient

    from src import config

    c = MlflowClient()
    mv = c.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
    artifacts = [a.path for a in c.list_artifacts(mv.run_id, "reference")]
    assert any("reference" in p for p in artifacts)


def test_promote_of_unknown_version_raises(trained):
    """A typo'd version must fail loudly, not silently promote nothing."""
    from mlflow.exceptions import MlflowException

    from src.registry import promote

    with pytest.raises((ValueError, MlflowException)):
        promote(version="999999")


def test_a_missing_alias_reads_as_none_rather_than_an_error(trained):
    """The normal state of a fresh registry, and the state the deploy was in.

    There is no @champion alias until something is promoted, so a lookup is
    allowed to say "nothing here" instead of raising.
    """
    from src.registry import _version_of, client

    assert _version_of(client(), "no-such-alias-anywhere") is None


def test_a_permission_error_is_not_swallowed_as_a_missing_alias(trained):
    """`_version_of` used to return None for every MlflowException.

    That made a 401 indistinguishable from "never promoted": the operator is
    sent to fix the wrong thing. Only "alias not found" may become None.
    """
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import PERMISSION_DENIED

    from src import registry as registry_module

    class DeniedClient:
        def get_model_version_by_alias(self, name, alias):
            raise MlflowException(
                "API request failed with error code 401 != 200",
                error_code=PERMISSION_DENIED,
            )

    with pytest.raises(MlflowException):
        registry_module._version_of(DeniedClient(), "champion")


def test_adopting_an_unaliased_model_makes_it_servable(trained):
    """A registered model with no alias is invisible to `models:/name@champion`.

    That is the deployed state: version 1 exists and is READY, but nothing ever
    pointed an alias at it. Adoption fixes it with one write and no retraining.
    """
    from src import config, registry

    # Clear the champion the fixture promoted, to reproduce an unaliased model.
    c = registry.client()
    original = registry._version_of(c, config.CHAMPION_ALIAS)
    c.delete_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
    assert registry._version_of(c, config.CHAMPION_ALIAS) is None

    adopted = registry.adopt_existing_version()

    assert adopted is not None
    assert registry._version_of(c, config.CHAMPION_ALIAS) == adopted
    # Idempotent: a second boot must not move the alias or fail.
    assert registry.adopt_existing_version() is None

    # Leave the fixture as it was, so test order cannot matter.
    if original:
        c.set_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS, original)


def test_adoption_returns_none_when_nothing_is_registered(trained, monkeypatch):
    """An empty registry is not an error — there is simply nothing to adopt.

    `config.MODEL_NAME` is read once at import, so setenv would be ignored and
    the test would silently look at the model the fixture registered.
    """
    from src import config
    from src import registry as registry_module

    monkeypatch.setattr(config, "MODEL_NAME", "a-model-that-was-never-registered")

    assert registry_module.existing_versions() == []
    assert registry_module.adopt_existing_version() is None


def test_a_leading_space_in_a_model_name_survives_the_lookup(trained):
    """DagsHub holds " bank_churn_mlops" with a leading space, beside the real one.

    MLflow does not normalise registry names, so a near-miss is a different
    model. That is why MODEL_NAME must be pasted verbatim rather than retyped,
    and why existing_models() reports the names unreformed.
    """
    from mlflow import MlflowClient

    from src import registry

    c = MlflowClient()
    spaced = " bank_churn_mlops"
    c.create_registered_model(spaced)

    names = registry.existing_models()
    assert spaced in names
    # The reason it matters: the stripped name is a *different* model.
    assert "bank_churn_mlops" not in names

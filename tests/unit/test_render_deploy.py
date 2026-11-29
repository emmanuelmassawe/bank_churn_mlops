"""The Render deploy: three separate reasons it could not predict.

The deployed API answered `/healthz` with `{"status": "alive"}` and every
prediction with an error. Three independent faults, each enough on its own:

1. **No model.** `/v1/model` returned `{"champion": {"loaded": false}}`. The
   image deliberately ships no model — correct for Kubernetes, where the
   registry is mounted — but on a single-container host with ephemeral disk
   nothing ever populates the registry.
2. **A 401 from DagsHub.** `/health` reported
   `registered-models/alias failed with error code 401`, so the configured
   MLFLOW_TRACKING_URI pointed at DagsHub without credentials working.
3. **Field names.** The OpenAPI there declared `"Satisfaction Score"`,
   `"Card Type"` and `"Point Earned"` — spaces — while the UI sent the
   underscore form. Those are only accepted through a `populate_by_name` alias,
   so any build without it answers 422.

These tests pin the fixes that can be checked without a browser or a redeploy.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RENDER = ROOT / "render.yaml"
DOCKERFILE = ROOT / "Dockerfile"
INDEX = ROOT / "front-end" / "index.html"
BOOTSTRAP = ROOT / "scripts" / "bootstrap_model.py"


@pytest.fixture(scope="module")
def render() -> dict:
    return yaml.safe_load(RENDER.read_text())


@pytest.fixture(scope="module")
def html() -> str:
    return INDEX.read_text()


def test_render_service_health_check_is_liveness_only(render: dict):
    """`/readyz` returns 503 until a model loads.

    Pointing Render's health check at /readyz would mark the service unhealthy
    during the first boot, before the bootstrap has had a chance to run, and
    Render would restart it in a loop.
    """
    service = render["services"][0]
    assert service["healthCheckPath"] == "/healthz"
    assert service["healthCheckPath"] != "/readyz"


def test_render_mounts_a_persistent_disk_for_the_registry(render: dict):
    """Without this the champion is retrained on every cold start."""
    disk = render["services"][0]["disk"]
    assert disk["mountPath"] == "/data"
    assert disk["sizeGB"] >= 1


def test_every_render_path_points_at_the_mounted_disk(render: dict):
    """A path outside /data is lost on redeploy, silently."""
    env = {e["key"]: e["value"] for e in render["services"][0]["envVars"]}
    for key in ("MLFLOW_TRACKING_URI", "SQLITE_PATH", "DATA_PATH"):
        assert key in env, f"{key} is not set; the default path is ephemeral"
        assert "/data/" in env[key], f"{key}={env[key]} is outside the mounted disk"


def test_render_uses_the_local_registry_not_dagshub(render: dict):
    """The deploy was pointed at DagsHub and got 401 on every alias lookup."""
    env = {e["key"]: e["value"] for e in render["services"][0]["envVars"]}
    uri = env["MLFLOW_TRACKING_URI"]
    assert uri.startswith("sqlite:"), (
        f"MLFLOW_TRACKING_URI={uri} needs DagsHub credentials; the 401 proved they "
        "were not configured. Use the sqlite registry unless credentials are set."
    )
    assert "dagshub" not in uri.lower()


def test_render_runs_a_single_worker(render: dict):
    """Two workers both bootstrap a champion into the same sqlite registry."""
    env = {e["key"]: e["value"] for e in render["services"][0]["envVars"]}
    assert str(env["WEB_CONCURRENCY"]) == "1"


def test_the_image_bootstraps_a_champion_before_serving():
    """A healthy container that can never predict is the worst of both."""
    cmd = [line for line in DOCKERFILE.read_text().splitlines() if line.startswith("CMD ")]
    assert cmd, "no CMD in the Dockerfile"
    assert "bootstrap_model.py" in cmd[0]
    # It must fail the boot rather than serve 503s forever.
    assert "|| exit 1" in cmd[0]
    # And it must still exec uvicorn, so SIGTERM reaches it directly.
    assert "exec uvicorn" in cmd[0]


def test_the_bootstrap_is_idempotent_and_never_overwrites_a_promoted_model():
    """A redeploy must not discard what the canary ladder promoted."""
    text = BOOTSTRAP.read_text()
    assert "if has_champion():" in text
    assert "registry already has a champion" in text


def test_the_bootstrap_never_ships_a_model_with_the_image():
    """The registry stays the source of truth; the image stays stateless."""
    dockerignore = (ROOT / ".dockerignore").read_text()
    assert "mlruns/" in dockerignore
    assert "data/" in dockerignore


def test_the_ui_sends_the_canonical_field_names(html: str):
    """Spaces, not underscores: the canonical names in src/schema.py."""
    payload = re.search(r"const payload = \{(.*?)\n          \};", html, re.S)
    assert payload, "could not find the payload literal"
    keys = set(re.findall(r'^\s+"?([A-Za-z_ ]+)"?:', payload.group(1), re.M))
    for canonical in ("Satisfaction Score", "Card Type", "Point Earned"):
        assert canonical in keys, (
            f"{canonical!r} is not sent; the underscore form is only accepted via "
            "a populate_by_name alias, so a build without it answers 422"
        )
    for underscore in ("Satisfaction_Score", "Card_Type", "Point_Earned"):
        assert underscore not in keys, f"{underscore} is the alias, not the name"


def test_the_ui_calls_the_versioned_route(html: str):
    """/predict is a deprecated alias; new code uses /v1/predict."""
    assert "/v1/predict" in html
    assert re.search(r"fetch\(`\$\{API_BASE_URL\}/predict`", html) is None, (
        "the UI must call /v1/predict, not the deprecated alias"
    )


def test_a_static_host_falls_back_to_the_deployed_api(html: str):
    """Otherwise the Vercel page can only ever show an error."""
    assert "DEFAULT_API_BASE_URL" in html
    assert "onrender.com" in html
    # Declared before use: `const` is not hoisted, and using it first throws.
    assert html.index("const DEFAULT_API_BASE_URL") < html.index("const API_BASE_URL")


def test_same_origin_still_wins_when_fastapi_serves_the_page(html: str):
    """The /ui/ path must not send the browser to Render."""
    block = html[html.index("const API_BASE_URL") : html.index("const API_BASE_URL") + 260]
    assert "window.CHURN_API_BASE_URL" in block
    assert "!location.port" in block, (
        "the static-host fallback must be conditional on there being no port, or "
        "/ui/ would call the public API instead of its own"
    )


def test_a_remote_tracking_uri_without_credentials_warns_at_configuration():
    """The 401 surfaced as a bare tracking-host error, far from the cause."""
    text = (ROOT / "src" / "train_flow.py").read_text()
    block = text[text.index("def setup_mlflow") : text.index("def load_dataset")]
    assert "MLFLOW_TRACKING_USERNAME" in block
    assert "will fail with 401" in block or "fail with 401" in block
    assert 'startswith(("http://", "https://"))' in block


def test_the_bootstrap_does_not_block_boot_when_no_registry_is_configured():
    """Regression: the first version of this broke the image smoke test.

    The Dockerfile CMD runs the bootstrap before uvicorn. With no
    MLFLOW_TRACKING_URI the script raised, the container exited, and CI's
    "Image builds and serves" job failed with "Container never answered
    /healthz" — a real regression, caught by a test that already existed.

    The bootstrap must start the API regardless: /readyz is 503, which is the
    honest signal, and the container's job is to serve.
    """
    text = BOOTSTRAP.read_text()
    assert "if not _tracking_uri():" in text
    assert "skipping bootstrap" in text
    # And it must return success, not failure, on that path.
    block = text[text.index("if not _tracking_uri():") :]
    block = block[: block.index("if has_champion():")]
    assert "return 0" in block, "an unconfigured registry must not fail the boot"


def test_the_image_smoke_test_opts_out_of_bootstrapping():
    """The CI container has no registry and is only proving that it serves."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    line = [ln for ln in ci.splitlines() if "docker run" in ln and "smoke" in ln]
    assert line, "no docker run for the smoke test"
    assert "BOOTSTRAP_MODEL=0" in line[0], (
        "the smoke test container must opt out of bootstrapping, or it fails on "
        "the missing MLFLOW_TRACKING_URI before uvicorn starts"
    )


def test_a_503_is_explained_as_running_but_modelless(html: str):
    """The deployed 503 said "the API could not be reached" — it had been reached.

    A 503 from this API means it answered and has no model. Saying it is
    unreachable sends the user to restart something that is already running, and
    hides the reason the body carries.
    """
    assert "result.status === 503" in html
    block = html[html.index("result.status === 503") :][:700]
    assert "running but has no model" in block
    assert "/health" in block, "point the reader at the endpoint that has the reason"


def test_the_health_tip_does_not_blame_a_registry_that_answered(html: str):
    """A 503 with an INVALID_PARAMETER_VALUE body proves the registry was reached.

    The tip used to say "usually the model registry is unreachable or its
    credentials are missing", which is the opposite of what that error means and
    sends the reader to re-check variables that already work.
    """
    block = html[html.index("result.status === 503") :][:1400]
    assert "registry is\n                     unreachable" not in block
    assert "promote" in block.lower(), "name the actual fix: nothing was promoted"


def test_the_load_error_is_rendered_as_text_not_html(html: str):
    """The API's diagnosis names a class of call and spans three lines.

    Interpolated raw into a <p>, `<version>` parses as an unknown tag and
    disappears, and the newlines collapse. The live /health body showed exactly
    that truncation: set_registered_model_alias('bank-churn-model', 'champion', ).
    """
    assert "function escapeHtml" in html
    assert "escapeHtml(result.message)" in html
    # whitespace: pre-wrap is what keeps the newlines the message relies on.
    assert "white-space: pre-wrap" in html


def test_the_verdict_carries_the_http_status(html: str):
    """Without it showResult cannot tell a 404 from a 503."""
    assert re.search(r'verdict = \{ source: "error", message, status:', html)


def test_a_401_becomes_an_actionable_load_error():
    """A bare 401 named neither the cause nor the fix."""
    from api.app import _explain_load_failure

    real = (
        "API request to endpoint /api/2.0/mlflow/registered-models/alias failed "
        "with error code 401 != 200. Response body: ATTENTION!"
    )
    explained = _explain_load_failure(Exception(real))
    assert "401" in explained
    assert "MLFLOW_TRACKING_USERNAME" in explained
    assert "sqlite:////data/mlflow.db" in explained
    # The original message is preserved, so nothing is lost.
    assert real in explained


def test_a_missing_tracking_uri_is_explained_in_the_load_error(monkeypatch):
    """The other way this deploy fails to load, with its own fix."""
    from api.app import _explain_load_failure

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    explained = _explain_load_failure(Exception("MLFLOW_TRACKING_URI is not set."))
    assert "MLFLOW_TRACKING_URI is not set" in explained
    assert "sqlite:" in explained


def test_a_missing_champion_alias_is_explained_as_an_unpromoted_model(monkeypatch):
    """The live deploy's actual 503: the model exists, the alias does not.

    MLflow reports a missing alias as INVALID_PARAMETER_VALUE. If that reads as
    a generic bad request, the operator wastes a day on URI and token hunting
    for what is a one-command registry fix. A missing *model* is a different
    error code, so this branch can name the right cause.
    """
    from api.app import _explain_load_failure

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/u/r.mlflow")
    explained = _explain_load_failure(Exception("Registered model alias champion not found."))
    assert "champion" in explained
    assert "promote" in explained
    # The exact command, so the fix is copy-pasteable.
    assert "python -m src.cli promote --version 1" in explained
    assert "set_registered_model_alias" in explained


def test_a_bare_invalid_parameter_value_still_points_at_the_alias(monkeypatch):
    """What the container actually logged: the error code alone, no message.

    This is the string the user pasted from the 503 body. The code by itself
    means "alias not found" for this call site, so it must not fall through to
    the generic text.
    """
    from api.app import _explain_load_failure

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/u/r.mlflow")
    explained = _explain_load_failure(
        Exception("INVALID_PARAMETER_VALUE: Response: {'error_code': 'INVALID_PARAMETER_VALUE'}")
    )
    assert "champion" in explained
    assert "promote" in explained


def test_other_mlflow_errors_are_not_mistaken_for_a_missing_alias(monkeypatch):
    """A 401 must never be reported as "no alias", or the fix is wrong."""
    from api.app import _explain_load_failure

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/u/r.mlflow")
    explained = _explain_load_failure(Exception("API request failed with error code 401 != 200"))
    assert "MLFLOW_TRACKING_USERNAME" in explained
    assert "promote" not in explained


def test_the_blueprint_does_not_silently_keep_a_stale_tracking_uri(render: dict):
    """`sync: false` is what stops a dashboard value surviving a blueprint apply.

    The Render service kept its original DagsHub MLFLOW_TRACKING_URI after the
    blueprint was applied, and every request reported a 401 because of it.
    """
    env = {e["key"]: e for e in render["services"][0]["envVars"]}
    assert env["MLFLOW_TRACKING_URI"].get("sync") is False, (
        "MLFLOW_TRACKING_URI must set sync: false so a stale dashboard value is "
        "surfaced in the sync prompt instead of silently continuing to fail"
    )


def test_bootstrap_adopts_an_unaliased_model_before_training_again():
    """A registered model with no alias reads as "no model" to the loader.

    Training again would work but is wasteful and unbounded on a free instance;
    one alias write fixes the same problem. The order matters: adoption has to
    come before the training branch, or a registry that already holds a good
    model gets a redundant one.
    """
    source = BOOTSTRAP.read_text()
    adopt_at = source.index("adopt_existing_version()")
    train_at = source.index("from src.train_flow import train")
    assert adopt_at < train_at, "adopt the existing version before training a new one"


def test_bootstrap_survives_a_read_only_registry_token():
    """A token without write scope cannot set an alias.

    Training would fail on the same permission, so the container must still
    boot and let /readyz report the truth, while the log names the real cause.
    """
    source = BOOTSTRAP.read_text()
    block = source[source.index("adopt_existing_version()") :]
    block = block[: block.index("if has_champion():")]
    assert "except Exception" in block
    assert "write" in block.lower()
    assert "return 0" in block


def test_a_wrong_model_name_is_not_reported_as_a_missing_alias(monkeypatch):
    """MODEL_NAME must not send the operator to create a model they already have.

    The raw error says "Registered Model with name=X not found", which reads as
    an instruction to register X. The likely truth is that X is a typo. The two
    faults have different fixes, so they must not share a message.
    """
    from api.app import _explain_load_failure

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/u/r.mlflow")
    explained = _explain_load_failure(
        Exception("RESOURCE_DOES_NOT_EXIST: Registered Model with name=bank_churn_mlops not found")
    )
    assert "MODEL_NAME" in explained
    assert "promote" not in explained, "a wrong name is not a promotion problem"


def test_the_name_hint_is_best_effort_and_never_masks_the_real_error(monkeypatch):
    """This runs while already handling a failure, so it must not raise.

    If the registry is unreachable, the second failure has to be swallowed and
    the original message kept — a confusing replacement is worse than no hint.
    """
    import api.app as app_module

    class Exploding:
        @staticmethod
        def existing_models():
            raise RuntimeError("registry unreachable")

    monkeypatch.setattr("src.registry.existing_models", Exploding.existing_models)

    hint = app_module._known_models_hint("bank-churn-model")
    assert hint == ""


def test_the_name_hint_shows_names_verbatim_including_a_leading_space(monkeypatch):
    """DagsHub holds " bank_churn_mlops" with a leading space.

    Stripping it would print a name that cannot be pasted into MODEL_NAME, which
    is the one thing the hint exists to make possible. The registry is stubbed
    here so the assertion cannot depend on whatever a prior test left connected.
    """
    import api.app as app_module

    monkeypatch.setattr(
        "src.registry.existing_models",
        lambda: [" bank_churn_mlops", "bank-churn-model"],
    )

    hint = app_module._known_models_hint("bank-churn-model")

    assert hint == " (registered names: ' bank_churn_mlops')"
    assert hint.strip() != " (registered names: 'bank_churn_mlops')", (
        "stripping the name would produce something MODEL_NAME cannot be set to"
    )

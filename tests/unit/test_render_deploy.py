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

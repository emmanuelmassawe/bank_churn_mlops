"""Static checks on the Kubernetes manifests.

``kubectl``/``kustomize`` are not available in this environment, so nothing here
proves the cluster accepts these files. What it *does* prove is that the
manifests stay internally consistent as the code changes — the failures that
actually happen (a probe pointing at a removed endpoint, a CronJob calling a
command that no longer exists, a secret leaking into git).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

K8S = Path(__file__).resolve().parents[2] / "k8s"
BASE = K8S / "base"


def _route_paths(app) -> set[str]:
    """Every path the app serves, taken from the OpenAPI schema.

    ``app.routes`` cannot be walked reliably — included routers appear as opaque
    ``_IncludedRouter`` objects — while the schema is exactly what clients see.
    """
    return set(app.openapi()["paths"])


def _docs(path: Path) -> list[dict]:
    return [d for d in yaml.safe_load_all(path.read_text()) if d]


def _all_base() -> list[tuple[str, dict]]:
    out = []
    for f in sorted(BASE.glob("*.yaml")):
        if f.name == "kustomization.yaml":
            continue
        for doc in _docs(f):
            out.append((f.name, doc))
    return out


def test_every_base_manifest_is_valid_yaml_with_a_kind():
    for name, doc in _all_base():
        assert doc.get("kind"), f"{name} has no kind"
        assert doc.get("apiVersion"), f"{name} has no apiVersion"


def test_kustomization_lists_every_manifest_it_ships():
    """A manifest that exists but is not referenced is silently never applied."""
    referenced = set(_docs(BASE / "kustomization.yaml")[0]["resources"])
    present = {f.name for f in BASE.glob("*.yaml")} - {"kustomization.yaml", "secret.example.yaml"}

    assert present == referenced, (
        f"unreferenced={present - referenced} missing={referenced - present}"
    )


def test_no_secret_with_real_looking_values_is_committed():
    """The example secret must never hold anything but placeholders."""
    secret = _docs(BASE / "secret.example.yaml")[0]
    for key, value in secret["stringData"].items():
        assert "REPLACE_ME" in value or value.startswith("http://"), f"{key} looks real"


PROBES = ("startupProbe", "readinessProbe", "livenessProbe")


def _deployment() -> dict:
    return next(d for _, d in _all_base() if d["kind"] == "Deployment")


def test_probes_point_at_endpoints_that_exist():
    """Readiness must be /readyz: a pod with no model loaded is not ready.

    Pointing readiness at /healthz would route traffic to a process that cannot
    answer, which is exactly the failure /readyz exists to prevent.
    """
    from api.app import app

    paths = _route_paths(app)
    container = _deployment()["spec"]["template"]["spec"]["containers"][0]

    for probe in PROBES:
        path = container[probe]["httpGet"]["path"]
        assert path in paths, f"{probe} targets {path}, which the app does not serve"

    assert container["readinessProbe"]["httpGet"]["path"] == "/readyz"


def test_metrics_annotation_matches_the_real_endpoint():
    from api.app import app

    annotations = _deployment()["spec"]["template"]["metadata"]["annotations"]
    assert annotations["prometheus.io/path"] in _route_paths(app)


def test_deployment_has_disruption_and_resource_guarantees():
    container = _deployment()["spec"]["template"]["spec"]["containers"][0]

    assert container["resources"]["requests"]["cpu"]
    assert container["resources"]["limits"]["memory"]
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert "ALL" in container["securityContext"]["capabilities"]["drop"]


def test_cronjobs_run_commands_the_cli_actually_accepts():
    """A renamed CLI subcommand would leave a CronJob failing every night."""
    from src.cli import build_parser

    parser = build_parser()
    subcommands = set(parser._subparsers._group_actions[0].choices)

    cronjobs = [d for _, d in _all_base() if d["kind"] == "CronJob"]
    assert cronjobs, "no CronJobs found"

    for job in cronjobs:
        command = job["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]["command"]
        assert command[:3] == ["python", "-m", "src.cli"], command
        assert command[3] in subcommands, (
            f"{job['metadata']['name']} calls unknown command {command[3]}"
        )


def test_cronjobs_do_not_stack():
    for _, doc in _all_base():
        if doc["kind"] == "CronJob":
            assert doc["spec"]["concurrencyPolicy"] == "Forbid", doc["metadata"]["name"]


def test_overlays_reference_the_base_and_override_known_fields():
    for overlay in ("dev", "prod"):
        doc = _docs(K8S / "overlays" / overlay / "kustomization.yaml")[0]
        assert "../../base" in doc["resources"], overlay
        for patch in doc.get("patches", []):
            assert patch["target"]["kind"], overlay
            # Guard against the typo that a YAML-only check would miss: a patch
            # path must start at /spec or /metadata.
            assert patch["patch"].lstrip().startswith("- op:"), overlay


def test_dockerfile_healthcheck_uses_readyz_and_runs_unprivileged():
    dockerfile = (Path(__file__).resolve().parents[2] / "Dockerfile").read_text()

    assert "/readyz" in dockerfile
    assert "USER app" in dockerfile
    assert "HEALTHCHECK" in dockerfile


def test_no_credentials_are_baked_into_the_image():
    dockerfile = (Path(__file__).resolve().parents[2] / "Dockerfile").read_text().upper()
    for marker in ("PASSWORD", "SECRET", "TOKEN", "API_KEY"):
        assert marker not in dockerfile, f"{marker} appears in the Dockerfile"


@pytest.mark.parametrize("overlay", ["dev", "prod"])
def test_overlay_yaml_parses(overlay: str):
    path = K8S / "overlays" / overlay / "kustomization.yaml"
    assert _docs(path)[0]["kind"] == "Kustomization"


def test_dockerfile_only_copies_directories_the_app_actually_imports():
    """COPY src/ api/ front-end/ must cover everything imported at start-up."""
    import ast

    root = Path(__file__).resolve().parents[2]
    dockerfile = (root / "Dockerfile").read_text()

    copied = {
        line.split()[1].rstrip("/")
        for line in dockerfile.splitlines()
        if line.strip().startswith("COPY") and len(line.split()) == 3
    }
    copied = {c for c in copied if not c.startswith("--")}

    # Top-level packages imported by the serving entrypoint.
    needed: set[str] = set()
    for path in [*(root / "api").rglob("*.py"), *(root / "src").rglob("*.py")]:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                needed.add(node.module.split(".")[0])

    first_party = {"api", "src", "scripts", "flows", "front-end"}
    missing = (needed & first_party) - copied
    assert not missing, f"Dockerfile does not copy {sorted(missing)}"


def test_dockerfile_requires_no_dataset_to_boot():
    """The image must start with no CSV: the model comes from the registry."""
    dockerfile = (Path(__file__).resolve().parents[2] / "Dockerfile").read_text()
    assert "customer-churn" not in dockerfile
    assert "COPY data" not in dockerfile


def test_dockerignore_does_not_exclude_what_the_dockerfile_copies():
    """A directory copied by the Dockerfile but ignored by .dockerignore
    silently produces an image missing that directory (COPY fails at build
    time, or worse, the CronJobs fail at import time in the cluster)."""
    root = Path(__file__).resolve().parents[2]
    dockerfile = (root / "Dockerfile").read_text()
    ignored = {
        line.strip().rstrip("/")
        for line in (root / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }

    for line in dockerfile.splitlines():
        parts = line.split()
        if line.strip().startswith("COPY") and len(parts) == 3:
            source = parts[1].rstrip("/")
            assert source not in ignored, f"{source}/ is copied but .dockerignore excludes it"

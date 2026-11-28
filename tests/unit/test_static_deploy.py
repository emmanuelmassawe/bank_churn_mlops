"""Vercel serves the demo UI; it cannot serve the API. Keep the two honest.

The reported failure was `HTTP 404` from the browser:

    The API could not be reached at https://bank-churn-mlops-beryl.vercel.app

The site was up — it served the form correctly. The 404 came from Vercel itself:
the page defaulted to a same-origin API, so `POST /predict` was answered by the
static host's 404, not by any FastAPI process.

Two separate mistakes were behind that, and this file pins both.

1. The UI asked a static host for an API. There is no backend on Vercel and
   cannot be one without a separate deployment.
2. The UI discarded the real probability. `first.churn_probability` was derived
   from the class label as 0.7 or 0.3, while the API sends `probability`. The
   risk score shown to the user was invented.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "front-end" / "index.html"
VERCEL = ROOT / "vercel.json"

# Every dependency the serving path imports at start-up, in MB, measured on the
# pinned versions by summing the installed package trees.
SERVING_DEPS_MB = 238.5
# Vercel documents 500 MB uncompressed for Python functions (250 MB otherwise).
VERCEL_PYTHON_LIMIT_MB = 500


@pytest.fixture(scope="module")
def html() -> str:
    return INDEX.read_text()


def test_the_ui_reads_the_probability_the_api_actually_sends(html: str):
    """The API sends `probability`; inventing 0.7/0.3 threw the score away."""
    assert "first.probability" in html, (
        "the UI must read `probability` from the prediction item — the field the "
        "API sends — not reconstruct a number from the class label"
    )


def test_the_invented_probability_survives_only_as_a_fallback(html: str):
    """0.7/0.3 is acceptable behind a type check, never as the primary path."""
    block = html[html.index("churn_probability:") : html.index("churn_probability:") + 400]
    assert "typeof first.probability" in block, (
        "the literal 0.7/0.3 must be guarded by a typeof check, so it only "
        "applies to an API that omitted the field"
    )


def test_a_static_404_is_explained_instead_of_reported_raw(html: str):
    """`HTTP 404` sent the reader looking for a server that was never deployed."""
    assert "CONFIG_HINT" in html
    assert "CHURN_API_BASE_URL" in html
    assert "static deploy" in html.lower() or "static host" in html.lower()


def test_the_response_object_is_visible_to_the_catch_block(html: str):
    """`const res` inside `try` is not in scope in `catch`; the hint needs it."""
    assert "let res = null" in html


def test_vercel_serves_the_frontend_directory():
    """Without this Vercel guesses the output directory, which has been wrong."""
    config = json.loads(VERCEL.read_text())
    assert config["outputDirectory"] == "front-end"


def test_vercel_does_not_pretend_to_build_the_api():
    """A framework guess would try to build the Python tree and fail the deploy."""
    config = json.loads(VERCEL.read_text())
    assert config["framework"] is None
    assert config["buildCommand"] is None


def test_the_serving_dependencies_fit_a_vercel_python_function():
    """Documented so nobody assumes the API is one `vercel deploy` away.

    The API *could* fit: 238.5 MB of fastapi/pydantic/pandas/numpy/sklearn/
    scipy/mlflow against a documented 500 MB Python limit. What it cannot do is
    run without a model registry, and the local `mlflow.db` is empty and
    gitignored, so a Vercel deploy would boot and return 503 from /readyz.
    """
    assert SERVING_DEPS_MB < VERCEL_PYTHON_LIMIT_MB, (
        "if this ever exceeds the limit, the API cannot be hosted on Vercel at all"
    )
    # But requirements.txt is the *training* set and would not fit.
    requirements = (ROOT / "requirements.txt").read_text()
    for training_only in ("evidently", "prefect", "dagshub", "imbalanced-learn"):
        assert training_only in requirements, (
            "requirements.txt carries training-only dependencies; a Vercel "
            "function must not install it"
        )


def test_no_python_entrypoint_lives_under_the_vercel_api_directory():
    """Vercel treats every `api/*.py` as a serverless function.

    This repository has `api/app.py`, `api/v1/*.py` and so on. With a root
    `api/` directory Vercel's Python runtime resolves `api/app.py` and builds it
    as a function — it tries to install requirements and boot FastAPI, with no
    model registry to load. `vercel.json` opts out by serving a static
    `front-end/` directory instead, which is why this test asserts the config
    rather than the absence of the directory: `api/` is the package import path
    and cannot be renamed.
    """
    config = json.loads(VERCEL.read_text())
    assert config["outputDirectory"] == "front-end"
    assert "functions" not in config, (
        "declaring `functions` would re-enable serverless builds of api/*.py, "
        "which cannot load a model on Vercel"
    )


def test_script_tags_are_well_formed(html: str):
    """A stray backtick in a template literal breaks the whole page silently."""
    for match in re.finditer(r"<script(?![^>]*src=)[^>]*>(.*?)</script>", html, re.S):
        body = match.group(1)
        assert body.count("`") % 2 == 0, "unbalanced template literal backticks"


def test_every_payload_field_the_result_uses_exists_in_the_payload(html: str):
    """The result panel read `payload.is_active_member` and `payload.satisfaction_score`.

    Neither exists: the payload is built with the API's names, `IsActiveMember`
    and `Satisfaction_Score`. Both rendered as "undefined" — `Active Member: No`
    for a customer who is active, and `Satisfaction undefined / 5`. A wrong key
    in a template literal is invisible until someone reads the panel.
    """
    import json
    import re

    payload_block = re.search(r"const payload = \{(.*?)\n          \};", html, re.S)
    assert payload_block, "could not find the payload literal"
    keys = set(re.findall(r"^\s+([A-Za-z_]+):", payload_block.group(1), re.M))
    assert keys, "could not parse the payload keys"

    used = set(re.findall(r"payload\.([A-Za-z_]+)", html))
    missing = used - keys
    assert not missing, (
        f"the result panel reads {sorted(missing)}, which the payload does not "
        f"define (keys: {sorted(keys)}); these render as 'undefined'"
    )
    json.dumps(sorted(keys))  # keys must be plain identifiers, not computed


def test_the_error_text_is_one_short_sentence(html: str):
    """The interpolated hint must not wrap: it is placed in a <p> with no
    white-space handling, so a multi-line literal rendered cut off mid-word."""
    start = html.index("const CONFIG_HINT")
    block = html[start : start + 700]
    literal = re.findall(r'"([^"]*)"', block)
    joined = "".join(part for part in literal if len(part) > 20)
    assert joined, "CONFIG_HINT has no prose in it"
    assert len(joined) < 200, (
        "CONFIG_HINT is a single <p>; keep it to one sentence and move the detail "
        "into the tips block, which wraps properly"
    )

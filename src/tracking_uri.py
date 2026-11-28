"""Normalise a tracking URI before MLflow sees it.

DagsHub's own UI copies the repository URL:

    https://dagshub.com/<user>/<repo>

but MLflow needs the tracking path:

    https://dagshub.com/<user>/<repo>.mlflow

Without the suffix MLflow treats the URL as a plain HTTP endpoint, every registry
call lands on DagsHub's web app instead of the tracking API, and the reply is a
401 whose body talks about browser tokens — which reads like bad credentials and
is really a bad URL. Getting this wrong costs an afternoon; getting it right is
one string operation.

Only DagsHub is treated specially: guessing at other servers' path conventions
would break them.
"""

from __future__ import annotations

from urllib.parse import urlparse

DAGSHUB_HOSTS = ("dagshub.com", "www.dagshub.com")


def normalise_tracking_uri(uri: str) -> str:
    """Return the tracking URI MLflow should use.

    >>> normalise_tracking_uri("https://dagshub.com/u/r")
    'https://dagshub.com/u/r.mlflow'
    >>> normalise_tracking_uri("https://dagshub.com/u/r.mlflow")
    'https://dagshub.com/u/r.mlflow'
    >>> normalise_tracking_uri("sqlite:////data/mlflow.db")
    'sqlite:////data/mlflow.db'
    """
    if not uri:
        return uri

    parsed = urlparse(uri)
    if parsed.scheme not in ("http", "https"):
        return uri
    if parsed.hostname not in DAGSHUB_HOSTS:
        return uri

    path = parsed.path.rstrip("/")
    if not path or path.endswith(".mlflow"):
        return uri.rstrip("/")

    return uri.rstrip("/") + ".mlflow"

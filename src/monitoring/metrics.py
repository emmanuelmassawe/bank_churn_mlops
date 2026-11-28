"""Prometheus metrics, implemented without the prometheus_client dependency.

A tiny text-exposition registry keeps the image small and means ``/metrics``
works even when the monitoring stack is not installed. Counters/histograms are
thread-safe.
"""

from __future__ import annotations

import threading
from collections import defaultdict

_LOCK = threading.Lock()

# Counters keyed by (metric, tuple(sorted(labels.items())))
_COUNTERS: dict[str, dict[tuple, float]] = defaultdict(dict)
_GAUGES: dict[str, float] = {}
_HISTOGRAM_BUCKETS = (0.005, 0.01, 0.015, 0.025, 0.04, 0.06, 0.1, 0.25, 0.5, 1.0, 5.0)
_HISTOGRAMS: dict[tuple, dict] = {}

HELP = {
    "churn_requests_total": "Total prediction requests by endpoint and served_by",
    "churn_predictions_total": "Total predictions by label and served_by",
    "churn_errors_total": "Total errors by endpoint and status",
    "churn_dropped_logs_total": "Prediction log records dropped due to a full queue",
    "churn_drift_share": "Latest data drift share",
    "churn_perf_recall": "Latest rolling recall",
    "churn_model_version_info": "Currently served champion version",
    "churn_written_logs_total": "Prediction log records persisted",
    "churn_log_queue_depth": "Current prediction log queue depth",
}

TYPE = {
    "churn_requests_total": "counter",
    "churn_predictions_total": "counter",
    "churn_errors_total": "counter",
    "churn_dropped_logs_total": "counter",
    "churn_drift_share": "gauge",
    "churn_perf_recall": "gauge",
    "churn_model_version_info": "gauge",
    "churn_written_logs_total": "gauge",
    "churn_log_queue_depth": "gauge",
}


def inc(metric: str, labels: dict | None = None, value: float = 1.0) -> None:
    """Increment a counter."""
    key = tuple(sorted((labels or {}).items()))
    with _LOCK:
        _COUNTERS[metric][key] = _COUNTERS[metric].get(key, 0.0) + value


def observe_latency(seconds: float, labels: dict | None = None) -> None:
    """Record a latency observation into the histogram."""
    key = tuple(sorted((labels or {}).items()))
    with _LOCK:
        h = _HISTOGRAMS.setdefault(key, {"count": 0, "sum": 0.0, "buckets": defaultdict(int)})
        h["count"] += 1
        h["sum"] += seconds
        for b in _HISTOGRAM_BUCKETS:
            if seconds <= b:
                h["buckets"][b] += 1


def set_gauge(metric: str, value: float) -> None:
    with _LOCK:
        _GAUGES[metric] = float(value)


def set_model_info(model_name: str, version: str | None) -> None:
    """Expose the champion version as an info gauge."""
    set_gauge("churn_model_version_info", 1.0)
    with _LOCK:
        _COUNTERS.setdefault("churn_model_version_info_labels", {})
        _COUNTERS["churn_model_version_info_labels"][
            (("model", model_name), ("version", str(version or "none")))
        ] = 1.0


def set_drift_metrics(drift_share: float, perf_recall: float) -> None:
    """Updated by the monitoring flow, scraped by Prometheus."""
    set_gauge("churn_drift_share", drift_share)
    set_gauge("churn_perf_recall", perf_recall)


def _fmt_labels(labels: tuple) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{v}"' for k, v in labels)
    return "{" + inner + "}"


def render_latest() -> str:
    """Render the Prometheus text exposition format."""
    lines: list[str] = []
    with _LOCK:
        for metric, series in _COUNTERS.items():
            if metric.endswith("_labels"):
                continue
            lines.append(f"# HELP {metric} {HELP.get(metric, metric)}")
            lines.append(f"# TYPE {metric} {TYPE.get(metric, 'counter')}")
            for labels, value in series.items():
                lines.append(f"{metric}{_fmt_labels(labels)} {value:g}")

        labels_series = _COUNTERS.get("churn_model_version_info_labels", {})
        if labels_series:
            lines.append(f"# HELP churn_model_version_info {HELP['churn_model_version_info']}")
            lines.append("# TYPE churn_model_version_info gauge")
            for labels, value in labels_series.items():
                lines.append(f"churn_model_version_info{_fmt_labels(labels)} {value:g}")

        for metric, value in _GAUGES.items():
            if metric == "churn_model_version_info":
                continue
            lines.append(f"# HELP {metric} {HELP.get(metric, metric)}")
            lines.append(f"# TYPE {metric} {TYPE.get(metric, 'gauge')}")
            lines.append(f"{metric} {value:g}")

        for labels, h in _HISTOGRAMS.items():
            lines.append("# HELP churn_request_duration_seconds Inference latency")
            lines.append("# TYPE churn_request_duration_seconds histogram")
            for b in _HISTOGRAM_BUCKETS:
                lines.append(
                    f"churn_request_duration_seconds_bucket{_fmt_labels((*labels, ('le', b)))}"
                    f" {h['buckets'][b]}"
                )
            lines.append(
                f"churn_request_duration_seconds_bucket"
                f"{_fmt_labels((*labels, ('le', '+Inf')))} {h['count']}"
            )
            lines.append(f"churn_request_duration_seconds_sum{_fmt_labels(labels)} {h['sum']:.6f}")
            lines.append(f"churn_request_duration_seconds_count{_fmt_labels(labels)} {h['count']}")
    return "\n".join(lines) + "\n"


def reset() -> None:
    """Test hook."""
    with _LOCK:
        _COUNTERS.clear()
        _GAUGES.clear()
        _HISTOGRAMS.clear()

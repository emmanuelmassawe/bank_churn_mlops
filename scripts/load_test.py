#!/usr/bin/env python3
"""Latency and throughput load test against a live API.

Prints measured numbers only — no estimates. Used to fill in
``docs/PERFORMANCE.md``; the hardware string is recorded with every run so the
numbers are never quoted out of context.

Usage::

    python scripts/load_test.py --url http://localhost:8000 --requests 2000 --concurrency 16
    python scripts/load_test.py --requests 500 --concurrency 1 --json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import httpx  # noqa: E402

SAMPLE_ROW = {
    "CreditScore": 619,
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88,
    "Satisfaction Score": 3,
    "Card_Type": "DIAMOND",
    "Point_Earned": 464,
}


def hardware() -> str:
    """Machine identification for the report.

    ``platform.processor()`` returns an empty string on Linux, which would let a
    performance claim be quoted with no hardware at all — so read
    ``/proc/cpuinfo`` directly and include the core count.
    """
    cpu = platform.processor() or ""
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name") and not cpu:
                cpu = line.split(":", 1)[1].strip()
                break
    cores = os.cpu_count() or 1
    return f"{cpu or 'unknown CPU'} ({cores} vCPU) / {platform.system()} {platform.release()}"


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (no interpolation surprises)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))
    return ordered[k]


def run(url: str, requests: int, concurrency: int, timeout: float) -> dict:
    """Fire ``requests`` predictions and measure latency + status codes."""
    endpoint = f"{url.rstrip('/')}/v1/predict"
    latencies: list[float] = []
    codes: dict[str, int] = {}
    started = time.perf_counter()

    def one(client: httpx.Client, i: int) -> tuple[float, int]:
        payload = {"data": [SAMPLE_ROW]}
        t0 = time.perf_counter()
        try:
            response = client.post(endpoint, json=payload)
            return (time.perf_counter() - t0) * 1000, response.status_code
        except httpx.HTTPError:
            return (time.perf_counter() - t0) * 1000, -1

    with httpx.Client(timeout=timeout) as client:
        # Warm up: first call loads the model and populates caches.
        for i in range(min(20, requests)):
            one(client, -i - 1)

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for latency, code in pool.map(lambda i: one(client, i), range(requests)):
                latencies.append(latency)
                codes[str(code)] = codes.get(str(code), 0) + 1

    elapsed = time.perf_counter() - started
    ok = codes.get("200", 0)
    return {
        "hardware": hardware(),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "url": url,
        "requests": requests,
        "concurrency": concurrency,
        "ok": ok,
        "error_rate": round(1 - ok / requests, 4) if requests else 0.0,
        "throughput_rps": round(requests / elapsed, 1),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
            "p50": round(percentile(latencies, 50), 2),
            "p95": round(percentile(latencies, 95), 2),
            "p99": round(percentile(latencies, 99), 2),
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "status_codes": codes,
    }


def main() -> int:
    """Entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", default="", help="also append the result to this JSON file")
    args = parser.parse_args()

    result = run(args.url, args.requests, args.concurrency, args.timeout)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        lat = result["latency_ms"]
        print(f"hardware      : {result['hardware']}")
        print(f"requests      : {result['requests']} @ concurrency {result['concurrency']}")
        print(f"throughput    : {result['throughput_rps']} req/s")
        print(f"latency mean  : {lat['mean']} ms")
        print(f"latency p50   : {lat['p50']} ms")
        print(f"latency p95   : {lat['p95']} ms")
        print(f"latency p99   : {lat['p99']} ms")
        print(f"error rate    : {result['error_rate']:.2%}  {result['status_codes']}")

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(path.read_text()) if path.exists() else []
        existing.append(result)
        path.write_text(json.dumps(existing, indent=2))
        print(f"appended to {path}", file=sys.stderr)

    return 0 if result["error_rate"] < 0.01 else 1


if __name__ == "__main__":
    sys.exit(main())

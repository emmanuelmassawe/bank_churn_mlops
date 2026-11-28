#!/usr/bin/env python3
"""Render a retrain report as GitHub-flavoured Markdown for the job summary.

Kept as a script rather than an inline heredoc so it can be tested and so the
YAML never contains a nested heredoc (which is where YAML silently breaks).

Usage::

    python scripts/ci_summary.py retrain.json >> "$GITHUB_STEP_SUMMARY"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

STATUS_ICON = {
    "canary": "🟢",
    "gate_failed": "🔴",
    "shadow_rejected": "🟠",
    "skipped": "⚪",
    "error": "❌",
}

STAGE_LABEL = {
    "monitor": "Drift evaluation",
    "train": "Challenger trained",
    "gate": "Quality gate",
    "shadow": "Shadow comparison",
    "canary_started": "Canary opened",
}


def _fmt_stage(stage: dict[str, Any]) -> list[str]:
    name = stage.get("stage", "?")
    detail = stage.get("detail", {})
    lines = [f"| {STAGE_LABEL.get(name, name)} |"]

    if name == "monitor":
        signals = detail.get("signals", {})
        share = signals.get("data_drift_share")
        lines[0] += f" trigger=`{detail.get('trigger')}` severity=`{detail.get('severity')}`"
        if share is not None:
            lines[0] += f" drift_share=`{share:.2f}`"
        columns = signals.get("data_drift_columns") or []
        if columns:
            lines[0] += f" columns=`{', '.join(columns)}`"
    elif name == "train":
        metrics = detail.get("metrics", {})
        lines[0] += (
            f" v`{detail.get('version')}`"
            f" roc_auc=`{(metrics.get('roc_auc') or 0):.4f}`"
            f" recall=`{(metrics.get('recall') or 0):.4f}`"
        )
    elif name == "gate":
        lines[0] += f" passed=`{detail.get('passed')}` — {'; '.join(detail.get('reasons', []))}"
    elif name == "shadow":
        lines[0] += (
            f" agreement=`{detail.get('agreement_rate')}`"
            f" mean_delta=`{detail.get('mean_abs_delta')}`"
            f" ready=`{detail.get('ready')}`"
        )
    elif name == "canary_started":
        lines[0] += f" at `{detail.get('percent')}%`"

    lines[0] += " |"
    return lines


def render(report: dict[str, Any]) -> str:
    """Build the summary Markdown."""
    status = report.get("status", "unknown")
    out = [
        f"## {STATUS_ICON.get(status, 'ℹ️')} Retraining: `{status}`",
        "",
    ]

    if reason := report.get("reason"):
        out += [f"**Reason:** {reason}", ""]
    if reasons := report.get("reasons"):
        out += [f"**Reasons:** {'; '.join(reasons)}", ""]

    if challenger := report.get("challenger_version"):
        out += [f"**Challenger:** v{challenger}"]
    if champion := report.get("champion_version"):
        out += [f"**Champion:** v{champion}"]
    if challenger or champion:
        out.append("")

    stages = report.get("stages", [])
    if stages:
        out += ["| Stage | Result |", "|---|---|"]
        for stage in stages:
            row = _fmt_stage(stage)[0]
            # Split the single "| label | detail |" line into two cells.
            cells = row.strip().strip("|").split("|", 1)
            out.append(f"| {cells[0].strip()} | {cells[1].strip()} |")
        out.append("")

    out.append(
        "<sub>Produced by `scripts/ci_summary.py`; every value above is from the run, "
        "not an estimate.</sub>"
    )
    return "\n".join(out)


def main() -> int:
    """Entrypoint: read a JSON report, write Markdown to stdout."""
    if len(sys.argv) != 2:
        print("usage: ci_summary.py <report.json>", file=sys.stderr)
        return 2

    path = Path(sys.argv[1])
    if not path.exists():
        print("## ⚪ Retraining report missing\n\nNo output file was produced.")
        return 0

    report = json.loads(path.read_text())
    if isinstance(report, list):
        report = report[-1] if report else {}
    print(render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())

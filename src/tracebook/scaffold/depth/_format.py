"""Human-readable bounds without attributing a symptom to the engine or adapter."""

from __future__ import annotations

import shlex


def _detail(row: dict) -> str:
    reason = row["reason"]
    if reason == "missing_tail":
        order = row["missing"]
        return (
            f"The queue matches up to missing order {order['order_id']} at {order['price']:g}. "
            "Cause unknown."
        )
    if reason == "initial_difference":
        return "The first insertion already differs. No passing baseline."
    if reason == "other_difference":
        return "Another difference stopped the measurement. No cutoff established."
    if reason == "inconsistent_snapshot":
        return "The explicit snapshot disagrees with the observation. No reliable cutoff."
    if reason == "timeout":
        return f"Timeout during {row['phase']}. No reliable cutoff."
    return f"Adapter failure during {row['phase']}. No reliable cutoff."


def render(report: dict) -> str:
    lines = []
    if engine := report["engine"]:
        lines.append(f"{engine['name']!r}  {engine['version']!r}  {engine['language']!r}")
    lines.append("Levels use one order per price. Orders share one price.")
    for row in report["checks"]:
        passed = row["last_pass"] if row["last_pass"] is not None else "none"
        text = (
            f"{row['status'].upper():9}  {row['name']:11}  "
            f"last pass {passed}  requested {row['requested']}"
        )
        if row["first_failure"] is not None:
            text += f"  first failure at event {row['first_failure']}"
        lines.append(text)
        if row["status"] == "pass":
            continue
        lines.append("  " + _detail(row))
        if row.get("error"):
            lines.append(f"  {row['error']}")
        if diff := row["divergence"]:
            lines.append(f"  {diff['path']}  {diff['message']}")
            if diff["category"] != "protocol":
                lines.append(f"  expected {diff['reference']!r}  observed {diff['candidate']!r}")
            if diff.get("close_error"):
                lines.append(f"  {diff['close_error']}")
    if report["skipped"]:
        lines.append("Not measured  " + ", ".join(report["skipped"]))
    if first := report["first_failure"]:
        if "path" in first:
            lines.append(
                f"First failing sequence saved  {first['name']}  {first['event_count']} events"
            )
            lines.append(
                "Append the original candidate options and command to replay these inputs."
            )
            lines.append("  " + shlex.join(["tracebook", "run", first["path"]]))
            lines.append(
                "For the same per-event snapshot reads, append those options to this probe."
            )
        else:
            lines.append(
                "To save the first failure, add --save-trace failure.jsonl before --candidate."
            )
        limits = report["limits"]
        lines.append(
            f"  tracebook probe-depth --levels {limits['levels']} --orders {limits['orders']}"
        )
    lines.append("A pass covers only the tested range.")
    return "\n".join(lines)

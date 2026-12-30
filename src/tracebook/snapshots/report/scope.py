"""Explain what can and cannot be inferred from the supplied exports."""

from __future__ import annotations

from html import escape

LABELS = {
    "depth": "level totals",
    "orders": "orders",
    "priority": "relative queue order",
    "owners": "owners",
    "fills": "ordered fills",
    "outcomes": "order outcomes",
    "checkpoint": "checkpoint alignment",
    "initial_state": "initial book",
    "intermediate_state": "intermediate books",
    "input_trace": "input equivalence",
    "engine_inputs": "delivery to each engine",
    "unsampled_events": "unsampled states",
    "after_last_checkpoint": "states after the last checkpoint",
    "deeper_levels": "deeper levels",
}


def _line(name: str, value: str) -> str:
    return f"<dt>{escape(name)}</dt><dd>{escape(value)}</dd>"


def coverage(report: dict) -> str:
    rows = []
    if "checked" in report:
        rows.append(_line("Compared", ", ".join(LABELS[key] for key in report["checked"])))
    if counts := report.get("checked_checkpoints"):
        rows.append(
            _line("Checkpoints by field", " · ".join(f"{counts[k]:,} {LABELS[k]}" for k in counts))
        )
    if orders := report.get("order_coverage"):
        rows.append(
            _line(
                "Shared orders",
                f"{orders['shared_at_level']:,} at the same price and side · "
                f"{orders['owners_compared']:,} owner comparisons",
            )
        )
        rows.append(
            _line(
                "Comparable queues",
                f"{orders['shared_priority_queues']:,} with at least two shared orders",
            )
        )
    if inputs := report.get("input_digests"):
        if inputs["mode"] == "rehashed":
            description = (
                f"Rehashed {inputs['hashed_events']:,} of {inputs['trace_events']:,} "
                "supplied events and checked both exports."
            )
        else:
            description = "Both exports declared matching digests. No trace was supplied."
        rows.append(_line("Input evidence", description))
        rows.append(_line("Last prefix", inputs["last_sha256"]))
    if scope := report.get("scope"):
        rows.append(
            _line(
                "Depth limit",
                f"Best {scope['levels_per_side']:,} per side and market. Omitted levels "
                f"· {scope['expected_omitted_levels']:,} expected, "
                f"{scope['actual_omitted_levels']:,} actual",
            )
        )
    if point := report.get("checkpoint"):
        rows.append(
            _line(
                "Event index",
                " · ".join(
                    f"{k} {v if v is not None else 'unavailable'}" for k, v in point.items()
                ),
            )
        )
    rows.append(_line("Unchecked", ", ".join(LABELS[k] for k in report["unchecked"])))
    return '<section class="scope"><h2>Coverage</h2><dl>' + "".join(rows) + "</dl></section>"

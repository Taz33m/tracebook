"""Present the comparison at the level of detail the exports support."""

from __future__ import annotations

from html import escape

from .levels import levels
from .logs import logs
from .projections import mappings
from .scope import coverage
from .summary import overview


def verdict(report: dict) -> str:
    if "checkpoints" in report:
        if first := report["first_difference"]:
            index = first["index"]
            return f"First difference at event {index:,}" if index else "Initial books differ"
        if report["sampling"]["skipped_events"]:
            return "Sampled checkpoints agree"
        return "Compared checkpoints agree"
    if report["matches"]:
        return "Compared observations agree"
    if report["differences"] or report["missing_symbols"] or report["unexpected_symbols"]:
        return "Books differ"
    return "Books agree, execution records differ"


def body(report: dict, *, heading: str = "h1") -> str:
    state = "ok" if report["matches"] else "bad"
    title = escape(verdict(report))
    observations: dict | None = report
    if "checkpoints" in report:
        first = report["first_difference"]
        observations = first["report"] if first else None
    market = f' · {escape(report["symbol"])}' if "symbol" in report else ""
    unit = "Checkpoint comparison" if "checkpoints" in report else "Snapshot comparison"
    details = levels(observations) + logs(observations) if observations else ""
    return (
        f'<div class="finding {state}"><p class="label">{unit}{market}</p>'
        f"<{heading}>{title}</{heading}></div>"
        + overview(report)
        + details
        + coverage(report)
        + mappings(report)
    )

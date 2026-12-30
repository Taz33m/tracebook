"""Give the earliest observed difference and separate it from the final state."""

from __future__ import annotations

from html import escape


def _metric(name: str, value: str) -> str:
    return f"<div><dt>{escape(name)}</dt><dd>{escape(value)}</dd></div>"


def _mark(index: int, text: str, status: str) -> str:
    name = f"Event {index:,}" if index else "Initial book"
    return f'<li class="{status}"><strong>{name}</strong>{text}</li>'


def _observations(report: dict) -> str:
    points = []
    last = report["last_index"]
    if first := report["first_difference"]:
        if first["previous_match"] is not None:
            points.append(_mark(first["previous_match"], "Prior match", "ok"))
        points.append(_mark(first["index"], "First difference", "bad"))
        if first["next_match"] is not None and first["next_match"] != last:
            points.append(_mark(first["next_match"], "Match restored", "ok"))
    if not first or first["index"] != last:
        points.append(
            _mark(
                last,
                "Final match" if report["last_matches"] else "Final difference",
                "ok" if report["last_matches"] else "bad",
            )
        )
    return '<ol class="marks" aria-label="Selected checkpoints">' + "".join(points) + "</ol>"


def overview(report: dict) -> str:
    metrics = []
    details = ""
    if "checkpoints" in report:
        sample = report["sampling"]
        metrics.append(_metric("Checkpoints", f"{report['checkpoints']:,}"))
        metrics.append(_metric("Different", f"{report['different_checkpoints']:,}"))
        metrics.append(_metric("States skipped", f"{sample['skipped_events']:,}"))
        metrics.append(_metric("Largest gap", f"{sample['largest_skip']:,} skipped"))
        details = _observations(report)
        if sample["skipped_events"]:
            details += (
                '<p class="notice">Only sampled states were compared. '
                "A change between checkpoints can go undetected.</p>"
            )
        if "expected_last_index" in report:
            details += (
                "<p>Both series end at the requested "
                f'event index {report["expected_last_index"]:,}.</p>'
            )
        else:
            details += "<p>The intended end of the input was not verified.</p>"
    else:
        metrics.append(_metric("Price levels", f"{report['levels']:,}"))
        metrics.append(_metric("Changed levels", f"{len(report['differences']):,}"))
        for key, label in (("fills", "Fills"), ("outcomes", "Outcomes")):
            if log := report.get(key):
                first = log["first_difference"]
                metrics.append(
                    _metric(label, f"Diff at {first['position']:,}" if first else "Match")
                )
    return '<dl class="metrics">' + "".join(metrics) + "</dl>" + details

"""Render observations from one conformance run as a portable GitHub replay."""

from __future__ import annotations

import html
import json
from collections.abc import Collection, Sequence
from pathlib import Path

from ..events import MarketEvent
from .compare import ConformanceReport, Divergence, ReplayStep
from .model import Observation, canonical_decimal

REPLAY_WINDOW = 8


def _html(value: str) -> str:
    # Blank lines would terminate a raw HTML block in GitHub Markdown.
    return html.escape(value).replace("\r", "&#13;").replace("\n", "&#10;")


def _pre(value: object) -> str:
    return "<pre>" + _html(json.dumps(value, ensure_ascii=False, sort_keys=True)) + "</pre>"


def _action(event: MarketEvent) -> str:
    if event.op == "new" and event.side is not None:
        parts = [
            event.side.name.title(),
            canonical_decimal(event.quantity),
            event.symbol,
            event.order_type.name,
        ]
    else:
        parts = [event.op.title(), event.symbol]
        if event.quantity is not None:
            parts.append(f"qty {canonical_decimal(event.quantity)}")
    if event.price is not None and (event.op != "new" or event.order_type.name != "MARKET"):
        parts.append(f"@ {canonical_decimal(event.price)}")
    if event.order_id is not None:
        parts.append(f"· order {event.order_id}")
    return " ".join(parts)


def _table(headers: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    # Raw HTML blocks keep adapter data literal even when embedded in Markdown.
    heading = "".join(f"<th>{_html(label)}</th>" for label in headers)
    body = ["<tr>" + "".join(f"<td>{_html(cell)}</td>" for cell in row) + "</tr>" for row in rows]
    return "\n".join(
        ["<table>", f"<thead><tr>{heading}</tr></thead>", "<tbody>", *body, "</tbody></table>"]
    )


def _observation_row(label: str, obs: Observation | None) -> tuple[str, ...]:
    if obs is None:
        return label, "No valid observation", "—", "—"
    outcome = obs.outcome.status
    if obs.outcome.reason:
        outcome += f" ({obs.outcome.reason})"
    return label, outcome, str(obs.resting_order_count), str(len(obs.trades))


def _step(step: ReplayStep, expanded: bool) -> str:
    index = step.reference.index
    peers = [("Reference", step.reference), ("Candidate", step.candidate)]
    parts = [
        "<details open>" if expanded else "<details>",
        f"<summary>{index} · {_html(_action(step.event))}</summary>",
        "",
        _table(
            ("Engine", "Outcome", "Resting orders", "Fills"),
            [_observation_row(label, obs) for label, obs in peers],
        ),
    ]
    fills = [
        (
            label,
            str(i),
            str(fill.buy_order_id),
            str(fill.sell_order_id),
            fill.symbol,
            fill.quantity,
            fill.price,
        )
        for label, obs in peers
        if obs is not None
        for i, fill in enumerate(obs.trades, 1)
    ]
    if fills:
        parts.extend(
            [
                "",
                _table(
                    ("Engine", "Fill", "Buy order", "Sell order", "Symbol", "Quantity", "Price"),
                    fills,
                ),
            ]
        )
    parts.extend(["", "**Input event**", "", _pre(step.event.to_dict()), "", "</details>"])
    return "\n".join(parts)


def _comparison_position(diff: Divergence, final_snapshot: bool) -> tuple[str, str]:
    if diff.kind == "adapter_close_error":
        return "Stage", "Adapter shutdown"
    if final_snapshot:
        return "Stage", "Final snapshot"
    if diff.category == "protocol" and diff.path == "$.state":
        return "Stage", f"Snapshot after event {diff.event_index}"
    return "Comparison at event", str(diff.event_index)


def render_replay(report: ConformanceReport, steps: Collection[ReplayStep]) -> str:
    """Render the measured event window and the normal comparator's terminal verdict."""
    engine = report.candidate_engine
    parts = [
        "# Matching-engine replay",
        "",
        f"<p>Candidate: <strong>{_html(engine.name)}</strong> · {_html(engine.version)}</p>",
        "",
    ]
    divergence = report.divergence
    if divergence is None:
        parts.append(
            f"**Conformant.** Compared {report.compared_events} of {report.event_count} events."
        )
    else:
        # The comparator records a final reference hash only after all event
        # observations agree. The final snapshot reuses the last event index.
        final_snapshot = report.final_state_hash is not None or divergence.event_index == 0
        position, location = _comparison_position(divergence, final_snapshot)
        if divergence.category == "protocol":
            verdict = "Adapter error"
        else:
            verdict = (
                "Final state differs"
                if final_snapshot
                else f"First difference at event {divergence.event_index}"
            )
            if divergence.close_error:
                verdict += " and adapter shutdown failed"
        coverage = f"Compared {report.compared_events} of {report.event_count} events."
        if any(step.candidate is None for step in steps):
            # The comparator counts the failing attempt even when the adapter
            # cannot supply an observation for the last event.
            coverage = (
                f"Candidate observation missing at event {report.compared_events} "
                f"of {report.event_count}."
            )
        parts.append(f"**{verdict}.** {coverage}")
        parts.extend(
            [
                "",
                _table(
                    (position, "Field", "Reference", "Candidate"),
                    [
                        (
                            location,
                            divergence.path,
                            json.dumps(divergence.reference, ensure_ascii=False),
                            json.dumps(divergence.candidate, ensure_ascii=False),
                        )
                    ],
                ),
                "",
                "<p>" + _html(divergence.message) + "</p>",
            ]
        )
        if divergence.close_error:
            parts.extend(
                ["", "<p><strong>Shutdown</strong> · " + _html(divergence.close_error) + "</p>"]
            )
    if steps:
        start = report.compared_events - len(steps) + 1
        parts.extend(
            [
                "",
                "## Event replay",
                "",
                f"Showing events {start}–{report.compared_events}. "
                "Expand an event to inspect the input and ordered fills.",
            ]
        )
        for step in steps:
            parts.extend(
                [
                    "",
                    _step(step, step.reference.index == report.compared_events),
                ]
            )
    parts.extend(
        [
            "",
            "## Run details",
            "",
            _table(
                ("Engine", "Name", "Version", "Language"),
                [
                    (role, peer.name, peer.version, peer.language)
                    for role, peer in (
                        ("Reference", report.reference_engine),
                        ("Candidate", report.candidate_engine),
                    )
                ],
            ),
            "",
            "**Trace**",
            "",
            _pre(
                {
                    "file": Path(report.trace_name).name if report.trace_name else None,
                    "sha256": report.trace_hash,
                }
            ),
            "",
            "**Configuration**",
            "",
            _pre(report.config.to_dict()),
        ]
    )
    for label, metadata in (
        ("Candidate revision", report.candidate_engine.revision),
        ("Candidate snapshot", report.candidate_engine.snapshot_id),
        ("Reference final state hash", report.final_state_hash),
    ):
        if metadata is not None:
            parts.extend(["", f"**{label}**", "", _pre(metadata)])
    return "\n".join(parts) + "\n"

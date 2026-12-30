"""Show actual minus expected without re-rounding either export."""

from __future__ import annotations

from html import escape

from ..numbers import SCALE, UNIT, display


def _scaled(total: str) -> int:
    # Aggregates can be larger than the allowed size of any individual order.
    whole, _, fraction = total.partition(".")
    return int(whole) * UNIT + int(fraction.ljust(SCALE, "0"))


def amount(expected: str, actual: str) -> str:
    delta = _scaled(actual) - _scaled(expected)
    text = ("+" if delta > 0 else "") + display(delta)
    return f'<span class="delta{" changed" if delta else ""}">{text}</span>'


def pair(label: str, expected: str, actual: str, *, delta: bool = False) -> str:
    change = amount(expected, actual) if delta else ""
    return (
        f'<tr><th scope="row">{escape(label)}</th><td>{escape(expected)}</td>'
        f"<td>{escape(actual)}{change}</td></tr>"
    )


def table(name: str, rows: str) -> str:
    return (
        f"<table><caption>{escape(name)}</caption><thead><tr>"
        '<th scope="col">Measure</th><th scope="col">Expected</th>'
        f'<th scope="col">Actual</th></tr></thead><tbody>{rows}</tbody></table>'
    )


def queue_changes(queue: dict) -> str:
    rows = []
    for key, label, left in (
        ("missing", "Missing order", True),
        ("unexpected", "Extra order", False),
    ):
        for order in queue[key]:
            rows.append(pair(label, order if left else "—", "—" if left else order))
    if moved := queue["first_shared_priority_change"]:
        rows.append(
            pair(f"Shared position {moved['position']}", moved["expected"], moved["actual"])
        )
    for resized in queue["resized"]:
        rows.append(
            pair(f"Order {resized['order_id']}", resized["expected"], resized["actual"], delta=True)
        )
    for owner in queue["reassigned"]:
        rows.append(pair(f"Owner of {owner['order_id']}", owner["expected"], owner["actual"]))
    return "".join(rows)


def level(change: dict) -> str:
    name = f"{change['symbol']} · {change['side'].upper()} @ {change['price']}"
    left, right = change["expected"], change["actual"]
    rows = pair("Remaining", left["quantity"], right["quantity"], delta=True)
    if "orders" in left:
        rows += pair("Order count", str(left["orders"]), str(right["orders"]))
    if queue := change.get("queue"):
        rows += queue_changes(queue)
    return table(name, rows)


def levels(report: dict) -> str:
    entries = []
    for key, title in (
        ("missing_symbols", "Missing market"),
        ("unexpected_symbols", "Extra market"),
    ):
        for symbol in report[key]:
            entries.append(f"<p>{title} <bdi>{escape(symbol)}</bdi></p>")
    entries.extend(level(change) for change in report["differences"])
    if not entries:
        return ""
    return "<section><h2>Book differences</h2>" + "".join(entries) + "</section>"

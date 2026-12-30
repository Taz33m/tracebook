"""Preserve the first ordered execution or status discrepancy in an export."""

from .levels import pair, table


def _log(name: str, data: dict) -> str:
    total = pair("Records", str(data["expected"]), str(data["actual"]))
    change = data["first_difference"]
    if change is None:
        return table(name + " · Match", total)
    left, right = change["expected"], change["actual"]
    if left is None or right is None:
        total += pair(
            "Record",
            "Absent" if left is None else "Present",
            "Absent" if right is None else "Present",
        )
    rows = []
    labels = {
        "symbol": "Market",
        "buy_order_id": "Buy order",
        "sell_order_id": "Sell order",
        "price": "Price",
        "quantity": "Quantity",
        "status": "Status",
        "reason": "Reason",
    }
    for field, label in labels.items():
        if field in (left or {}) or field in (right or {}):
            a = (left or {}).get(field)
            b = (right or {}).get(field)
            if a is None and b is None:
                continue
            rows.append(
                pair(
                    label,
                    a if a is not None else "—",
                    b if b is not None else "—",
                    delta=field in ("price", "quantity") and a is not None and b is not None,
                )
            )
    return table(f"{name} · First difference at record {change['position']}", total + "".join(rows))


def logs(report: dict) -> str:
    parts = [
        _log(title, report[k])
        for k, title in (("fills", "Fills"), ("outcomes", "Outcomes"))
        if k in report
    ]
    return "<section><h2>Execution evidence</h2>" + "".join(parts) + "</section>" if parts else ""

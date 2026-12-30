"""Explain which source fields and units were compared, without file paths."""

from __future__ import annotations

import json
from html import escape


def mappings(report: dict) -> str:
    items = []
    for key, spec in report.get("projections", {}).items():
        text = json.dumps(spec, ensure_ascii=False, sort_keys=True, indent=2)
        items.append(f"<h3>{escape(key.capitalize())} export</h3><pre>{escape(text)}</pre>")
    if not items:
        return ""
    return "<details><summary>Source fields and units</summary>" + "".join(items) + "</details>"

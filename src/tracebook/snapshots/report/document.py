"""Render a portable document with no network or script dependencies."""

from html import escape
from importlib.resources import files

from .body import body, verdict


def stylesheet() -> str:
    return files(__package__).joinpath("report.css").read_text(encoding="utf-8")


def document(report: dict) -> str:
    title = escape(verdict(report))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{title} · Tracebook</title>
<style>{stylesheet()}</style>
</head>
<body>
<header class="mast"><strong>Tracebook</strong><span>Local comparison</span></header>
<main>{body(report)}</main>
<footer><span>Changes use actual minus expected.</span>
<span>Only the listed observations were checked.</span></footer>
</body>
</html>
"""

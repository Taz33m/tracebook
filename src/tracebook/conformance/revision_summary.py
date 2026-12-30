"""Render local review and CI results from the same per-case gate."""

from __future__ import annotations

import html
import json
from xml.etree import ElementTree as ET  # nosec B405

from .revisions import Comparison, RevisionReport, Run


def _label(text: str) -> str:
    # Escape controls and unpaired surrogates before XML/HTML serialization.
    return "".join(
        (
            f"\\u{ord(ch):04x}"
            if ord(ch) < 32 or 0xD800 <= ord(ch) <= 0xDFFF or ord(ch) in (0xFFFE, 0xFFFF)
            else ch
        )
        for ch in text
    )


def _location(run: Run) -> str:
    report = run.report
    diff = report.divergence
    if not diff:
        return f"Pass ({report.compared_events} events)"
    if diff.kind == "adapter_close_error":
        return "Adapter shutdown"
    where = "Final snapshot" if report.final_state_hash is not None else f"Event {diff.event_index}"
    return f"{where} · {diff.category} · {diff.path}"


def _result(pair: Comparison, strict: bool) -> str:
    if pair.status == "unmeasured":
        return "error"
    if pair.status in {"regression", "changed_failure"} or (
        strict and pair.status == "same_failure"
    ):
        return "failure"
    return "system-out"


def junit(report: RevisionReport) -> bytes:
    root = ET.Element("testsuite", name="Tracebook revisions", tests=str(len(report.cases)))
    for pair in report.cases:
        case = ET.SubElement(
            root, "testcase", name=_label(pair.case.name), classname="tracebook.compare"
        )
        outcome = _result(pair, report.strict)
        attrs = {} if outcome == "system-out" else {"message": pair.status, "type": pair.status}
        detail = ET.SubElement(case, outcome, attrs)
        detail.text = (
            f"{pair.status}\nBaseline: {_location(pair.baseline)}"
            f"\nCandidate: {_location(pair.candidate)}"
        )
        if pair.failure_change:
            detail.text += "\n" + json.dumps(pair.failure_change, sort_keys=True)
    for kind in ("failure", "error"):
        root.set(kind + "s", str(len(root.findall(f"testcase/{kind}"))))
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def markdown(report: RevisionReport, data: dict) -> str:
    verdict = {0: "Gate passed", 1: "Changes require review", 2: "Comparison incomplete"}[
        report.exit_code
    ]
    out = [
        f"# {verdict}",
        "",
        " · ".join(
            f"{count} {key.replace('_', ' ')}" for key, count in data["counts"].items() if count
        ),
        "",
        "Each run stops at its first difference. An unchanged failure can hide later changes.",
        "",
        "<table>",
        "<thead><tr><th>Case</th><th>Result</th><th>Baseline</th>"
        "<th>Candidate</th><th>Replay</th></tr></thead>",
        "<tbody>",
    ]
    rows = zip(report.cases, data["cases"])
    for pair, row in sorted(rows, key=lambda r: _result(r[0], report.strict)):
        case_id = row["case_id"]
        source = html.escape(_label(pair.case.name))
        links = f'<a href="{case_id}/events.jsonl">Input</a>'
        if "reduction" in row:
            count = len(row["reduction"]["retained_positions"])
            links += f' · <a href="{case_id}/reduced/events.jsonl">Reduced to {count}</a>'
        cells = [f"<code>{source}</code>", pair.status.replace("_", " ")]
        for role, run in (("baseline", pair.baseline), ("candidate", pair.candidate)):
            cells.append(f'<a href="{case_id}/{role}.json">{html.escape(_location(run))}</a>')
        out.append("<tr>" + "".join(f"<td>{text}</td>" for text in [*cells, links]) + "</tr>")
    return "\n".join([*out, "</tbody>", "</table>", ""])

"""Bind a draft or reviewed field map without copying raw events into a project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import BinaryIO, Iterable

from ..events import MarketEvent

from ..recording import check_recording, propose_mapping
from ..recording._files import MAX_MAPPING, mapping_file


def recording_files(
    source: Path | BinaryIO,
    operation_field: str | None,
    input_format: str,
    reviewed_map: Path | None = None,
    *,
    expected: Iterable[MarketEvent] | None = None,
) -> dict[str, bytes]:
    if reviewed_map is not None:
        if operation_field is not None:
            raise ValueError("--reviewed-map already specifies the operation field")
        mapping, data = mapping_file(reviewed_map)
        report = check_recording(source, mapping, input_format=input_format, expected=expected)
        return {
            "mapping.json": data,
            "recording-check.json": (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
        }
    draft = propose_mapping(source, operation_field=operation_field, input_format=input_format)
    if draft["operation_field"] is None:
        raise ValueError("no unique operation selector, inspect first or set --operation-field")
    encoded = (json.dumps(draft, indent=2, ensure_ascii=True) + "\n").encode()
    if len(encoded) > MAX_MAPPING:
        raise ValueError("mapping too large, provide a smaller representative recording")
    return {"mapping.json": encoded}


def annotate(
    language: str, filename: str, files: dict[str, bytes], input_format: str, candidate: str
) -> dict[str, bytes]:
    """Keep native labels, data and paths out of executable code and guide commands."""
    draft = json.loads(files["mapping.json"])
    reviewed = "recording-check.json" in files
    groups: dict[str, list[int]] = {}
    rows = []
    for index, variant in enumerate(draft["variants"]):
        hint = variant["op"] if reviewed else variant["observations"].get("suggested_op")
        if hint not in {"new", "reduce", "cancel", "replace", "clear"}:
            rows.append(f"| {index} | {variant['observations']['rows']} | Review required |")
            continue
        hook = "submit" if hint == "new" else hint
        label = hook.title() if language == "go" else hook
        if reviewed:
            mode = variant.get("quantity_mode") or "—"
            rows.append(f"| {index} | {mode} | `{label}` |")
        else:
            rows.append(f"| {index} | {variant['observations']['rows']} | Check `{label}` |")
        groups.setdefault(hook, []).append(index)
    code = files[filename].decode("utf-8")
    for hook, indices in groups.items():
        anchor = {
            "node": f"  {hook}(",
            "java": f"    public Reply {hook}(",
            "cpp": f"    Reply {hook}(",
            "go": f"\t\t{hook.title()}:",
            "rust": f"    pub fn {hook}(",
            "python": f"    def {hook}(",
        }[language]
        prefix = {
            "node": "  //",
            "java": "    //",
            "cpp": "    //",
            "go": "\t\t//",
            "rust": "    //",
            "python": "    #",
        }[language]
        if code.count(anchor) != 1:
            raise ValueError(f"ambiguous {language} hook location for {hook}")
        comment = (
            f"{prefix} Review mapping.json variant indexes {', '.join(map(str, indices))} here."
        )
        code = code.replace(anchor, comment + "\n" + anchor)
    if reviewed:
        summary = json.loads(files["recording-check.json"])
        check = (
            "Matched the supplied normalized trace."
            if summary["expected_trace_checked"]
            else "No independent trace was checked."
        )
        intro = f"""## Bind the reviewed operations

All {summary['events']} commands translated. {check}
[Check the counts and trace
digest](recording-check.json) before replaying. This checks input coverage
only. No candidate engine was started.

Each index refers to a variant in [mapping.json](mapping.json), including
any missing from this recording. Keep the full mapping local.

| Index | Quantity meaning | Hook |
| ---: | --- | --- |
"""
    else:
        intro = """## Map the recorded operations

Open [mapping.json](mapping.json). Indexes below refer to the zero-based
`variants` array. Treat each suggestion as a question. Check quantity units,
side codes and whether a size is an absolute value or a decrement. Fill in
every operation, then set `reviewed` to `true`. Validate against an independently
normalized trace where possible. The draft includes field names and operation
codes. Review them before sharing.

| Index | Events | Suggested hook |
| ---: | ---: | --- |
"""
    source = (
        "commands.jsonl"
        if input_format == "jsonl"
        else f"commands.csv --input-format {input_format}"
    )
    pin = f" --expect-trace {summary['trace_sha256']}" if reviewed else ""
    guide = intro + "\n".join(rows) + f"""

Replace the input path with your recording. The translation contains order
data. Keep it local. Choose a new output name for subsequent translations.

```sh
tracebook record check /path/to/{source} --mapping mapping.json
tracebook record translate /path/to/{source} --mapping mapping.json{pin} --output native.jsonl
```

After implementing and testing the hooks, run the translated commands.

```sh
tracebook run native.jsonl --candidate {candidate}
```
"""
    return {
        **files,
        filename: code.encode(),
        ".gitignore": files.get(".gitignore", b"")
        + b"/mapping.json\n/native.jsonl\n/recording-check.json\n",
        "GETTING_STARTED.md": files["GETTING_STARTED.md"] + b"\n" + guide.encode(),
    }

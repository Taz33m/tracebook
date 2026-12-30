"""Language starters share the same fixtures and on-disk handoff."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..recording._files import expected_events
from ..recording._source import INPUT_FORMATS
from . import cpp, go, java, node, python, rust
from .checks import cases, extended_cases, fixtures
from .recording import annotate, recording_files
from .project import combine, publish

RENDERERS = {
    "node": node.render,
    "java": java.render,
    "cpp": cpp.render,
    "go": go.render,
    "rust": rust.render,
    "python": python.render,
}
COMMANDS = {
    "node": ("node --check engine.mjs", "node adapter.mjs", "engine.mjs"),
    "java": (
        "python -m pip install -r requirements.txt\npython build.py",
        "python adapter.py",
        "Engine.java",
    ),
    "cpp": (
        "python -m pip install -r requirements.txt\npython build.py",
        "python adapter.py",
        "engine.hpp",
    ),
    "python": ("python -m py_compile engine.py", "python engine.py", "engine.py"),
    "go": ("go build -o adapter .", "./adapter", "engine.go"),
    "rust": ("cargo build --locked", "target/debug/tracebook-adapter", "src/engine.rs"),
}


def register(commands) -> None:
    parser = commands.add_parser(
        "scaffold", help="Create a compilable adapter and failing native checks."
    )
    parser.add_argument(
        "--recording-format",
        choices=INPUT_FORMATS,
        help="Native recording format (default jsonl).",
    )
    parser.add_argument(
        "--reviewed-map",
        type=Path,
        metavar="FILE",
        help="Validate the entire recording with a reviewed mapping and copy that map locally.",
    )
    parser.add_argument(
        "--expected",
        type=Path,
        metavar="TRACE",
        help="Require a reviewed translation to match an independent normalized trace.",
    )
    parser.add_argument("language", choices=sorted(RENDERERS))
    parser.add_argument("destination", type=Path, help="New project directory.")
    parser.add_argument(
        "--from-recording",
        type=Path,
        metavar="FILE",
        help="Draft a mapping from local native commands (use - for stdin).",
    )
    parser.add_argument(
        "--operation-field", metavar="POINTER", help="Path to the native operation label."
    )


def guide(language: str) -> bytes:
    build, adapter, edit = COMMANDS[language]
    rows = "\n".join(f"| [`{c.name}`]({c.path}) | {c.expectation} |" for c in cases())
    extra = "\n".join(f"| [`{c.name}`]({c.path}) | {c.expectation} |" for c in extended_cases())
    return f"""# Run your first adapter check

Run these commands from the generated directory. Keep the Python environment
where you installed Tracebook active.

```sh
{build}
tracebook doctor . --candidate {adapter}
```

The new project builds before you bind the engine. Its checks should fail
until you implement the hooks in [`{edit}`]({edit}). Follow the [native
guide](README.md), rebuild and rerun. Each case uses a fresh engine.

| Trace | Expected behavior |
| --- | --- |
{rows}

To inspect a single case or adapt a copy to your engine, run it directly.

```sh
tracebook run checks/fifo.jsonl --candidate {adapter}
```

## Test more edge cases

```sh
tracebook doctor . --extended --candidate {adapter}
tracebook doctor . --extended --only level-sweep --candidate {adapter}
```

| Extra trace | Expected behavior |
| --- | --- |
{extra}

Keep the original checks unchanged for `doctor`. A green diagnosis covers
these examples only. Qualify the profile your engine implements separately.
""".encode()


def run(args: argparse.Namespace) -> int:
    if args.expected is not None and args.reviewed_map is None:
        raise ValueError("--expected requires --reviewed-map")
    language = args.language
    parts = combine(
        RENDERERS[language](), fixtures(extended=True), {"GETTING_STARTED.md": guide(language)}
    )
    if args.from_recording is not None:
        source = sys.stdin.buffer if args.from_recording == Path("-") else args.from_recording
        kind = args.recording_format or "jsonl"
        parts = combine(
            parts,
            recording_files(
                source,
                args.operation_field,
                kind,
                args.reviewed_map,
                expected=expected_events(str(args.from_recording), args.expected),
            ),
        )
        parts = annotate(language, COMMANDS[language][2], parts, kind, COMMANDS[language][1])
    elif args.reviewed_map is not None:
        raise ValueError("--reviewed-map requires --from-recording")
    elif args.operation_field is not None or args.recording_format is not None:
        raise ValueError("--operation-field and --recording-format require --from-recording")
    target = publish(args.destination, parts)
    if args.reviewed_map is not None:
        print("Checked input translation. Keep the copied mapping.json local.")
    elif args.from_recording is not None:
        print("Review mapping.json before translation. Operation labels and field names are local.")
    print(f"Created {language} adapter in {target}")
    print(f"Open {target/'GETTING_STARTED.md'} to run the checks and bind your engine.")
    return 0

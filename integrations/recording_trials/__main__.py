"""Run a local trial against an existing PythonMatchingEngine checkout."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from .evidence import compare_evidence
from .oracle import NativeRun, measure_native
from .runtime import native_runtime
from .sessions import REVISION, SESSIONS, reviewed_mapping
from .trial import evaluate, negative_controls


def run(checkout: Path, mode: str, ticker: str | None) -> dict:
    if mode == "mapping":
        selected = next((s for s in SESSIONS if s.ticker == ticker), None)
        if selected is None:
            raise ValueError("select exactly one --session to export a reviewed mapping")
        selected.read(checkout)
        return reviewed_mapping(selected)

    expected = json.loads(Path(__file__).with_name("expected.json").read_bytes())
    captures = {s: s.read(checkout) for s in SESSIONS if ticker in (None, s.ticker)}
    if not captures or mode not in {"pinned", "live", "oracle"}:
        raise ValueError("unknown session or trial mode")
    results = {}
    context = native_runtime(checkout, captures) if mode != "pinned" else nullcontext(None)
    with context as runtime:
        for session, data in captures.items():
            pin = expected[session.ticker]
            native = NativeRun(session, *runtime) if runtime is not None else None
            if mode == "oracle" and native is not None:
                result = measure_native(native)
                compare_evidence(pin, result)
            else:
                result = evaluate(session, data, pin, native)
            results[session.ticker] = {"input_sha256": session.sha256, **result}
            if mode == "live" and native is not None:
                results[session.ticker]["detected_at_event"] = negative_controls(
                    session, data, native.prefix
                )
    return {"mode": mode, "upstream_revision": REVISION, "sessions": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Local root of the pinned upstream checkout.")
    parser.add_argument(
        "--session", choices=[s.ticker for s in SESSIONS], help="Run one session only."
    )
    parser.add_argument(
        "--mode",
        choices=["pinned", "live", "oracle", "mapping"],
        default="pinned",
        help="Use frozen evidence (default), compare both engines, verify the native "
        "oracle alone, or print one verified session's mapping.",
    )
    args = parser.parse_args(argv)
    try:
        result = run(args.checkout.expanduser(), args.mode, args.session)
    except (ValueError, OSError, ImportError) as exc:
        print(f"Recording trial failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

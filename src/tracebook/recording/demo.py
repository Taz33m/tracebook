"""Replay the shipped observations without launching any native process."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

from .._version import __version__
from ._state import check_order_state
from .state_cli import describe

_SAMPLES = Path(__file__).with_name("samples")
_INTREPID = "intrepidkarthi/orderbook v0.32.0 + ec6b2c5b"
_CASES = {
    "affected": (_INTREPID, "original", 5),
    "control": (_INTREPID, "local patch", 5),
    "geseq": ("geseq/orderbook 088c6cfe", "native", 6),
    "node": ("nodejs-order-book 11.0.0", "native", 6),
}
_DIGESTS = {
    "affected": "f88ff2b1bc8aee1f950bb5b9145089c02a1f7545fb3eee8127ec9cae87ac203d",
    "control": "11e5f5049671e3bec52c6cde7efebef8b0c5ad6bfcae45b1e5eeb5aadbb1cd05",
    "geseq": "b84023e2ac6e4adeeb00232e53814d8b30e903a2b53d08b57858f32975dc85d3",
    "node": "9912873a763e17293a2c9bb1b75c661e14e7d9d621eab0a0b29b6aed044d3757",
}


def register(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("demo", help="Check bundled native recordings offline.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true", help="Print the full comparison as JSON.")
    mode.add_argument("--sample", choices=tuple(_CASES), help="Emit one raw JSONL capture.")


def _read(name: str) -> bytes:
    raw = (_SAMPLES / f"{name}.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGESTS[name]:
        raise ValueError(f"bundled {name} capture changed")
    return raw


def _check(name: str) -> dict:
    engine, variant, count = _CASES[name]
    report = check_order_state(io.BytesIO(_read(name)))
    expected = [2, 3, 4] if name == "affected" else []
    codes = ["status_disagreement", "terminal_resting", "terminal_remaining"]
    reproduced = (
        report["observations"] == count
        and report["orders"] == (5 if count == 5 else 2)
        and report["inconsistent_observations"] == len(expected)
        and report["consistent"] == (not expected)
        and report["violations"] == ({code: 3 for code in codes} if expected else {})
        and [ex["line"] for ex in report["examples"]] == expected
        and all(ex["violations"] == codes for ex in report["examples"])
    )
    return dict(engine=engine, variant=variant, reproduced=reproduced, report=report)


def run(args: argparse.Namespace) -> int:
    if args.sample:
        sys.stdout.buffer.write(_read(args.sample))
        return 0
    captures = {name: _check(name) for name in _CASES}
    reproduced = all(case["reproduced"] for case in captures.values())
    if args.json:
        print(
            json.dumps(
                dict(
                    artifact_type="tracebook.native_demo",
                    schema_version=1,
                    tracebook_version=__version__,
                    reproduced=reproduced,
                    captures=captures,
                ),
                indent=2,
            )
        )
    else:
        print("Tracebook | Recorded native observations (offline)")
        for case in captures.values():
            print(f"\n{case['engine']} ({case['variant']})")
            print(describe(case["report"]))
        if reproduced:
            print("\nReproduced. Order 2 reported FILLED with one lot still on the book.")
        else:
            print("\nThe recorded results did not reproduce.")
        print(
            "Inspect the original with: tracebook demo --sample affected | tracebook check-state -"
        )
    return int(not reproduced)

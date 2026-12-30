"""Repeat the checked-in pro-rata commands independently of the Go exporter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

_EXAMPLE = Path(__file__).resolve().parents[3] / "examples/snapshots/series/pro-rata.jsonl"


def commands(cycles: int, *, last_owner: int | None = None) -> Iterator[dict]:
    """Advance the client ID across cycles, optionally changing only the last buyer."""
    cycle = [json.loads(line) for line in _EXAMPLE.read_bytes().splitlines()]
    for repeat in range(cycles):
        for index, order in enumerate(cycle, 1):
            command = dict(order, order_id=order["order_id"] + repeat * len(cycle))
            if last_owner is not None and repeat + 1 == cycles and index == len(cycle):
                command["owner"] = last_owner
            yield command


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycles", type=int, help="Number of four-order cycles")
    parser.add_argument(
        "--last-owner", type=int, help="Override the last buyer to demonstrate an input mismatch"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.cycles <= 2**32 - 1:
        parser.error("cycles must be a positive 32-bit integer")
    for command in commands(args.cycles, last_owner=args.last_owner):
        print(json.dumps(command))


if __name__ == "__main__":
    main()

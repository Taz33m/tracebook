"""Rebuild the four-event educational replay from checked-in native exports."""

from __future__ import annotations

import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from tracebook.conformance.cli import main
from tracebook.snapshots.columns import projection
from tracebook.snapshots.compare import compare
from tracebook.snapshots.model import Snapshot
from tracebook.snapshots.numbers import UNIT, display
from tracebook.snapshots.series import compare_frames, read_frames

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/snapshots"
TRADES = EXAMPLES / "series/pro-rata.jsonl"


def books(every: int) -> tuple[list[Snapshot], list[Snapshot]]:
    sample = {1: "fine", 2: "coarse"}[every]
    stream = io.StringIO()
    with redirect_stdout(stream):
        code = main(
            [
                "snapshot",
                str(TRADES),
                "--emit",
                "frames",
                "--algorithm",
                "pro_rata",
                "--every",
                str(every),
            ]
        )
    if code != 0:
        raise ValueError("cannot reproduce reference series")
    stream.seek(0)
    expected = list(read_frames(stream, source="reference"))
    path = EXAMPLES / f"series/{sample}.jsonl"
    mapping = projection(json.loads((EXAMPLES / "go/checkpoint-map.json").read_bytes()))
    with path.open("rb") as raw:
        actual = list(read_frames(raw, source=str(path), mapping=mapping))
    return expected, actual


def inventory(book: Snapshot) -> dict:
    key = ("TEST", "ask", 100 * UNIT)
    if set(book.levels) - {key}:
        raise ValueError("the demo expects one ask level at 100")
    queue = book.levels.get(key, ())
    return {
        "total": display(sum(item.quantity for item in queue)),
        "orders": [[item.order_id, display(item.quantity)] for item in queue],
    }


def case(every: int, depth: bool) -> dict:
    expected, actual = books(every)
    report = compare_frames(expected, actual, depth_only=depth, expect_last=4)
    frames = []
    for ref, native in zip(expected, actual, strict=True):
        left, right = inventory(ref), inventory(native)
        if depth:
            del left["orders"], right["orders"]
        agrees = compare(ref, native, depth_only=depth)["matches"]
        if agrees != (left == right):
            raise ValueError("the demo would hide a compared field")
        frame = {"index": ref.checkpoint, "reference": left, "native": right, "matches": agrees}
        if not depth:
            expected_rows = next(iter(ref.levels.values()), ())
            actual_rows = next(iter(native.levels.values()), ())
            changes = []
            for a, b in zip(expected_rows, actual_rows, strict=True):
                if a.order_id != b.order_id:
                    raise ValueError("demo queue positions must agree before comparing sizes")
                diff = b.quantity - a.quantity
                changes.append(("+" if diff > 0 else "") + display(diff))
            frame["changes"] = changes
            total_change = sum(o.quantity for o in actual_rows) - sum(
                o.quantity for o in expected_rows
            )
            frame["totalChange"] = ("+" if total_change > 0 else "") + display(total_change)
        frames.append(frame)
    if report["different_checkpoints"] != sum(not f["matches"] for f in frames):
        raise ValueError("the demo would lose a compared field")
    return {"frames": frames, "different": report["different_checkpoints"]}


def bundle() -> str:
    commands = [json.loads(row) for row in TRADES.read_bytes().splitlines()]
    if len(commands) != 4 or any(
        row.get("op") != "new" or row.get("price") != 100 or row.get("symbol") != "TEST"
        for row in commands
    ):
        raise ValueError("unexpected scenario, review the viewer before publishing")
    data = {
        "events": [
            {"id": str(row["order_id"]), "side": row["side"], "size": str(row["quantity"])}
            for row in commands
        ],
        "cases": {
            f"{sample}-{fields}": case(every, fields == "depth")
            for sample, every in (("all", 1), ("even", 2))
            for fields in ("orders", "depth")
        },
    }
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def receipt() -> bytes:
    """Publish the same standalone four-frame report a local user can request."""
    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "frames.jsonl"
        output = Path(tmp) / "report.html"
        with reference.open("w", encoding="utf-8") as stream, redirect_stdout(stream):
            if main(["snapshot", str(TRADES), "--emit", "frames", "--algorithm", "pro_rata"]):
                raise ValueError("could not generate the report baseline")
        with redirect_stdout(io.StringIO()):
            code = main(
                [
                    "diff",
                    "--frames",
                    "--expect-last",
                    "4",
                    str(reference),
                    str(EXAMPLES / "series/fine.jsonl"),
                    "--actual-map",
                    str(EXAMPLES / "go/checkpoint-map.json"),
                    "--html",
                    str(output),
                ]
            )
        if code != 1:
            raise ValueError("expected a measurable order-level difference")
        return output.read_bytes()


if __name__ == "__main__":
    (ROOT / "viewer/pro-rata.html").write_bytes(receipt())
    (ROOT / "viewer/checkpoints.json").write_bytes(bundle().encode())

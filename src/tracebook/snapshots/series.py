"""Strict JSONL checkpoint streams, one indexed book per physical line."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from typing import Iterable, Iterator

from ..events import MarketEvent
from .columns import Projection
from .compare import compare
from .model import Snapshot
from .read import decode, parse_document
from .series_inputs import DeclaredSnapshot, InputCheck


def _checkpoint(data: object, spec: Projection, symbol: str | None) -> tuple[str, Snapshot]:
    if not isinstance(data, dict):
        raise ValueError("expected an indexed snapshot object")
    if data.get("type") == "snapshot":
        if set(data) != {"type", "index", "state"}:
            raise ValueError("protocol frame requires exactly type, index and state")
        return "protocol", parse_document(data, spec, symbol)
    if set(data) != {"index", "book"}:
        raise ValueError("expected a snapshot frame or exactly index and book")
    index = data["index"]
    if type(index) is not int or index < 0:
        raise ValueError("index must be a nonnegative JSON integer")
    book = parse_document(data["book"], spec, symbol)
    if book.checkpoint is not None:
        raise ValueError("nested protocol frame, provide one checkpoint index per line")
    return "native", replace(book, checkpoint=index)


def read_frames(
    lines: Iterable[bytes | str],
    *,
    source: str,
    mapping: Projection | None = None,
    symbol: str | None = None,
    input_digests: bool = False,
) -> Iterator[Snapshot]:
    """Decode lazily without ever guessing a checkpoint from the physical line number."""
    spec = mapping or Projection()
    previous = -1
    envelope = None
    has_ids = owners = None
    for number, raw in enumerate(lines, 1):
        try:
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if number == 1:
                line = line.removeprefix("\ufeff")
            if not line.strip():
                raise ValueError("blank checkpoint line")
            data = decode(line)
            if isinstance(data, dict) and "input_sha256" in data:
                if not input_digests:
                    raise ValueError("input_sha256 requires --input-digests or --input-trace")
                digest = data.pop("input_sha256")
            elif input_digests:
                raise ValueError("missing input_sha256 at the top level of the frame")
            kind, book = _checkpoint(data, spec, symbol)
            if input_digests:
                book = DeclaredSnapshot(**vars(book), input_sha256=digest)
            if envelope is not None and kind != envelope:
                raise ValueError("cannot mix native and protocol frames in one export")
            if book.checkpoint is None or book.checkpoint <= previous:
                raise ValueError(f"expected a strictly increasing event index after {previous}")
            # Empty books provide no evidence about the next row shape.
            # A non-empty stream must keep projecting the same order detail.
            if book.has_ids is not None:
                if has_ids is not None and has_ids != book.has_ids:
                    raise ValueError("order_id must appear at every nonempty checkpoint or none")
                if owners is not None and owners != book.owners:
                    raise ValueError("owner must appear at every nonempty checkpoint or none")
                has_ids, owners = book.has_ids, book.owners
            previous, envelope = book.checkpoint, kind
        except ValueError as exc:
            raise ValueError(f"{source}: line {number}: {exc}") from exc
        yield book
    if previous < 0:
        raise ValueError(f"{source}: expected at least one checkpoint")


@dataclass
class _Coverage:
    by_field: Counter[str] = field(default_factory=Counter)
    orders: Counter[str] = field(default_factory=Counter)
    omissions: Counter[str] = field(default_factory=Counter)

    def observe(self, report: dict) -> None:
        self.by_field["depth"] += 1
        if orders := report.get("order_coverage"):
            self.orders.update(orders)
            self.by_field["orders"] += 1
            # A single shared ID cannot distinguish queue permutations.
            self.by_field["priority"] += int(orders["shared_priority_queues"] > 0)
            self.by_field["owners"] += int(orders["owners_compared"] > 0)
        if scope := report.get("scope"):
            for key in ("expected_omitted_levels", "actual_omitted_levels"):
                self.omissions[key] += scope[key]

    def summarize(self, output: dict, levels_per_side: int | None) -> None:
        fields = ("depth", "orders", "priority", "owners")
        output["checked_checkpoints"] = {k: self.by_field[k] for k in fields}
        output["unchecked"].extend(k for k in fields if not self.by_field[k])
        if self.orders:
            output["order_coverage"] = dict(self.orders)
        if levels_per_side is not None:
            output["scope"] = dict(levels_per_side=levels_per_side, **self.omissions)
            output["unchecked"].append("deeper_levels")


def compare_frames(
    expected: Iterable[Snapshot],
    actual: Iterable[Snapshot],
    *,
    depth_only: bool = False,
    levels_per_side: int | None = None,
    expect_last: int | None = None,
    input_digests: bool = False,
    input_trace: Iterable[MarketEvent] | None = None,
) -> dict:
    """Check every pair, keeping the earliest disagreement even after recovery."""
    if expect_last is not None and (type(expect_last) is not int or expect_last < 0):
        raise ValueError("--expect-last must be a nonnegative integer")
    inputs = InputCheck(input_trace) if input_digests or input_trace is not None else None
    coverage = _Coverage()
    first_difference: dict | None = None
    previous = None
    different = 0
    skipped = largest_skip = 0
    for position, (left, right) in enumerate(zip_longest(expected, actual), 1):
        if left is None:
            raise ValueError(f"checkpoint {position}: expected stream ended before actual")
        if right is None:
            raise ValueError(f"checkpoint {position}: actual stream ended before expected")
        index = left.checkpoint
        if type(index) is not int or index < 0 or type(right.checkpoint) is not int:
            raise ValueError(f"checkpoint {position}: missing or invalid event index")
        if index != right.checkpoint:
            raise ValueError(
                f"checkpoint {position}: expected event index {index}, actual {right.checkpoint}"
            )
        if previous is not None and index <= previous:
            raise ValueError(f"checkpoint {position}: event indexes must strictly increase")
        if inputs is not None:
            inputs.observe(index, left, right)
        elif isinstance(left, DeclaredSnapshot) or isinstance(right, DeclaredSnapshot):
            raise ValueError("enable input_digests to compare frames with input_sha256")
        if previous is None:
            first_index = index
        # Count missing post-event states from event 1 up to the last
        # supplied index. The initial (zero) book is not an event.
        gap = max(0, index - (previous or 0) - 1)
        skipped += gap
        largest_skip = max(largest_skip, gap)
        try:
            report = compare(left, right, depth_only=depth_only, levels_per_side=levels_per_side)
        except ValueError as exc:
            raise ValueError(f"event checkpoint {index}: {exc}") from exc
        coverage.observe(report)
        if not report["matches"]:
            different += 1
            if first_difference is None:
                first_difference = dict(
                    index=index,
                    position=position,
                    previous_match=previous,
                    next_match=None,
                    report=report,
                )
        elif first_difference is not None and first_difference["next_match"] is None:
            first_difference["next_match"] = index
        previous = index
    if previous is None:
        raise ValueError("expected at least one checkpoint")
    if expect_last is not None and previous != expect_last:
        raise ValueError(
            f"--expect-last {expect_last}: both streams ended at event index {previous}"
        )
    input_limit = "input_trace" if input_trace is None else "engine_inputs"
    unchecked = [input_limit, "fills", "outcomes", "after_last_checkpoint"]
    if first_index != 0:
        unchecked.append("initial_state")
    if skipped:
        unchecked.append("unsampled_events")
    result = dict(
        artifact_type="tracebook.snapshot.series_diff",
        sampling=dict(
            first_index=first_index,
            initial_included=first_index == 0,
            sampled_events=previous - skipped,
            skipped_events=skipped,
            largest_skip=largest_skip,
        ),
        unchecked=unchecked,
        schema_version=1,
        depth_only=depth_only,
        matches=different == 0,
        checkpoints=position,
        different_checkpoints=different,
        last_index=previous,
        last_matches=report["matches"],
        first_difference=first_difference,
    )
    if expect_last is not None:
        result["expected_last_index"] = expect_last
    if inputs is not None:
        result["input_digests"] = inputs.summary(allow_suffix=expect_last is not None)
    coverage.summarize(result, levels_per_side)
    return result

"""Check a native order result against its order, fills and resting book row."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterator

from ..snapshots.model import identifier, label
from ..snapshots.numbers import display, units
from ._input import DigestReader, RecordingError, Source, decode_object, open_source, physical_lines

_ACTIVE = {"NEW", "PARTIALLY_FILLED"}
_TERMINAL = {"FILLED", "CANCELLED", "REJECTED"}
_REQUIRED = {
    "symbol",
    "order_id",
    "status",
    "order_status",
    "total",
    "filled",
    "remaining",
    "resting",
}
_FIELDS = _REQUIRED | {"session", "withdrawn"}
_MAX_EXAMPLES = 10


def _status(value: object, field: str) -> str:
    if value == "CANCELED":
        return "CANCELLED"
    if not isinstance(value, str) or value not in _ACTIVE | _TERMINAL:
        raise RecordingError(f"{field}: unknown order status")
    return value


@dataclass(frozen=True)
class _State:
    line: int
    session: str | None
    symbol: str
    order_id: str
    status: str
    order_status: str
    total: int
    filled: int
    remaining: int
    withdrawn: int
    resting: int | None

    @classmethod
    def parse(cls, line: int, row: dict) -> _State:
        if missing := _REQUIRED - row.keys():
            raise RecordingError(f"missing field {min(missing)}")
        if row.keys() - _FIELDS:
            raise RecordingError("unexpected order-state field")
        return cls(
            line,
            label(row["session"], "session") if "session" in row else None,
            label(row["symbol"], "symbol"),
            identifier(row["order_id"], "order_id"),
            _status(row["status"], "status"),
            _status(row["order_status"], "order_status"),
            units(row["total"], "total"),
            units(row["filled"], "filled", allow_zero=True),
            units(row["remaining"], "remaining", allow_zero=True),
            units(row.get("withdrawn", 0), "withdrawn", allow_zero=True),
            None if row["resting"] is None else units(row["resting"], "resting", allow_zero=True),
        )

    def example(self, codes: list[str], prior: _State | None) -> dict:
        return dict(
            line=self.line,
            session=self.session,
            symbol=self.symbol,
            order_id=self.order_id,
            status=self.status,
            order_status=self.order_status,
            total=display(self.total),
            filled=display(self.filled),
            withdrawn=display(self.withdrawn),
            remaining=display(self.remaining),
            resting=None if self.resting is None else display(self.resting),
            previous_line=prior.line if prior else None,
            previous_status=prior.status if prior else None,
            previous_filled=display(prior.filled) if prior else None,
            violations=codes,
        )


def _violations(row: _State, prior: _State | None) -> Iterator[str]:
    statuses = {row.status, row.order_status}
    # A slice can be NEW while the parent has traded. Test the lifecycle,
    # without requiring a particular venue's spelling for a live slice.
    if len(statuses) > 1 and statuses & _TERMINAL:
        yield "status_disagreement"
    if row.filled > row.total:
        yield "overfill"
    if row.filled + row.remaining + row.withdrawn != row.total:
        yield "quantity_mismatch"
    if statuses & _TERMINAL:
        if row.resting is not None:
            yield "terminal_resting"
        if row.remaining:
            yield "terminal_remaining"
    if statuses & _ACTIVE:
        if row.resting is None:
            yield "active_missing"
        if not row.remaining:
            yield "active_empty"
    if row.resting is not None and not 0 < row.resting <= row.remaining:
        yield "invalid_visible_quantity"
    if "FILLED" in statuses and not row.filled:
        yield "filled_without_trade"
    if "PARTIALLY_FILLED" in statuses and not row.filled:
        yield "partial_without_trade"
    if "REJECTED" in statuses and row.filled:
        yield "rejected_with_trade"
    if "CANCELLED" in statuses and not row.withdrawn:
        yield "cancelled_without_withdrawal"

    if prior is None:
        return
    if row.filled < prior.filled:
        yield "fill_regressed"
    if row.total < prior.total:
        yield "total_regressed"
    if row.withdrawn < prior.withdrawn:
        yield "withdrawal_regressed"
    if prior.status in _TERMINAL:
        if (row.total, row.withdrawn) != (prior.total, prior.withdrawn):
            yield "terminal_quantity_changed"
        if row.filled > prior.filled:
            yield "fill_after_terminal"
        if row.status in _ACTIVE:
            yield "reopened"
        elif row.status != prior.status:
            yield "terminal_changed"


def check_order_state(source: Source) -> dict:
    """Audit JSONL in file order. Keep one observation per identity and ten examples."""
    previous: dict[tuple[str | None, str, str], _State] = {}
    counts: Counter[str] = Counter()
    examples: list[dict] = []
    checked = inconsistent = 0
    with open_source(source) as stream:
        reader = DigestReader(stream)
        for number, data in physical_lines(reader):
            if not data.strip():
                continue
            obj = decode_object(data, f"line {number}")
            try:
                row = _State.parse(number, obj)
            except ValueError as exc:
                raise RecordingError(f"line {number}: {exc}") from None
            key = row.session, row.symbol, row.order_id
            prior = previous.get(key)
            codes = list(_violations(row, prior))
            if codes:
                inconsistent += 1
                counts.update(codes)
                if len(examples) < _MAX_EXAMPLES:
                    examples.append(row.example(codes, prior))
            # A contradictory update must not erase the terminal result. Future
            # fills still need to be compared to the original closing observation.
            if prior is None or prior.status not in _TERMINAL:
                previous[key] = row
            checked += 1
    if not checked:
        raise RecordingError("no order-state observations")
    return dict(
        artifact_type="tracebook.order_state",
        schema_version=1,
        source_sha256=reader.fingerprint(),
        consistent=not inconsistent,
        observations=checked,
        orders=len(previous),
        inconsistent_observations=inconsistent,
        violations=dict(sorted(counts.items())),
        examples=examples,
    )

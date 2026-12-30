"""Resolve a native resting book against the identity spaces of one complete recording."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from ..conformance.model import canonical_event_jsonl_line
from ..core.order import NO_OWNER
from ..snapshots.columns import Projection, projection
from ..snapshots.compare import _priority
from ..snapshots.model import Snapshot, label
from ..snapshots.numbers import display
from ..snapshots.read import _NativeOrders, decode, parse_csv, parse_document
from ._binding import _normalize
from ._identifiers import IdentifierTable
from ._input import DigestReader, RecordingError, Source, open_source
from ._output import validate_pin, verify_trace
from ._translate import prepare_translation


@dataclass(frozen=True)
class _Numbering:
    events: int
    tables: dict[str, IdentifierTable]


def _numbering(
    source: Source,
    mapping: object,
    *,
    input_format: str = "jsonl",
    expect_trace: str | None = None,
    expect_source: str | None = None,
) -> _Numbering:
    """Build tables only by consuming the same reviewed stream as record translate."""
    if expect_source is not None:
        validate_pin(expect_source, "--expect-source")
    with open_source(source) as stream:
        raw = DigestReader(stream) if expect_source is not None else None
        events, tables = prepare_translation(raw or stream, mapping, input_format)
        with closing(events):
            if not tables:
                raise RecordingError(
                    "reconcile requires a reviewed first_seen policy in identifiers. "
                    "Use diff directly for numeric snapshots"
                )
            if expect_trace is None:
                count = sum(1 for _ in events)
            else:
                lines = (canonical_event_jsonl_line(event) for _, event in events)
                count = sum(1 for _ in verify_trace(lines, expect_trace))
        if raw is not None and raw.fingerprint() != expect_source:
            raise RecordingError("source bytes differ from checked recording, review the capture")
    return _Numbering(count, tables)


def _projection(
    numbering: _Numbering,
    spec: Projection,
    *,
    csv: bool = False,
    anonymous_missing_owner: bool = False,
) -> _NativeOrders:
    """Preserve export order and apply the recording policy to each projected ID."""
    fields = spec.fields or {}

    def resolve(item: dict, location: str) -> dict:
        if csv and "index" in item:
            raise RecordingError(
                "CSV index is ambiguous. Use a single JSON index and book envelope"
            )
        order = item.copy()
        for field in ("order_id", "owner"):
            column = fields.get(field, field)
            table = numbering.tables.get(field)
            missing = column not in order
            if field == "owner" and (missing or (csv and order[column] == "")):
                if anonymous_missing_owner:
                    if missing and "owner" in order:
                        raise RecordingError(f"{location}: owner present but mapped owner missing")
                    order[column] = NO_OWNER
                    continue
                if table is not None:
                    raise RecordingError(
                        f"{location}: missing observed owner. "
                        "Use --anonymous-missing-owner only for anonymous participants"
                    )
            if missing:
                if field == "owner" and table is None and field not in fields:
                    continue
                raise RecordingError(f"{location}: missing observed {field}")
            try:
                value = order[column]
                order[column] = table.lookup(value) if table else _normalize(field, value)
            except RecordingError as exc:
                raise RecordingError(f"{location}.{field}: {exc}") from None
        return order

    return _NativeOrders(**vars(spec), resolve=resolve)


def _reject_index(value: object) -> None:
    if isinstance(value, dict):
        if "index" in value:
            raise RecordingError("use index only in an outer JSON object with index and book")
        for item in value.values():
            _reject_index(item)
    elif isinstance(value, list):
        for item in value:
            _reject_index(item)


def _final_book(data: object, events: int) -> object:
    """Only an explicit native checkpoint may supply an event index."""
    if isinstance(data, dict) and "index" in data:
        if set(data) != {"index", "book"}:
            raise RecordingError("expected exactly index and book for a native checkpoint")
        if type(data["index"]) is not int or data["index"] != events:
            raise RecordingError(f"observed index must equal the final event count {events}")
        data = data["book"]
    try:
        _reject_index(data)
    except RecursionError:
        raise RecordingError("excessive observed book nesting") from None
    return data


def _observed(
    text: str,
    numbering: _Numbering,
    spec: Projection,
    *,
    csv: bool = False,
    symbol: str | None = None,
    anonymous_missing_owner: bool = False,
) -> Snapshot:
    """Parse one complete native book. Never echo potentially private values from the reader."""
    transform = _projection(
        numbering, spec, csv=csv, anonymous_missing_owner=anonymous_missing_owner
    )
    try:
        if csv:
            snapshot = parse_csv(text, transform, symbol)
        else:
            document = _final_book(decode(text), numbering.events)
            snapshot = parse_document(document, transform, symbol)
    except RecordingError:
        raise
    except ValueError as exc:
        # Ordinary snapshot diagnostics can include duplicate identifiers,
        # market names, JSON keys and unmapped native side codes.
        if str(exc).startswith("duplicate order_id "):
            raise RecordingError("duplicate observed order_id within one symbol") from None
        if "map quantity explicitly" in str(exc):
            raise RecordingError("map remaining quantity explicitly with --actual-map") from None
        raise RecordingError(
            "invalid observed book. Check the snapshot format, columns, units and --actual-map"
        ) from None
    if snapshot.has_ids is False:
        raise RecordingError("reconcile requires order_id on every resting order")
    if not snapshot.symbols:
        raise RecordingError("empty export without a market. Supply --symbol or named empty books")
    return snapshot


def _document(snapshot: Snapshot) -> dict:
    """Render an observed diff input, retaining every queue and named empty market."""
    books: dict[str, dict] = {
        symbol: {"symbol": symbol, "bids": [], "asks": []} for symbol in sorted(snapshot.symbols)
    }
    for key in sorted(snapshot.levels, key=_priority):
        symbol, side, price = key
        orders = books[symbol][side + "s"]
        for row in snapshot.levels[key]:
            if row.order_id is None:
                raise RecordingError("reconcile requires order_id on every resting order")
            details = {
                "order_id": int(row.order_id),
                "price": display(price),
                "remaining_quantity": display(row.quantity),
            }
            if row.owner is not None:
                details["owner"] = int(row.owner)
            orders.append(details)
    return {"books": list(books.values())}


def _book_text(book: Source) -> str:
    """Release the byte buffer before decoding native rows into a snapshot."""
    with open_source(book) as stream:
        data = stream.read()
        if not isinstance(data, bytes):
            raise RecordingError("expected a binary stream for the observed book")
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise RecordingError("invalid UTF-8 in observed book") from None


def reconcile_recording(
    source: Source,
    mapping: object,
    book: Source,
    *,
    input_format: str = "jsonl",
    actual_map: object = None,
    symbol: str | None = None,
    anonymous_missing_owner: bool = False,
    expect_trace: str | None = None,
    expect_source: str | None = None,
) -> dict:
    """Produce an observed book for diff. No matching or comparison happens here."""
    try:
        spec = Projection() if actual_map is None else projection(actual_map)
    except ValueError:
        raise RecordingError(
            "invalid --actual-map. Check snapshot fields, columns and units"
        ) from None
    if spec.price_keys:
        raise RecordingError("--actual-map price_keys supports depth only. Supply resting orders")
    csv = Path(book).suffix.lower() == ".csv" if isinstance(book, (str, Path)) else None
    if csv and (spec.book or spec.rows):
        raise RecordingError("--actual-map book and rows options require a JSON export")
    if symbol is not None:
        try:
            label(symbol, "--symbol")
        except ValueError as exc:
            raise RecordingError(str(exc)) from None
    numbering = _numbering(
        source,
        mapping,
        input_format=input_format,
        expect_trace=expect_trace,
        expect_source=expect_source,
    )
    text = _book_text(book)
    if csv is None:
        csv = not text.lstrip().startswith(("{", "["))
    snapshot = _observed(
        text,
        numbering,
        spec,
        csv=csv,
        symbol=symbol,
        anonymous_missing_owner=anonymous_missing_owner,
    )
    # The output representation can be large. Release the native identities first.
    del numbering, text
    return _document(snapshot)

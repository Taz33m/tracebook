"""Decode snapshots from local exports without invoking any engine."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import Callable, Iterator, Mapping, NoReturn

from ..conformance.model import BookState
from .columns import Projection, as_projection, project
from .model import Row, Snapshot, collect, identifier, row, label
from .numbers import scaled_units


def _object(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field {key!r}")
        result[key] = value
    return result


def _constant(token: str) -> NoReturn:
    raise ValueError(f"invalid JSON number {token}")


def decode(text: str) -> object:
    try:
        return json.loads(
            text, parse_float=Decimal, parse_constant=_constant, object_pairs_hook=_object
        )
    except (RecursionError, InvalidOperation) as exc:
        raise ValueError("invalid JSON nesting or decimal exponent") from exc


def _required(record: dict, field: str, path: str) -> object:
    if field not in record:
        raise ValueError(f"{path}: missing {field!r}")
    return record[field]


@dataclass(frozen=True, kw_only=True)
class _NativeOrders(Projection):
    """Allow a reviewed recording to resolve typed IDs before snapshot coercion."""

    resolve: Callable[[dict, str], dict]


def _order(
    item: object, loc: str, spec: Projection, *, symbol: object = None, side: object = None
) -> Row:
    if isinstance(spec, _NativeOrders) and isinstance(item, dict):
        item = spec.resolve(item, loc)
    item = project(item, spec.fields, loc, nested=symbol is not None)
    if symbol is None:
        symbol, side = item["symbol"], item["side"]
        if spec.side_values:
            code = identifier(side, f"{loc}.side")
            if code not in spec.side_values:
                raise ValueError(f"{loc}.side: unmapped side code {code!r}")
            side = spec.side_values[code]
    detail = {field: item[field] for field in ("order_id", "owner") if field in item}
    return row(
        symbol,
        side,
        item["price"],
        item["quantity"],
        loc,
        price_unit=spec.price_unit,
        quantity_unit=spec.quantity_unit,
        **detail,
    )


def _keyed_levels(
    entries: object, path: str, spec: Projection, symbol: object, side: str
) -> Iterator[Row]:
    if not isinstance(entries, dict):
        raise ValueError(f"{path}: price_keys requires a price-to-level object")
    seen: set[int] = set()
    for key, item in entries.items():
        loc = f"{path}[{key!r}]"
        price = scaled_units(key, f"{loc} price key", spec.price_unit)
        if price in seen:
            raise ValueError(f"{loc}: duplicate numeric price key")
        seen.add(price)
        level = _order(item, loc, spec, symbol=symbol, side=side)
        if level.order_id is not None:
            raise ValueError(f"{loc}: price_keys cannot represent an order queue")
        if level.key[2] != price:
            raise ValueError(f"{loc}: level price disagrees with its price key")
        yield level


def _sides(book: object, path: str, spec: Projection) -> Iterator[Row]:
    if not isinstance(book, dict):
        raise ValueError(f"{path}: expected a book object")
    if {"books", "orders", "Orders", "price", "side"}.intersection(book):
        raise ValueError(f"{path}: expected bids and asks without another book or row shape")
    symbol = _required(book, "symbol", path)
    for side in ("bids", "asks"):
        entries = _required(book, side, path)
        if spec.price_keys:
            yield from _keyed_levels(entries, f"{path}.{side}", spec, symbol, side[:-1])
            continue
        if not isinstance(entries, list):
            raise ValueError(f"{path}.{side}: expected an array")
        for index, item in enumerate(entries):
            loc = f"{path}.{side}[{index}]"
            if isinstance(item, list) and len(item) == 2:
                if spec.fields:
                    raise ValueError(f"{loc}: field mappings require object rows")
                yield row(
                    symbol,
                    side[:-1],
                    item[0],
                    item[1],
                    loc,
                    price_unit=spec.price_unit,
                    quantity_unit=spec.quantity_unit,
                )
            elif isinstance(item, dict):
                yield _order(item, loc, spec, symbol=symbol, side=side[:-1])
            else:
                raise ValueError(f"{loc}: expected [price, quantity] or an order")


def _market(
    item: object, symbol: str | None, loc: str, mapping: dict[str, str] | None = None
) -> object:
    if not isinstance(item, dict):
        return item
    name = (mapping or {}).get("symbol", "symbol")
    if mapping and "symbol" in mapping and name not in item:
        raise ValueError(f"{loc}: missing source column {name!r} for symbol")
    if "symbol" in item and item["symbol"] != item[name]:
        raise ValueError(f"{loc}: conflicting symbol and {name!r}")
    if symbol is None:
        return item
    if name in item and item[name] != symbol:
        raise ValueError(f"{loc}: symbol does not agree with requested market {symbol!r}")
    return {**item, name: symbol}


def _flat(rows: list, path: str, spec: Projection, symbol: str | None) -> Snapshot:
    def entries() -> Iterator[Row]:
        for idx, item in enumerate(rows):
            loc = f"{path}[{idx}]"
            yield _order(_market(item, symbol, loc, spec.fields), loc, spec)

    return collect(entries(), [symbol] if symbol else [])


def _wrapped(data: object, spec: Projection, symbol: str | None) -> Snapshot:
    field = spec.rows
    if field is None or not isinstance(data, dict):
        raise ValueError("rows requires a JSON object containing the selected array")
    if {"bids", "asks", "books", "price", "side"}.intersection(data):
        raise ValueError("rows cannot be combined with a second book or row shape")
    if {"orders", "Orders"}.intersection(data) - {field}:
        raise ValueError("multiple order collections in the same wrapper")
    market = spec.symbol_field
    if {"symbol", "Symbol"}.intersection(data) - {market}:
        raise ValueError("specify the wrapper market using symbol_field")
    if market:
        name = label(_required(data, market, "$"), f"$.{market}")
        if symbol is not None and name != symbol:
            raise ValueError(f"$.{market}: symbol does not agree with --symbol {symbol!r}")
        symbol = name
    rows = _required(data, field, "$")
    if rows is None and spec.null_rows_empty:
        rows = []
    if not isinstance(rows, list):
        raise ValueError(f"$.{field}: expected an array of orders")
    return _flat(rows, f"$.{field}", spec, symbol)


def _reject_second_book(data: object, selected: str | None) -> None:
    if not isinstance(data, dict):
        return
    for key in ("snapshot", "state"):
        item = data.get(key)
        if (
            key != selected
            and isinstance(item, dict)
            and {"books", "bids", "asks"}.intersection(item)
        ):
            raise ValueError(f"$.{key}: select the wrapped book explicitly, remove any second book")


def _frame(data: dict, spec: Projection) -> tuple[dict, int]:
    if set(data) != {"type", "index", "state"}:
        raise ValueError("snapshot frame requires exactly type, index and state")
    index = data["index"]
    if type(index) is not int or index < 0:
        raise ValueError("$.index: expected a nonnegative integer checkpoint")
    state = data["state"]
    if not isinstance(state, dict) or set(state) != {"books"}:
        raise ValueError("$.state: expected a protocol book state")
    if spec != Projection():
        raise ValueError("protocol snapshot frames use canonical fields and units, remove the map")
    # Check the same ID, quantity and queue contract as an external candidate.
    BookState.from_dict(state)
    return state, index


def parse_json(
    text: str, mapping: Mapping[str, object] | Projection | None = None, symbol: str | None = None
) -> Snapshot:
    return parse_document(decode(text), as_projection(mapping), symbol)


def parse_document(data: object, spec: Projection, symbol: str | None = None) -> Snapshot:
    """Project a decoded document without a second JSON or decimal conversion."""
    if symbol is not None:
        label(symbol, "--symbol")
    checkpoint = None
    root = "$"
    if (
        isinstance(data, dict)
        and data.get("type") == "snapshot"
        and ("state" in data or "index" in data)
    ):
        data, checkpoint = _frame(data, spec)
        root = "$.state"
    _reject_second_book(data, spec.book)
    if spec.book:
        if not isinstance(data, dict):
            raise ValueError("book requires a JSON object containing a bid and ask book")
        if {"bids", "asks", "books", "orders", "Orders", "symbol", "Symbol"}.intersection(data):
            raise ValueError("book wrapper cannot also define another book or symbol")
        root = f"$.{spec.book}"
        data = _required(data, spec.book, "$")
        if not isinstance(data, dict) or "books" in data:
            raise ValueError(f"{root}: expected one bid and ask book")
    if spec.rows:
        return _wrapped(data, spec, symbol)
    if isinstance(data, list):
        if spec.price_keys:
            raise ValueError("price_keys requires a bid and ask book")
        return _flat(data, "$", spec, symbol)
    if spec.side_values or (spec.fields and {"symbol", "side"}.intersection(spec.fields)):
        raise ValueError("nested bid and ask rows inherit symbol and side, remove those mappings")
    books = [data]
    multiple = isinstance(data, dict) and "books" in data
    if isinstance(data, dict) and multiple:
        if {"bids", "asks", "symbol", "orders", "Orders", "price", "side"}.intersection(
            data
        ) or not isinstance(data["books"], list):
            raise ValueError("$.books: expected a single array of books")
        books = data["books"]
    symbols: set[str] = set()

    def entries() -> Iterator[Row]:
        for index, book in enumerate(books):
            path = f"{root}.books[{index}]" if multiple else root
            book = _market(book, symbol, path)
            if not isinstance(book, dict):
                raise ValueError(f"{path}: expected a book object")
            name = label(_required(book, "symbol", path), path + ".symbol")
            if name in symbols:
                raise ValueError(f"{path}: duplicate symbol {name!r}")
            symbols.add(name)
            yield from _sides(book, path, spec)

    return replace(collect(entries(), symbols), checkpoint=checkpoint)


def parse_csv(
    text: str, mapping: Mapping[str, object] | Projection | None = None, symbol: str | None = None
) -> Snapshot:
    if symbol is not None:
        label(symbol, "--symbol")
    spec = as_projection(mapping)
    if spec.book or spec.rows or spec.price_keys:
        raise ValueError("book, rows or price_keys requires a JSON object, received CSV")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or not all(h.strip() for h in header):
            raise ValueError("expected unique CSV column names")
        header_fields = dict.fromkeys(header, "")
        if symbol and "symbol" not in (spec.fields or {}):
            header_fields["symbol"] = symbol
        project(header_fields, spec.fields, "CSV header")

        def entries() -> Iterator[Row]:
            for fields in reader:
                if not fields:
                    continue
                loc = f"line {reader.line_num}"
                if len(fields) != len(header):
                    raise ValueError(f"{loc}: expected {len(header)} fields, got {len(fields)}")
                item = _market(dict(zip(header, fields)), symbol, loc, spec.fields)
                yield _order(item, loc, spec)

        return collect(entries(), [symbol] if symbol else [])
    except csv.Error as exc:
        raise ValueError(f"line {reader.line_num}: {exc}") from exc

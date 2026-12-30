"""Decode snapshots from local exports without invoking any engine."""

from __future__ import annotations

import csv
import io
import json
from decimal import Decimal, InvalidOperation
from typing import Iterator, NoReturn

from .columns import project
from .model import Row, Snapshot, collect, row, label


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


def _order(item: object, loc: str, *, symbol: object = None, side: object = None) -> Row:
    if not isinstance(item, dict):
        raise ValueError(f"{loc}: expected an order object")
    if symbol is None:
        symbol = _required(item, "symbol", loc)
        side = _required(item, "side", loc)
    elif "symbol" in item or "side" in item:
        raise ValueError(f"{loc}: nested orders inherit symbol and side from their book")
    qty = "remaining_quantity" if "remaining_quantity" in item else "quantity"
    detail = {field: item[field] for field in ("order_id", "owner") if field in item}
    return row(
        symbol, side, _required(item, "price", loc), _required(item, qty, loc), loc, **detail
    )


def _sides(book: object, path: str) -> Iterator[Row]:
    if not isinstance(book, dict):
        raise ValueError(f"{path}: expected a book object")
    symbol = _required(book, "symbol", path)
    for side in ("bids", "asks"):
        entries = _required(book, side, path)
        if not isinstance(entries, list):
            raise ValueError(f"{path}.{side}: expected an array")
        for index, item in enumerate(entries):
            loc = f"{path}.{side}[{index}]"
            if isinstance(item, list) and len(item) == 2:
                yield row(symbol, side[:-1], item[0], item[1], loc)
            elif isinstance(item, dict):
                yield _order(item, loc, symbol=symbol, side=side[:-1])
            else:
                raise ValueError(f"{loc}: expected [price, quantity] or an order")


def _market(
    item: object, symbol: str | None, loc: str, mapping: dict[str, str] | None = None
) -> object:
    if symbol is None or not isinstance(item, dict):
        return item
    name = (mapping or {}).get("symbol", "symbol")
    if name in item and item[name] != symbol:
        raise ValueError(f"{loc}: symbol does not agree with --symbol {symbol!r}")
    return {**item, name: symbol}


def parse_json(
    text: str, mapping: dict[str, str] | None = None, symbol: str | None = None
) -> Snapshot:
    if symbol is not None:
        label(symbol, "--symbol")
    data = decode(text)
    if isinstance(data, list):
        return collect(
            (
                _order(
                    project(_market(item, symbol, f"$[{idx}]", mapping), mapping, f"$[{idx}]"),
                    f"$[{idx}]",
                )
                for idx, item in enumerate(data)
            ),
            [symbol] if symbol else [],
        )
    if mapping:
        raise ValueError("column mapping requires a flat JSON row array or CSV")
    books = [data]
    if isinstance(data, dict) and "books" in data:
        if "bids" in data or "asks" in data or not isinstance(data["books"], list):
            raise ValueError("$.books: expected a single array of books")
        books = data["books"]
    symbols: set[str] = set()

    def entries() -> Iterator[Row]:
        for index, book in enumerate(books):
            path = f"$.books[{index}]"
            book = _market(book, symbol, path)
            if not isinstance(book, dict):
                raise ValueError(f"{path}: expected a book object")
            name = label(_required(book, "symbol", path), path + ".symbol")
            if name in symbols:
                raise ValueError(f"{path}: duplicate symbol {name!r}")
            symbols.add(name)
            yield from _sides(book, path)

    return collect(entries(), symbols)


def parse_csv(
    text: str, mapping: dict[str, str] | None = None, symbol: str | None = None
) -> Snapshot:
    if symbol is not None:
        label(symbol, "--symbol")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or not all(h.strip() for h in header):
            raise ValueError("expected unique CSV column names")
        header_fields = dict.fromkeys(header, "")
        if symbol:
            header_fields[(mapping or {}).get("symbol", "symbol")] = symbol
        fields = project(header_fields, mapping, "CSV header")
        missing = {"symbol", "side", "price"} - set(fields)
        if missing or not {"quantity", "remaining_quantity"}.intersection(fields):
            raise ValueError("CSV requires symbol, side, price, quantity or remaining_quantity")

        def entries() -> Iterator[Row]:
            for fields in reader:
                if not fields:
                    continue
                loc = f"line {reader.line_num}"
                if len(fields) != len(header):
                    raise ValueError(f"{loc}: expected {len(header)} fields, got {len(fields)}")
                item = _market(dict(zip(header, fields)), symbol, loc, mapping)
                yield _order(project(item, mapping, loc), loc)

        return collect(entries(), [symbol] if symbol else [])
    except csv.Error as exc:
        raise ValueError(f"line {reader.line_num}: {exc}") from exc

"""Strict links between one native value and one replay field."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from ..core.order import OrderSide, OrderType
from ._fields import label, lookup, split_path
from ._input import RecordingError

_ENUMS = {"side": tuple(OrderSide.__members__), "order_type": tuple(OrderType.__members__)}
_CONSTANTS = {"symbol", "owner", *_ENUMS}


def _decimal(value: Any) -> Decimal:
    if isinstance(value, str):
        if len(value) > 128 or not re.fullmatch(
            r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value
        ):
            raise RecordingError("expected a decimal number")
    elif type(value) not in (int, Decimal):
        raise RecordingError("expected a decimal number")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise RecordingError("invalid decimal number") from None
    if not number.is_finite():
        raise RecordingError("expected a finite decimal")
    return number


def _amount(field: str, value: Any) -> float:
    number = _decimal(value)
    parsed = float(number)
    if not math.isfinite(parsed) or Decimal(str(parsed)) != number:
        raise RecordingError("would lose precision in the normalized replay number")
    if field == "quantity" and parsed <= 0:
        raise RecordingError("expected a positive quantity")
    return parsed


def _normalize(field: str, value: Any) -> Any:
    if field in {"price", "quantity"}:
        return _amount(field, value)
    if field in _ENUMS:
        names = _ENUMS[field]
        if value not in names:
            raise RecordingError(f"expected one of {', '.join(names)}")
    elif field == "symbol":
        if (
            not isinstance(value, str)
            or not value
            or not value.isprintable()
            or value.strip() != value
        ):
            raise RecordingError("expected a printable symbol without surrounding whitespace")
    elif field in {"order_id", "owner", "timestamp_ns"}:
        if isinstance(value, str) and re.fullmatch(r"0|-?[1-9][0-9]{0,63}", value):
            value = int(value)
        if type(value) is not int:
            raise RecordingError("expected a canonical integer without padding")
        if field == "order_id" and value <= 0:
            raise RecordingError("expected a positive order ID")
        if field == "timestamp_ns" and value < 0:
            raise RecordingError("expected a non-negative timestamp")
    return value


@dataclass(frozen=True)
class Binding:
    field: str
    path: str | None
    constant: str | int | None = None

    codes: dict[str | int, str] | None = None

    def read(self, row: dict[str, Any]) -> Any:
        if self.path is None:
            return self.constant
        value = lookup(row, self.path)
        if self.codes is not None:
            code = label(value)
            if code not in self.codes:
                raise RecordingError("unmapped native code; review codes for this field")
            return self.codes[code]
        return _normalize(self.field, value)


def _codes(field: str, pairs: object) -> dict[str | int, str]:
    if field not in _ENUMS:
        raise RecordingError("codes are only valid for side and order_type")
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= 128:
        raise RecordingError("expected 1 to 128 [native code, normalized name] pairs")
    table: dict[str | int, str] = {}
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise RecordingError("expected [native code, normalized name]")
        source = label(pair[0])
        if source in table:
            raise RecordingError("duplicate native code")
        table[source] = _normalize(field, pair[1])
    return table


def bind(field: str, spec: object) -> Binding:
    if isinstance(spec, dict) and spec.keys() == {"constant"}:
        if field not in _CONSTANTS:
            raise RecordingError("this field must come from the recording")
        return Binding(field, None, _normalize(field, spec["constant"]))
    codes = None
    if isinstance(spec, dict) and spec.keys() == {"path", "codes"}:
        codes = _codes(field, spec["codes"])
        spec = spec["path"]
    if not isinstance(spec, str):
        raise RecordingError("expected a native field path or a supported binding object")
    split_path(spec)
    return Binding(field, spec, codes=codes)

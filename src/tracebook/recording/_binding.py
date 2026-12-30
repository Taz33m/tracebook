"""Strict links between one native value and one replay field."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..core.order import OrderSide, OrderType
from ._fields import lookup, split_path
from ._input import RecordingError

_ENUMS = {"side": tuple(OrderSide.__members__), "order_type": tuple(OrderType.__members__)}
_CONSTANTS = {"symbol", "owner", *_ENUMS}


def _normalize(field: str, value: Any) -> Any:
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

    def read(self, row: dict[str, Any]) -> Any:
        if self.path is None:
            return self.constant
        return _normalize(self.field, lookup(row, self.path))


def bind(field: str, spec: object) -> Binding:
    if isinstance(spec, dict) and spec.keys() == {"constant"}:
        if field not in _CONSTANTS:
            raise RecordingError("this field must come from the recording")
        return Binding(field, None, _normalize(field, spec["constant"]))
    if not isinstance(spec, str):
        raise RecordingError("expected a native field path or a supported binding object")
    split_path(spec)
    return Binding(field, spec)

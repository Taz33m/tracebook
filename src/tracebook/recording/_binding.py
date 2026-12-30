"""Strict links between one native value and one replay field."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import MAX_EMAX, Context, Decimal, InvalidOperation
from typing import Any

from ..core.order import OrderSide, OrderType
from ._fields import MISSING, FieldPath, label, lookup
from ._identifiers import IdentifierTable
from ._input import RecordingError
from ._time import Clock

_ENUMS = {"side": tuple(OrderSide.__members__), "order_type": tuple(OrderType.__members__)}
_CONSTANTS = {"symbol", "owner", *_ENUMS}
_INTEGER = re.compile(r"0|-?[1-9][0-9]{0,63}")
_DECIMAL = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def numeric_text(value: str) -> str | None:
    """Describe a spelling for review without interpreting it as a numeric value."""
    if _INTEGER.fullmatch(value):
        return "integer"
    if len(value) > 128 or not _DECIMAL.fullmatch(value):
        return None
    if "e" in value.lower():
        return "exponent"
    if "." in value:
        return "decimal"
    return "noncanonical_integer"


def _decimal(value: Any) -> Decimal:
    if isinstance(value, str):
        if len(value) > 128 or not _DECIMAL.fullmatch(value):
            raise RecordingError(
                "expected a decimal number with no grouping, currency, or whitespace"
            )
    elif type(value) not in (int, Decimal):
        raise RecordingError("expected a decimal number")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise RecordingError("invalid decimal number") from None
    if not number.is_finite() or abs(number.adjusted()) > MAX_EMAX:
        raise RecordingError("invalid decimal number")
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
        if isinstance(value, str) and _INTEGER.fullmatch(value):
            value = int(value)
        if type(value) is not int:
            if (
                field == "timestamp_ns"
                and isinstance(value, str)
                and len(value) >= 19
                and value[4] == "-"
            ):
                raise RecordingError("calendar timestamp requires a reviewed elapsed_since origin")
            hint = ""
            if field in {"order_id", "owner"} and isinstance(value, str):
                hint = f". For an opaque text ID, review identifiers.{field} = 'first_seen'"
            raise RecordingError(
                "expected a canonical integer without padding; "
                f"export the original digits without decimal or scientific notation{hint}"
            )
        if field == "order_id" and value <= 0:
            raise RecordingError("expected a positive order ID")
        if field == "timestamp_ns" and value < 0:
            raise RecordingError("expected a non-negative timestamp")
    return value


def _scale(field: str, value: Any, scale: Decimal) -> Decimal | int:
    number = _decimal(value)
    if abs(number.adjusted()) > 400:
        raise RecordingError("native number outside supported scaling range")
    # Inputs have at most 128 digits each. Do not inherit application precision.
    product = Context(prec=256).multiply(number, scale)
    if field == "timestamp_ns":
        if product != product.to_integral_value() or product.adjusted() >= 64:
            raise RecordingError("scaled timestamp must be integral nanoseconds within 64 digits")
        return int(product)
    return product


@dataclass(frozen=True)
class Binding:
    field: str
    path: FieldPath | None
    constant: str | int | None = None
    scale: Decimal | None = None
    codes: dict[str | int, str] | None = None
    optional: bool = False
    origin: Clock | None = None

    def read(
        self, row: dict[str, Any], identifiers: dict[str, IdentifierTable] | None = None
    ) -> Any:
        if self.path is None:
            return self.constant
        value = lookup(row, self.path, optional=self.optional)
        if value is MISSING:
            return MISSING
        if identifiers and self.field in identifiers:
            return identifiers[self.field].number(value)
        if self.codes is not None:
            code = label(value)
            if code not in self.codes:
                raise RecordingError("unmapped native code; review codes for this field")
            return self.codes[code]
        if self.origin is not None:
            return self.origin.elapsed(value)
        if self.scale is not None:
            value = _scale(self.field, value, self.scale)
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


def _multiplier(field: str, raw: object) -> Decimal:
    if field not in {"quantity", "price", "timestamp_ns"}:
        raise RecordingError("scaling only applies to quantity, price, and timestamp_ns")
    if not isinstance(raw, str):
        raise RecordingError("scale must be a decimal string")
    scale = _decimal(raw)
    if scale <= 0 or abs(scale.adjusted()) > 400:
        raise RecordingError("scale must be positive with an adjusted exponent within ±400")
    return scale


def bind(field: str, spec: object) -> Binding:
    if isinstance(spec, str):
        return Binding(field, FieldPath(spec))
    if not isinstance(spec, dict):
        raise RecordingError("expected a native field path or a supported binding object")
    if spec.keys() == {"constant"}:
        if field not in _CONSTANTS:
            raise RecordingError("this field must come from the recording")
        return Binding(field, None, _normalize(field, spec["constant"]))

    path = spec.get("path")
    transforms = {"scale", "codes", "elapsed_since"}
    if not isinstance(path, str) or spec.keys() - ({"path", "optional"} | transforms):
        raise RecordingError("expected a path with optional, scale, codes or elapsed_since")
    pointer = FieldPath(path)
    if len(spec.keys() & transforms) > 1:
        raise RecordingError("choose only one of scale, codes and elapsed_since")
    origin = None
    if "elapsed_since" in spec:
        if field != "timestamp_ns":
            raise RecordingError("elapsed_since is only valid for timestamp_ns")
        try:
            origin = Clock.parse(spec["elapsed_since"])
        except RecordingError as exc:
            raise RecordingError(f"elapsed_since: {exc}") from None
    optional = spec.get("optional", False)
    if type(optional) is not bool:
        raise RecordingError("optional must be a boolean")
    return Binding(
        field,
        pointer,
        optional=optional,
        origin=origin,
        scale=_multiplier(field, spec["scale"]) if "scale" in spec else None,
        codes=_codes(field, spec["codes"]) if "codes" in spec else None,
    )

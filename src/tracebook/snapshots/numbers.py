"""Exact, bounded decimal arithmetic for prices and positive quantities."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

_TOKEN = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
# Fixed point makes aggregation independent of the caller's decimal context.
SCALE = 64
UNIT = 10**SCALE


def units(value: object, location: str, *, allow_zero: bool = False) -> int:
    if type(value) is int:
        if allow_zero and value == 0:
            return 0
        if 0 < value < UNIT:
            return value * UNIT
        raise ValueError(f"{location}: expected a positive number below 1e64")
    if isinstance(value, str) and len(value) <= 160 and _TOKEN.fullmatch(value):
        try:
            value = Decimal(value)
        except InvalidOperation:
            pass
    if allow_zero and isinstance(value, Decimal) and value.is_zero():
        return 0
    if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
        raise ValueError(f"{location}: expected a positive decimal")
    if not -SCALE <= value.adjusted() < SCALE:
        raise ValueError(f"{location}: number outside [1e-64, 1e64)")
    _, digits, exp = value.as_tuple()
    if not isinstance(exp, int) or len(digits) > 160:
        raise ValueError(f"{location}: number has too many digits")
    mantissa = int("".join(map(str, digits)))
    if exp < -SCALE:
        result, remainder = divmod(mantissa, 10 ** (-SCALE - exp))
        if remainder:
            raise ValueError(f"{location}: more than 64 decimal places")
        return result
    return mantissa * 10 ** (exp + SCALE)


def display(value: int) -> str:
    whole, fraction = divmod(abs(value), UNIT)
    sign = "-" if value < 0 else ""
    return f"{sign}{whole}.{fraction:0{SCALE}d}".rstrip("0").rstrip(".")


def scaled_units(value: object, location: str, factor: int) -> int:
    """Convert a native amount using an exact positive, fixed-point unit."""
    raw = units(value, location)
    if factor == UNIT:
        return raw
    converted, remainder = divmod(raw * factor, UNIT)
    if remainder:
        raise ValueError(f"{location}: converted amount needs more than 64 decimal places")
    if not 0 < converted < UNIT * UNIT:
        raise ValueError(f"{location}: converted amount outside [1e-64, 1e64)")
    return converted

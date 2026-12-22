"""Exact decimal arithmetic for float-typed quantities.

Public quantities are floats, but ``4096.02 - 2170.16`` in binary floating point
leaves ``1925.860000000001``. These helpers compute with the decimal value each
float prints as and return the nearest float to the exact answer. Results are
exact while the values fit in 15 significant digits on one decimal grid.
"""

import math
from decimal import Context, Decimal
from typing import Iterable

#: The smallest quantity the conformance contract can express.
MIN_QUANTITY = 1e-12

# An amount counts as nothing left when it is <= the engine's dust. FIFO keeps
# one smallest lot. Pro-rata drops it, because allocation ratios leave residue.
FIFO_DUST = math.nextafter(MIN_QUANTITY, 0.0)
PRO_RATA_DUST = MIN_QUANTITY


# A private context: a caller's decimal precision or traps must not change a book.
_CONTEXT = Context(prec=50, traps=[])


def _exact(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def add(a: float, b: float) -> float:
    """Return ``a + b`` without binary residue."""
    return float(_CONTEXT.add(_exact(a), _exact(b)))


def sub(a: float, b: float) -> float:
    """Return ``a - b`` without binary residue."""
    return float(_CONTEXT.subtract(_exact(a), _exact(b)))


def total(values: Iterable[float]) -> float:
    """Return the sum of ``values`` without binary residue."""
    result = Decimal(0)
    for value in values:
        result = _CONTEXT.add(result, _exact(value))
    return float(result)

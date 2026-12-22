"""Exact decimal arithmetic over float-typed quantities."""

from decimal import Context, Inexact, localcontext

from tracebook.core.quantity import FIFO_DUST, MIN_QUANTITY, PRO_RATA_DUST, add, sub, total


def test_results_are_the_nearest_float_to_the_decimal_answer():
    assert sub(4096.02, 2170.16) == 1925.86
    assert add(0.1, 0.2) == 0.3
    assert total([9412.35, 9008.75, 1661.72]) == 20082.82
    assert total([]) == 0.0


def test_the_last_twelve_place_lot_survives_subtraction():
    assert sub(1.000000000001, 1.0) == MIN_QUANTITY


def test_fifo_keeps_one_smallest_lot_and_pro_rata_drops_it():
    assert FIFO_DUST < MIN_QUANTITY <= PRO_RATA_DUST


def test_results_ignore_the_callers_decimal_context():
    with localcontext(Context(prec=6, traps=[Inexact])):
        assert sub(12345678.91, 0.02) == 12345678.89
        assert add(12345678.89, 0.02) == 12345678.91
        assert total([9412.35, 9008.75, 1661.72]) == 20082.82

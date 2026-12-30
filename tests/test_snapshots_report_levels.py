from tracebook.snapshots.compare import compare
from tracebook.snapshots.model import collect, row
from tracebook.snapshots.report.levels import levels


def test_price_level_totals_retain_the_smallest_unit_beyond_large_aggregates():
    order = "9" * 64
    extra = "0." + "0" * 63 + "1"

    def entry(size):
        return row("X", "bid", 1, size, "example")

    large = collect([entry(order), entry(order)])
    larger = collect([entry(order), entry(order), entry(extra)])
    for first, second, sign in [(large, larger, "+"), (larger, large, "-")]:
        result = levels(compare(first, second))
        assert f">{sign}{extra}<" in result
        assert str(int(order) * 2) in result
        assert "Order count" not in result
    assert levels(compare(large, large)) == ""


def test_empty_market_inventory_and_tags_are_text():
    market = "X & <ask>"
    left = collect([row(market, "sell", 100, 1, "source", order_id="x")], symbols=["EMPTY"])
    markup = levels(compare(left, collect([], symbols=["<only>"])))
    assert "<ask>" not in markup and "<only>" not in markup
    assert "X &amp; &lt;ask&gt; · ASK @ 100" in markup and "Order count" in markup
    assert "EMPTY" in markup and "&lt;only&gt;" in markup

import pytest

from tracebook.snapshots.compare import compare
from tracebook.snapshots.model import collect, row


def test_aggregated_depth_ignores_input_order_and_count():
    left = collect([row("X", "BID", 2, "0.2", "a"), row("X", "BUY", 2, "0.1", "b")])
    right = collect([row("X", "buy", 2, "0.3", "c")])
    diff = compare(left, right)
    assert diff["matches"] and diff["levels"] == 1
    assert diff["checked"] == ["depth"]
    assert "priority" in diff["unchecked"]


def test_disappearing_levels_in_market_order():
    left = collect(row("X", side, p, 1, "book") for side in ("ask", "bid") for p in (1, 3, 2))
    diff = compare(left, collect([]))
    assert not diff["matches"]
    assert [d["price"] for d in diff["differences"]] == ["3", "2", "1", "1", "2", "3"]
    assert diff["differences"][0]["actual"] == {"quantity": "0"}


def test_comparing_totals_instead_of_orders_is_a_deliberate_choice():
    a = collect([row("X", "bid", 1, 2, "1", order_id=10)])
    b = collect([row("X", "bid", 1, 2, "2")])
    with pytest.raises(ValueError, match="depth-only"):
        compare(a, b)
    assert compare(a, b, depth_only=True)["matches"]
    assert not compare(a, collect([]))["matches"]
    c = collect([row("X", "bid", 1, 2, "3", order_id=12)])
    assert not compare(c, a)["matches"]


def test_localize_priority_changes_without_counting_insertions_as_reorders():
    def book(orders):
        return collect(row("X", "bid", 2, q, "b", order_id=i) for i, q in orders)

    first = book([(9, 2), (8, 1), (7, 2)])
    next_one = book([(10, 1), (8, 1), (9, 3)])
    diff = compare(first, next_one)["differences"][0]
    assert diff["expected"] == diff["actual"]
    assert diff["queue"] == dict(
        missing=["7"],
        reassigned=[],
        unexpected=["10"],
        resized=[dict(order_id="9", expected="2", actual="3")],
        first_shared_priority_change=dict(position=1, expected="9", actual="8"),
    )
    insertion = book([(10, 1), (9, 2), (8, 1)])
    change = compare(first, insertion)["differences"][0]["queue"]
    assert change["first_shared_priority_change"] is None


def test_top_levels_are_selected_per_market_and_side_with_complete_queues():
    from tracebook.snapshots.read import parse_json

    full = parse_json(
        '{"books":['
        '{"symbol":"X","bids":[[9,5],[10,3],[10,2]],"asks":[[12,3],[11,1]]},'
        '{"symbol":"Y","bids":[[2,1],[1,3]],"asks":[]},'
        '{"symbol":"Z","bids":[],"asks":[]}]}'
    )
    top = parse_json(
        '{"books":['
        '{"symbol":"X","bids":[[10,5]],"asks":[[11,1]]},'
        '{"symbol":"Y","bids":[[2,1]],"asks":[]},'
        '{"symbol":"Z","bids":[],"asks":[]}]}'
    )
    assert not compare(full, top)["matches"]
    report = compare(full, top, levels_per_side=1)
    assert report["matches"] and report["levels"] == 3
    assert report["scope"] == dict(
        levels_per_side=1, expected_omitted_levels=3, actual_omitted_levels=0
    )
    assert "deeper_levels" in report["unchecked"]
    assert len(full.levels) == 6
    assert compare(top, full, levels_per_side=1)["scope"]["actual_omitted_levels"] == 3


def test_top_comparison_does_not_match_a_best_price_to_a_deeper_price():
    a = collect([row("X", "buy", 3, 1, "first"), row("X", "buy", 2, 1, "second")])
    b = collect([row("X", "buy", 2, 1, "first")])
    diff = compare(a, b, levels_per_side=1)
    assert [d["price"] for d in diff["differences"]] == ["3", "2"]


@pytest.mark.parametrize("limit", [0, -1, True, 1.0])
def test_invalid_depth_cutoff_cannot_hide_a_comparison(limit):
    with pytest.raises(ValueError, match="positive integer"):
        compare(collect([]), collect([]), levels_per_side=limit)


def test_count_only_comparable_owners_and_queues_in_the_selected_window():
    def snapshot(group):
        return collect(
            row("X", "buy", price, 1, "row", order_id=oid, owner=1) for price, oid in group
        )

    left = snapshot([(3, 1), (3, 2), (3, 3), (2, 4), (1, 5)])
    right = snapshot([(3, 1), (3, 2), (2, 3), (1, 5)])
    assert compare(left, right)["order_coverage"] == {
        "expected": 5,
        "actual": 4,
        "shared_at_level": 3,
        "shared_priority_queues": 1,
        "owners_compared": 3,
    }
    assert compare(left, right, levels_per_side=1)["order_coverage"]["owners_compared"] == 2
    assert "order_coverage" not in compare(left, right, depth_only=True)


def test_same_singleton_per_price_does_not_exercise_relative_priority():
    def book(*levels):
        return collect(
            row("X", "bid", price, 1, "row", order_id=oid, owner=1) for price, oid in levels
        )

    original = book((3, 1), (3, 2), (2, 3))
    moved = book((3, 1), (2, 2), (2, 3))
    for left, right in [(original, moved), (moved, original), (book((3, 1)), book((3, 1)))]:
        report = compare(left, right)
        assert "priority" not in report["checked"]
        assert "priority" in report["unchecked"]
        assert "owners" in report["checked"]
        assert report["order_coverage"]["shared_priority_queues"] == 0
    assert "priority" in compare(original, original)["checked"]

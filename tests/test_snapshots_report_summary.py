from dataclasses import replace

from tracebook.snapshots.model import collect, row
from tracebook.snapshots.report.summary import overview
from tracebook.snapshots.series import compare_frames


def frames(*quantities):
    return [
        replace(collect([row("X", "bid", 10, q, "x")]), checkpoint=i)
        for i, q in enumerate(quantities)
    ]


def test_first_difference_and_later_regression_stay_visible():
    check = compare_frames(frames(1, 2, 3, 4), frames(1, 9, 3, 8), expect_last=3)
    html = overview(check)
    assert "Initial book</strong>Prior match" in html
    assert "Event 1</strong>First difference" in html
    assert "Event 2</strong>Match restored" in html
    assert "Event 3</strong>Final difference" in html
    assert "requested event index 3" in html


def test_a_matching_last_observation_does_not_overstate_sparse_coverage():
    sample = frames(1, 2, 3, 4)[1::2]
    html = overview(compare_frames(sample, sample))
    assert "Only sampled states" in html and "not verified" in html
    assert "Event 3</strong>Final match" in html and "Event 2" not in html
    cold = overview(compare_frames(frames(3), frames(4)))
    assert cold.count("Initial book") == 1 and "Final match" not in cold

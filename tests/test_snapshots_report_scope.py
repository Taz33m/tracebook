from dataclasses import replace

from tracebook.snapshots.compare import compare
from tracebook.snapshots.model import collect, row
from tracebook.snapshots.report.scope import coverage
from tracebook.snapshots.series import compare_frames


def book(i):
    return replace(
        collect(
            row("DEMO", "ask", price, 1, "sample", order_id=j, owner=0)
            for j, price in enumerate((10, 11, 11), 1)
        ),
        checkpoint=i,
    )


def test_partial_comparison_reports_omissions_and_unknown_checkpoint():
    result = coverage(compare(book(None), book(0), levels_per_side=1))
    assert "expected unavailable · actual 0" in result
    assert "0 with at least two shared orders" in result
    assert "1 expected, 1 actual" in result
    assert "relative queue order, ordered fills" in result
    assert "deeper levels" in result


def test_series_reports_measured_counts_and_sampling_limits():
    frames = [book(1), book(4)]
    result = coverage(compare_frames(frames, frames))
    assert "2 relative queue order" in result
    assert "unsampled states" in result and "input equivalence" in result
    assert "2 with at least two shared orders" in result
    assert "6 at the same price and side" in result


def test_digest_agreement_carries_different_limits_with_and_without_trace():
    declared = dict(
        mode="declared", checkpoints=1, last_sha256="sha256:" + "b" * 64, hashed_events=0
    )
    report = dict(input_digests=declared, unchecked=["input_trace"])
    page = coverage(report)
    assert "No trace was supplied" in page and "input equivalence" in page
    declared.update(mode="rehashed", hashed_events=2, trace_events=3)
    report["unchecked"] = ["engine_inputs"]
    page = coverage(report)
    assert "Rehashed 2 of 3" in page and declared["last_sha256"] in page
    assert "delivery to each engine" in page and "input equivalence" not in page

from dataclasses import replace

from tracebook.snapshots.compare import compare
from tracebook.snapshots.model import collect, row
from tracebook.snapshots.report.body import body, verdict
from tracebook.snapshots.series import compare_frames


def book(index, qty):
    return replace(collect([row("X", "bid", "1", qty, "x")]), checkpoint=index)


def test_series_displays_the_first_changed_book_even_if_the_final_books_agree():
    frames = [book(3, 20), book(5, 30)]
    report = compare_frames(frames, [book(3, 7), frames[1]])
    report["symbol"] = "A&B"
    result = body(report)
    assert "<h1>First difference at event 3</h1>" in result
    assert "-13" in result and "Final match" in result and "A&amp;B" in result
    assert "Sampled checkpoints agree" in body(compare_frames(frames, frames))
    assert verdict(compare_frames([book(0, 2)], [book(0, 8)])) == "Initial books differ"


def test_equal_books_get_distinct_verdict_when_executions_disagree():
    report = compare(book(1, 1), book(1, 1))
    assert "Compared observations agree" in body(report)
    assert "Books agree, execution records differ" == verdict(dict(report, matches=False))
    assert "Books differ" in body(compare(book(1, 2), book(1, 3)))

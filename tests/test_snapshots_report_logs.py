import json
from pathlib import Path

from tracebook.snapshots.compare import compare
from tracebook.snapshots.model import collect
from tracebook.snapshots.logs import with_log
from tracebook.snapshots.report.logs import logs


def test_historical_fifo_report_identifies_the_wrong_party_with_identical_books(tmp_path):
    frame = json.loads((Path(__file__).parents[1] / "viewer/affected.json").read_bytes())["frames"][
        -1
    ]
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text(json.dumps(frame["reference"]["trades"]))
    b.write_text(json.dumps(frame["candidate"]["trades"]))
    report = compare(collect([]), collect([]))
    assert not logs(report)
    html = logs(with_log(report, "fills", a, b))
    assert "First difference at record 1" in html
    assert "Buy order" in html and "146075" in html and "185199" in html
    b.write_text("[]")
    assert "Absent" in logs(with_log(report, "fills", a, b))


def test_equal_counts_do_not_mask_rejected_status_or_empty_logs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text('[{"status":"applied"}]')
    b.write_text('[{"status":"rejected","reason":"INVALID_ORDER","message":"private note"}]')
    report = compare(collect([]), collect([]))
    markup = logs(with_log(report, "outcomes", a, b))
    assert "Outcomes" in markup and "INVALID_ORDER" in markup and "private note" not in markup
    assert "applied" in markup and "rejected" in markup
    a.write_text("[]")
    assert "Fills · Match" in logs(with_log(report, "fills", a, a))

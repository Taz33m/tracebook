from tools.checkpoint_demo import case


def test_only_the_order_by_order_series_shows_a_different_split():
    for every in (1, 2):
        for depth in (True, False):
            sample = case(every, depth)
            rows = sample["frames"]
            assert [row["index"] for row in rows] == list(range(every, 5, every))
            assert sample["different"] == int(every == 1 and not depth)
            assert all(("orders" in f["native"]) != depth for f in rows)
            assert rows[-1]["native"]["total"] == "0"
    _, _, changed, _ = case(1, False)["frames"]
    assert changed["native"]["total"] == changed["reference"]["total"] == "2"
    assert changed["matches"] is False
    assert changed["changes"] == ["-0.000000666667", "+0.000000666667"]
    assert "changes" not in case(1, True)["frames"][2]
    assert changed["native"]["orders"] == [["11", "0.666666"], ["12", "1.333334"]]


def test_published_demo_matches_measured_cli_inputs():
    from tools.checkpoint_demo import ROOT, bundle

    assert (ROOT / "viewer/checkpoints.json").read_bytes() == bundle().encode()


def test_public_receipt_is_byte_identical_to_the_local_command():
    from tools.checkpoint_demo import ROOT, receipt

    report = receipt()
    assert b"First difference at event 3" in report and b"Final match" in report
    assert (ROOT / "viewer/pro-rata.html").read_bytes() == report

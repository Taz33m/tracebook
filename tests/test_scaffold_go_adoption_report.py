"""Report assembly must not present a partial study as a paired result."""

import json

from integrations.scaffold_go.geseq import __main__ as command


def test_default_trial_needs_no_archive_and_preserves_semantic_differences(monkeypatch, capsys):
    monkeypatch.setattr(command.build, "starter", lambda root: "live")
    details = {"boundaries": {"fractional-tail": {"difference": {"event": 1}}}}
    monkeypatch.setattr(command, "evaluate", lambda candidate: details)
    assert command.main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["native_revision"] == command.build.REVISION
    assert report["starter"] == details
    assert "historical" not in report


def test_paired_report_refuses_even_one_changed_trace(monkeypatch, capsys):
    monkeypatch.setattr(command.build, "starter", lambda root: "live")
    monkeypatch.setattr(command.build, "historical", lambda root: "draft")
    monkeypatch.setattr(
        command,
        "evaluate",
        lambda label: {"profiles": {"fifo-limit-v1": {"trace_sha256": ["first", label]}}},
    )
    assert command.main(["--with-draft"]) == 2
    failed = capsys.readouterr()
    assert not failed.out and "campaign traces" in failed.err


def test_no_partial_report_if_the_archive_cannot_be_verified(monkeypatch, capsys):
    monkeypatch.setattr(command.build, "starter", lambda root: "live")
    monkeypatch.setattr(command, "evaluate", lambda label: {"profiles": {}})

    def fail(root):
        raise ValueError("unexpected draft module checksum")

    monkeypatch.setattr(command.build, "historical", fail)
    assert command.main(["--with-draft"]) == 2
    failed = capsys.readouterr()
    assert not failed.out and "unexpected draft module checksum" in failed.err

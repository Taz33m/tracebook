"""Recordings may contain private order flow; keep partial output private."""

import pytest

from tracebook.recording import RecordingError
from tracebook.recording._output import publish


@pytest.mark.parametrize("stdout", [True, False])
def test_publish_discards_prefix_after_late_failure(tmp_path, capsysbinary, stdout):
    def late_failure():
        yield b"private" * 200000
        raise RecordingError("bad last row")

    with pytest.raises(RecordingError, match="bad last row"):
        publish(late_failure(), None if stdout else str(tmp_path / "events.jsonl"))
    assert not list(tmp_path.iterdir())
    assert not capsysbinary.readouterr().out


def test_file_is_private_and_never_replaces_a_competing_writer(tmp_path):
    destination = tmp_path / "result"

    def competing_writer():
        yield b"first\n"
        destination.write_bytes(b"new owner")
        yield b"last\n"

    with pytest.raises(RecordingError, match="already exists"):
        publish(competing_writer(), str(destination))
    assert destination.read_bytes() == b"new owner"
    destination.unlink()
    publish([b"first\n", b"last\n"], str(destination))
    assert destination.read_bytes() == b"first\nlast\n"
    assert destination.stat().st_mode & 0o077 == 0


def test_dangling_output_link_is_never_followed(tmp_path):
    link = tmp_path / "draft"
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(RecordingError, match="already exists"):
        publish([b"data"], str(link))
    assert link.is_symlink()
    assert not (tmp_path / "missing").exists()


def test_stdout_spills_before_reading_the_rest_of_a_large_capture(monkeypatch, capsysbinary):
    import tempfile

    temporary_file = tempfile.TemporaryFile
    spilled = False

    def observe_rollover(*args, **kwargs):
        nonlocal spilled
        spilled = True
        return temporary_file(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryFile", observe_rollover)

    def lines():
        for _ in range(17):
            yield b"a" * 65536
        assert spilled
        assert not capsysbinary.readouterr().out
        yield b"end"

    publish(lines(), "-")
    assert capsysbinary.readouterr().out == b"a" * (17 * 65536) + b"end"

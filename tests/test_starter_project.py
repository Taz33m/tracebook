from pathlib import Path

import pytest

from tracebook.scaffold.project import combine, publish


def test_generated_project_does_not_overwrite_existing_work(tmp_path):
    target = tmp_path / "somewhere" / "Go adapter"
    files = combine({"x": b"header"}, {"dir/example": b"wire"})
    assert publish(target, files) == target.resolve()
    assert (target / "dir/example").read_bytes() == b"wire"
    with pytest.raises(ValueError, match="exists"):
        publish(target, {"x": b"lost"})
    assert (target / "x").read_bytes() == b"header"
    with pytest.raises(ValueError, match="conflicting"):
        combine(files, {"x": b"wrong"})


@pytest.mark.parametrize("bad", ["../x", "/tmp/test", "./x", "x/y/../z", "x//y", ""])
def test_template_paths_cannot_escape_or_alias(tmp_path, bad):
    with pytest.raises(ValueError, match="invalid project"):
        publish(tmp_path / "project", {"first": b"1", bad: b"2"})
    assert not list(tmp_path.iterdir())


def test_no_partial_output_on_collision_or_write_error(tmp_path, monkeypatch):
    from tracebook.scaffold import project

    target = tmp_path / "adapter"
    with pytest.raises(OSError):
        publish(target, {"file": b"data", "file/name": b"data"})
    assert not list(tmp_path.iterdir())
    original = project.publish_directory

    def competing(source: Path, destination: Path, fd: int):
        destination.mkdir()
        original(source, destination, fd)

    monkeypatch.setattr(project, "publish_directory", competing)
    with pytest.raises(ValueError, match="exists"):
        publish(target, {"file": b"data"})
    assert not list(target.iterdir())

import pytest

from tracebook.conformance.cli import main
from tracebook.scaffold.checks import fixtures


@pytest.mark.parametrize("language,path", [("go", "engine.go"), ("rust", "src/engine.rs")])
def test_generate_real_project_and_reject_regeneration(language, path, tmp_path, capsys):
    target = tmp_path / f"my {language} engine"
    args = ["scaffold", language, str(target)]
    assert main(args) == 0
    instructions = (target / "GETTING_STARTED.md").read_text()
    assert "tracebook doctor ." in instructions and path in instructions
    assert (target / path).is_file() and (target / "README.md").is_file()
    for name, data in fixtures().items():
        assert (target / name).read_bytes() == data and name in instructions
    (target / path).write_text("user changes")
    assert main(args) == 2
    assert "exists" in capsys.readouterr().err
    assert (target / path).read_text() == "user changes"


def test_python_starter_compiles_and_reports_the_first_unbound_method(tmp_path, capsys):
    import py_compile
    import sys
    import json

    directory = tmp_path / "python"
    assert main(["scaffold", "python", str(directory)]) == 0
    capsys.readouterr()
    path = directory / "engine.py"
    py_compile.compile(str(path), doraise=True)
    assert main(["doctor", str(directory), "--json", "--candidate", sys.executable, str(path)]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["errors"] == 7 and report["passed"] == 0
    assert "implement submit" in report["checks"][0]["divergence"]["message"]

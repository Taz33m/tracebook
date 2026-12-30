import pytest

from tracebook.conformance.cli import main
from tracebook.scaffold.checks import fixtures


@pytest.mark.parametrize(
    "language,path",
    [
        ("node", "engine.mjs"),
        ("cpp", "engine.hpp"),
        ("java", "Engine.java"),
        ("go", "engine.go"),
        ("rust", "src/engine.rs"),
    ],
)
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
    assert report["errors"] == len(fixtures()) == 11 and report["passed"] == 0
    assert "implement submit" in report["checks"][0]["divergence"]["message"]


def test_generated_unittest_flags_noop_engine_even_with_all_methods_present(tmp_path):
    import subprocess
    import sys

    assert main(["scaffold", "python", str(tmp_path / "engine")]) == 0
    path = tmp_path / "engine"
    (path / "engine.py").write_text(
        "from tracebook.scaffold.runtime import Binding, applied\n"
        "from tracebook.conformance.model import EngineMetadata\n"
        "class Engine(Binding):\n"
        "    metadata=EngineMetadata('noop', '1', 'Python')\n"
        "    def submit(self,event): return applied()\n"
        "    cancel=clear=reduce=replace=submit\n"
        "    def books(self): return []\n"
    )
    result = subprocess.run(
        [sys.executable, "test_engine.py"], cwd=path, capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 1, result.stderr
    assert "operation='fifo'" in result.stderr and "book_state" in result.stderr


def test_extended_checks_are_opt_in_and_shipping_in_every_project(tmp_path, capsys):
    import json
    import sys

    directory = tmp_path / "with-controls"
    assert main(["scaffold", "python", str(directory)]) == 0
    capsys.readouterr()
    guide = (directory / "GETTING_STARTED.md").read_text()
    cases = fixtures(extended=True)
    assert len(cases) == 21
    for name, content in cases.items():
        assert name in guide and (directory / name).read_bytes() == content
    args = ["doctor", str(directory), "--json", "--extended", "--only", "level-sweep"]
    assert main([*args, "--candidate", sys.executable, str(directory / "engine.py")]) == 2
    report = json.loads(capsys.readouterr().out)
    assert [entry["name"] for entry in report["checks"]] == ["level-sweep"]
    assert report["errors"] == 1

"""Keep measured adapter effort tied to inspectable source files."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_every_published_native_size_matches_the_linked_binding():
    text = (ROOT / "docs/adapters.md").read_text()
    rows = re.findall(r"^\| \[.+?\]\(\.\./(integrations/scaffold_[^)]*)\) \| (\d+) \|", text, re.M)
    assert len({name for name, _ in rows}) == len(rows), "duplicate trial path"
    published = {name: int(size) for name, size in rows}
    for expected in (
        "cpp/liquibook.hpp",
        "java/Engine.java",
        "node/engine.mjs",
        "rust/engine.rs",
        "rust/orderbook.rs",
        "go/engine.go",
        "go/geseq/engine.go",
        "go/crypton/engine.go",
        "python/engine.py",
    ):
        assert "integrations/scaffold_" + expected in published
    for file, count in published.items():
        assert len((ROOT / file).read_bytes().splitlines()) == count, file


def test_go_helper_effort_includes_shared_runtime_and_excludes_checks():
    from tracebook.scaffold.go import render

    text = (ROOT / "docs/scaffold-go-trials.md").read_text()
    files = {
        name: len(data.splitlines()) for name, data in render().items() if name.endswith(".go")
    }
    support = sum(n for k, n in files.items() if k != "engine.go" and not k.endswith("_test.go"))
    shared = ("command", "fifo", "queue")
    fifo = sum(files[f"{file}.go"] for file in shared)
    tests = sum(n for k, n in files.items() if k.endswith("_test.go"))
    helpers = sum(files[f"{file}_test.go"] for file in shared)
    assert f"`queue.go` | {fifo} |" in text
    assert f"Other shared runtime support | {support - fifo} |" in text
    assert f"including {helpers} FIFO helper test lines | {tests} |" in text
    trial = ROOT / "integrations/scaffold_go"
    for name in ("engine.go", "crypton/engine.go"):
        total = support + len((trial / name).read_bytes().splitlines())
        assert f"has {total:,}" in text
    checks = len((trial / "crypton/native_test.go").read_bytes().splitlines())
    assert f"Crypton-specific checks | {checks} |" in text

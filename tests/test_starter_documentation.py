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
        "rust/engine.rs",
        "rust/orderbook.rs",
        "go/engine.go",
        "go/crypton/engine.go",
        "python/engine.py",
    ):
        assert "integrations/scaffold_" + expected in published
    for file, count in published.items():
        assert len((ROOT / file).read_bytes().splitlines()) == count, file

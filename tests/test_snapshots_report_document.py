from tracebook.snapshots.report.document import document
from tracebook.snapshots.compare import compare
from tracebook.snapshots.model import collect, row


def test_standalone_document_is_deterministic_and_uses_only_plain_text_from_the_export():
    symbol = "</caption><script>alert(1)</script>"
    a, b = (collect([row(symbol, "ask", 1, size, "row")]) for size in (3, 4))
    comparison = compare(a, b)
    page = document(comparison)
    assert page == document(comparison)
    assert "default-src 'none'" in page and "@media print" in page
    assert "<script" not in page and "&lt;script&gt;" in page
    assert "<link " not in page and "url(" not in page
    assert 'class="delta changed">+1' in page

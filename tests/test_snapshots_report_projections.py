from tracebook.snapshots.report.projections import mappings


def test_export_mapping_discloses_field_paths_without_interpreting_native_names():
    assert mappings({}) == ""
    spec = {"fields": {"owner": "用户", "quantity": "qty</pre><img>"}, "quantity_unit": "0.01"}
    result = mappings({"projections": {"actual": spec}})
    assert "用户" in result and "qty&lt;/pre&gt;&lt;img&gt;" in result
    assert result.count("</pre>") == 1
    assert "Actual export" in result and "0.01" in result
    assert result == mappings({"projections": {"actual": dict(reversed(list(spec.items())))}})

import pytest

from tracebook.conformance import ConformanceConfig, ConformanceError
from tracebook.conformance.model import trace_sha256
from tracebook.conformance.reproduce import load_failure_metadata, run_reproduction


@pytest.mark.parametrize(
    "extra",
    [
        '"schema_version":1,"config":{"tick_size":"1","tick_size":"2"}',
        '"schema_version":true',
        '"schema_version":1.0',
        '"schema_version":1,"campaign_seed":Infinity',
    ],
)
def test_ambiguous_metadata_cannot_select_a_replay_contract(tmp_path, extra):
    path = tmp_path / "failure.json"
    path.write_text('{"artifact_type":"tracebook.conformance.failure",' + extra + "}")
    with pytest.raises(ConformanceError):
        load_failure_metadata(path)


@pytest.mark.parametrize(
    "change,expected",
    [
        (dict(failure_class=None), "failure_class"),
        (dict(expected_reduced_divergence=[]), "expected_reduced_divergence"),
        (dict(config=ConformanceConfig(tick_size=1).to_dict()), "configuration"),
    ],
)
def test_do_not_start_an_engine_with_invalid_reproduction_evidence(change, expected):
    metadata = dict(
        reduced_trace_sha256=trace_sha256(()),
        reduced_event_count=0,
        expected_reduced_divergence={},
        failure_class="book-state drift",
    )
    metadata.update(change)
    with pytest.raises(ConformanceError, match=expected):
        run_reproduction(
            (), lambda config: pytest.fail("started adapter"), ConformanceConfig(), metadata
        )

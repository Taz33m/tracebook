"""Hash-locked adversarial traces for repeatable matching-engine conformance."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, List, Mapping, Tuple

from ..events import MarketEvent
from ..events.market_replay import _load_market_events_bytes, _unique_fields
from .compare import run_conformance
from .model import ARTIFACT_SCHEMA_VERSION, ConformanceConfig, ConformanceError
from .protocol import AdapterFactory

BUNDLED_SUITE_VERSIONS = ("v1", "v2")
LATEST_BUNDLED_SUITE_VERSION = BUNDLED_SUITE_VERSIONS[-1]


@dataclass(frozen=True)
class SuiteCase:
    """One trace and semantic configuration from a conformance suite."""

    name: str
    tags: Tuple[str, ...]
    config: ConformanceConfig
    events_path: Path
    events_sha256: str
    _events: Tuple[MarketEvent, ...] | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def load_events(self) -> List[MarketEvent]:
        if self._events is not None:
            return list(self._events)
        if not self.events_path.is_file():
            raise ConformanceError(
                f"suite case {self.name} event file not found: {self.events_path.name}"
            )
        data = self.events_path.read_bytes()
        actual = _sha256_bytes(data)
        if actual != self.events_sha256:
            raise ConformanceError(
                f"suite case {self.name} sha256 mismatch: expected {self.events_sha256}, "
                f"found {actual}"
            )
        return _load_market_events_bytes(data, self.events_path.suffix.lower())


@dataclass(frozen=True)
class ConformanceSuite:
    """Validated, immutable collection of standard conformance cases."""

    suite_id: str
    suite_hash: str
    description: str
    root: Path
    cases: Tuple[SuiteCase, ...]


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _manifest_hash(manifest: Mapping[str, Any]) -> str:
    payload = dict(manifest)
    payload.pop("suite_hash", None)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _safe_filename(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ConformanceError("suite event path must be a non-empty filename")
    path = Path(value)
    if path.name != value or path.is_absolute() or value in {".", ".."}:
        raise ConformanceError(f"unsafe suite event path: {value!r}")
    return value


def _case_config(name: str, data: Any) -> ConformanceConfig:
    if not isinstance(data, dict):
        raise ConformanceError(f"suite case {name} config must be an object")
    unknown = data.keys() - ConformanceConfig().to_dict().keys()
    if unknown:
        raise ConformanceError(f"suite case {name} has unknown config field {min(unknown)!r}")
    # float(True) and SelfTradePolicy(False) otherwise become plausible settings.
    for field_name in ("tick_size", "self_trade_policy"):
        if isinstance(data.get(field_name), bool):
            raise ConformanceError(f"suite case {name} {field_name} cannot be boolean")
    try:
        return ConformanceConfig.from_dict(data)
    except ConformanceError as exc:
        raise ConformanceError(f"suite case {name} config: {exc}") from exc


def load_conformance_suite(path: str | Path) -> ConformanceSuite:
    """Load and hash-verify a conformance suite directory or manifest."""
    source = Path(path)
    manifest_path = source / "manifest.json" if source.is_dir() else source
    if not manifest_path.is_file():
        raise ConformanceError(f"conformance suite manifest not found: {manifest_path}")
    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
        )
    except (ValueError, RecursionError) as exc:
        raise ConformanceError(f"invalid suite manifest JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ConformanceError("suite manifest must be a JSON object")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ConformanceError("suite schema_version must be 1")
    suite_id = manifest.get("suite_id")
    suite_hash = manifest.get("suite_hash")
    description = manifest.get("description")
    cases_data = manifest.get("cases")
    if not isinstance(suite_id, str) or not suite_id:
        raise ConformanceError("suite_id must be a non-empty string")
    if not isinstance(suite_hash, str) or len(suite_hash) != 71:
        raise ConformanceError("suite_hash must be a SHA-256 digest")
    try:
        actual_suite_hash = _manifest_hash(manifest)
    except (ValueError, RecursionError) as exc:
        raise ConformanceError(f"invalid suite manifest JSON: {exc}") from exc
    if suite_hash != actual_suite_hash:
        raise ConformanceError(
            f"suite_hash mismatch: expected {suite_hash}, found {actual_suite_hash}"
        )
    if not isinstance(description, str) or not description:
        raise ConformanceError("suite description must be a non-empty string")
    if not isinstance(cases_data, list) or not cases_data:
        raise ConformanceError("suite cases must be a non-empty array")

    cases: List[SuiteCase] = []
    seen_names = set()
    seen_paths = set()
    for position, item in enumerate(cases_data, 1):
        if not isinstance(item, Mapping):
            raise ConformanceError(f"suite case {position} must be an object")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ConformanceError(f"suite case {position} requires a name")
        if name in seen_names:
            raise ConformanceError(f"duplicate suite case name: {name}")
        seen_names.add(name)
        filename = _safe_filename(item.get("events"))
        if filename in seen_paths:
            raise ConformanceError(f"duplicate suite event path: {filename}")
        seen_paths.add(filename)
        expected_hash = item.get("sha256")
        if (
            not isinstance(expected_hash, str)
            or not expected_hash.startswith("sha256:")
            or len(expected_hash) != 71
        ):
            raise ConformanceError(f"suite case {name} requires a SHA-256 digest")
        tags = item.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(tag, str) and tag for tag in tags):
            raise ConformanceError(f"suite case {name} tags must be strings")
        events_path = manifest_path.parent / filename
        case = SuiteCase(
            name=name,
            tags=tuple(tags),
            config=_case_config(name, item.get("config", {})),
            events_path=events_path,
            events_sha256=expected_hash,
        )
        object.__setattr__(case, "_events", tuple(case.load_events()))
        cases.append(case)

    return ConformanceSuite(
        suite_id=suite_id,
        suite_hash=suite_hash,
        description=description,
        root=manifest_path.parent,
        cases=tuple(cases),
    )


def copy_bundled_conformance_suite(
    destination: str | Path,
    *,
    suite_version: str = LATEST_BUNDLED_SUITE_VERSION,
) -> ConformanceSuite:
    """Copy one bundled suite version to a new user-owned directory."""
    if suite_version not in BUNDLED_SUITE_VERSIONS:
        versions = ", ".join(BUNDLED_SUITE_VERSIONS)
        raise ConformanceError(
            f"unknown bundled suite version {suite_version!r}; expected one of: {versions}"
        )
    target = Path(destination)
    if target.exists():
        raise ConformanceError(f"destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fixture_root = resources.files("tracebook.conformance.fixtures").joinpath(suite_version)
    created = False
    try:
        target.mkdir()
        created = True
        with resources.as_file(fixture_root) as source:
            for fixture in source.iterdir():
                if fixture.is_file() and fixture.suffix in {".json", ".jsonl"}:
                    shutil.copy2(fixture, target / fixture.name)
    except Exception:
        if created:
            shutil.rmtree(target)
        raise
    return load_conformance_suite(target)


def run_conformance_suite(
    suite: ConformanceSuite,
    candidate_factory: AdapterFactory,
) -> dict:
    """Run every case and return one machine-readable suite artifact."""
    if not suite.cases:
        raise ConformanceError("suite requires at least one case")
    # Public SuiteCase constructors can omit the parsed cache. Verify and
    # retain all their bytes before the first candidate can touch a fixture.
    prepared = [(case, case.load_events()) for case in suite.cases]
    case_results = []
    conformant_cases = 0
    candidate_engine = None
    for case, events in prepared:
        report = run_conformance(
            events,
            candidate_factory,
            config=case.config,
            trace_name=case.name,
        )
        if report.conformant:
            conformant_cases += 1
        if candidate_engine is None:
            candidate_engine = report.candidate_engine.to_dict()
        elif candidate_engine != report.candidate_engine.to_dict():
            raise ConformanceError("candidate engine metadata changed between suite cases")
        case_results.append(
            {
                "name": case.name,
                "tags": list(case.tags),
                "events_sha256": case.events_sha256,
                "report": report.to_dict(),
            }
        )
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_type": "tracebook.conformance.suite_report",
        "suite_id": suite.suite_id,
        "suite_hash": suite.suite_hash,
        "candidate_engine": candidate_engine,
        "case_count": len(suite.cases),
        "conformant_cases": conformant_cases,
        "conformant": conformant_cases == len(suite.cases),
        "cases": case_results,
    }

"""Rebuild the Go comparison with the installed Tracebook and locked native modules."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tracebook import __version__
from tracebook.conformance import generate_campaign_trace, get_campaign_profile, run_conformance
from tracebook.conformance.model import trace_sha256
from tracebook.scaffold.checks import cases, fixtures
from tracebook.scaffold.doctor import diagnose
from tracebook.scaffold.go import render
from tracebook.scaffold.project import publish

from .geseq import build, study

HERE = Path(__file__).resolve().parent
PINS = {
    "intrepidkarthi/orderbook": ("v0.26.0", HERE, HERE.parent / "intrepid_orderbook"),
    "geseq/orderbook": (build.VERSION, build.HERE, build.HERE),
    "cryptonstudio/crypton-matching-engine": ("v0.3.11", HERE / "crypton", HERE / "crypton"),
}
SEEDS = range(42, 67)
LENGTH = 200


def candidate(root: Path, name: str) -> build.Candidate:
    version, binding, pins = PINS[name]
    files = render()
    files.update(fixtures(extended=True))
    files["engine.go"] = (binding / "engine.go").read_bytes()
    for filename in ("go.mod", "go.sum"):
        files[filename] = (pins / filename).read_bytes()
    project = publish(root, files)
    build._go(project, "mod", "verify")
    build._go(project, "build", "-mod=readonly", "-o", "adapter", ".")
    linked = build._go(project, "version", "-m", "adapter").splitlines()
    if any(row.strip().startswith("=>") for row in linked):
        raise ValueError(f"unexpected module replacement for {name}")
    if not any(row.split()[:3] == ["dep", "github.com/" + name, version] for row in linked):
        raise ValueError(f"missing pinned module for {name}")
    return build.Candidate(project, version, build.source_lines(files))


def checks(name: str, peer: build.Candidate) -> dict:
    result = diagnose(peer.project, peer.factory, extended=True)
    rows = result["checks"]
    expected = [case.name for case in cases(extended=True)]
    if result["errors"] or [r["name"] for r in rows] != expected:
        raise ValueError(f"incomplete diagnosis for {name}: {rows}")
    engine = result["engine"]
    if (engine["name"], engine["version"]) != (name, peer.version):
        raise ValueError(f"unexpected engine: {engine}")
    return {row["name"]: row["status"] for row in rows}


def compare(root: Path) -> dict:
    peers = {name: candidate(root / name.split("/")[0], name) for name in PINS}
    scores = {
        name: dict(
            version=peer.version,
            translation_lines=peer.lines["translation"],
            runtime_lines=peer.lines["generated_runtime"],
            checks=checks(name, peer),
            boundaries=study.boundaries(peer),
            profiles={},
        )
        for name, peer in peers.items()
    }
    hashes = {}
    for profile in study.PROFILES:
        config = get_campaign_profile(profile).config
        digest = hashlib.sha256()
        for seed in SEEDS:
            events = generate_campaign_trace(profile, seed, LENGTH)
            digest.update(bytes.fromhex(trace_sha256(events).removeprefix("sha256:")))
            for name, peer in peers.items():
                report = run_conformance(events, peer.factory, config=config)
                engine = report.candidate_engine
                if report.operational_failure or (engine.name, engine.version) != (
                    name,
                    peer.version,
                ):
                    raise ValueError(
                        f"unreliable {name} {profile} seed {seed}: {report.divergence}"
                    )
                stats = scores[name]["profiles"].setdefault(
                    profile, dict(matched_traces=0, compared_events=0, first_difference=None)
                )
                stats["compared_events"] += report.compared_events
                if report.conformant:
                    stats["matched_traces"] += 1
                elif stats["first_difference"] is None:
                    diff = report.divergence
                    stats["first_difference"] = dict(
                        seed=seed,
                        event=diff.event_index,
                        path=diff.path,
                        reference=diff.reference,
                        candidate=diff.candidate,
                    )
        hashes[profile] = digest.hexdigest()
    return dict(
        tracebook=__version__,
        seeds=list(SEEDS),
        events_per_trace=LENGTH,
        trace_set_sha256=hashes,
        engines=scores,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="require the checked-in results")
    args = parser.parse_args()
    with TemporaryDirectory() as root:
        report = compare(Path(root))
    output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    print(output, end="")
    if args.check and output != (HERE / "comparison.json").read_text(encoding="utf-8"):
        raise SystemExit("Go comparison changed. Review the observed results above.")


if __name__ == "__main__":
    main()

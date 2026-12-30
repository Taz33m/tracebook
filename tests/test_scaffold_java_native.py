"""Compile and exercise the generated Java starter with JDK 17 or later."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from zipfile import ZipFile

import pytest

from tracebook.scaffold.java import render

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "src/tracebook/scaffold/java/project"
pytestmark = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_JAVA") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_JAVA=1 for the optional native build",
)


def java_probe(root, source, *files):
    probe = root / "Probe.java"
    probe.write_text(source, encoding="utf-8")
    subprocess.run(
        ["javac", "--release", "17", "-d", root, *(PROJECT / f for f in files), probe],
        check=True,
        timeout=60,
    )
    assert (root / "Probe.class").read_bytes()[6:8] == b"\x00\x3d"
    subprocess.run(["java", "-cp", root, "Probe"], check=True, timeout=20)


def test_java_hooks_are_standalone_and_cannot_return_fills_on_rejection(tmp_path):
    java_probe(
        tmp_path,
        """
import starter.Engine;
import starter.Book.*;
import java.util.List;
public class Probe {
    public static void main(String[] args) {
        try (Engine engine = new Engine("TEST")) {
            engine.replace(new Change(1, null, 0L), new At(2, null));
            throw new AssertionError("unimplemented replace passed");
        } catch (UnsupportedOperationException expected) {
            if (!expected.getMessage().contains("implement replace")) throw expected;
        }
        try {
            new Reply(List.of(new Fill(1, 2, 3, 4)), Reject.INVALID_ORDER);
            throw new AssertionError("mixed reply accepted");
        } catch (IllegalArgumentException expected) {
            if (!expected.getMessage().contains("trades")) throw expected;
        }
    }
}
""",
        "Book.java",
        "Engine.java",
    )


def test_java_grid_handles_ties_exact_round_trips_and_both_ranges(tmp_path):
    java_probe(
        tmp_path,
        """
import starter.Grid;
public class Probe {
    static void check(boolean expected) {
        if (!expected) throw new AssertionError();
    }
    static void invalid(Runnable action) {
        try {
            action.run();
            throw new AssertionError("invalid value accepted");
        } catch (IllegalArgumentException expected) {}
    }
    public static void main(String[] args) {
        Grid grid = new Grid("0.25", 12);
        check(grid.ticks(1.125) == 4 && grid.ticks(1.375) == 6);
        check(grid.ticks(-1) == 0 && grid.lots("-1") == 0);
        check(grid.lots("1e-12") == 1 && grid.lots("4.125") == 4125000000000L);
        check(new Grid("0.01", 0).ticks(1.015) == 101);
        Grid tiny = new Grid("1e-18", 18);
        check(tiny.price(Long.MAX_VALUE).equals("9.223372036854775807"));
        check(tiny.lots(tiny.quantity(Long.MAX_VALUE)) == Long.MAX_VALUE);
        invalid(() -> grid.ticks(Double.MAX_VALUE));
        invalid(() -> grid.ticks(Double.NaN));
        invalid(() -> grid.lots("1e-13"));
        invalid(() -> tiny.lots("9.223372036854775808"));
        invalid(() -> grid.quantity(0));
        invalid(() -> grid.price(-2));
        invalid(() -> new Grid("0", 12));
        invalid(() -> new Grid("1", 19));
    }
}
""",
        "Grid.java",
    )


def project(root):
    for name, data in render().items():
        (root / name).write_bytes(data)
    return root


def build(root, *arguments, check=True):
    return subprocess.run(
        [sys.executable, "build.py", *arguments],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=90,
        check=check,
    )


@pytest.fixture(scope="module")
def starter(tmp_path_factory):
    root = project(tmp_path_factory.mktemp("Java with spaces"))
    build(root)
    return root


def test_generated_jar_contains_only_fresh_java17_classes(starter):
    with ZipFile(starter / "adapter.jar") as jar:
        assert {"starter/Engine.class", "starter/Book.class", "starter/Grid.class"} <= set(
            jar.namelist()
        )
        for name in jar.namelist():
            if name.endswith(".class"):
                assert jar.read(name)[:8] == bytes.fromhex("cafebabe0000003d")


def test_compilation_failure_preserves_the_previous_archive(tmp_path, starter):
    root = project(tmp_path)
    saved = (starter / "adapter.jar").read_bytes()
    (root / "adapter.jar").write_bytes(saved)
    (root / "Engine.java").write_bytes(b"broken")
    result = build(root, check=False)
    assert result.returncode and "Engine.java" in result.stderr
    assert (root / "adapter.jar").read_bytes() == saved


HELLO = {"type": "hello", "protocol": "tracebook.conformance", "protocol_version": 1}


def session(root, *frames, status=2):
    process = subprocess.run(
        [sys.executable, "adapter.py"],
        cwd=root,
        input="".join(json.dumps(row) + "\n" for row in frames),
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert process.returncode == status, process
    return [json.loads(line) for line in process.stdout.splitlines()]


def command(op, **options):
    return {"type": "event", "index": 1, "event": dict(op=op, symbol="ABC", **options)}


def test_java_binding_reuses_protocol_and_validates_before_jvm(tmp_path, starter):
    (error,) = session(project(tmp_path), dict(HELLO, protocol_version=2))
    assert error["code"] == "PROTOCOL_ERROR"
    (error,) = session(tmp_path, HELLO)
    assert error["code"] == "ADAPTER_ERROR" and "run python build.py" in error["message"]
    ready, state, complete = session(
        starter,
        HELLO,
        {"type": "snapshot", "index": 0},
        {"type": "finish", "event_count": 0},
        status=0,
    )
    assert ready["engine"] == {"name": "unbound", "version": "development", "language": "Java"}
    assert state["state"] == {"books": []}
    assert complete == {"type": "complete", "event_count": 0}


@pytest.mark.parametrize(
    ("request_frame", "hook"),
    [
        (command("new", order_id=1, side="BUY", price=100, quantity=4, timestamp_ns=5), "submit"),
        (command("cancel", order_id=7), "cancel"),
        (command("reduce", order_id=3, quantity=0.25), "reduce"),
        (command("replace", order_id=3, price=0), "replace"),
        (command("replace", order_id=3, quantity=0.75), "replace"),
        (command("clear"), "clear"),
    ],
)
def test_unbound_hooks_always_return_actionable_errors(starter, request_frame, hook):
    _, error = session(starter, HELLO, request_frame)
    assert error["code"] == "ADAPTER_ERROR"
    assert f"Engine.java: implement {hook}" in error["message"]


def local_checks(root, *cases):
    return subprocess.run(
        ["java", "-cp", "adapter.jar", "starter.Checks", *cases],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=20,
    )


def test_generated_native_checks_identify_all_stubs_independently(starter):
    result = local_checks(starter)
    assert result.returncode == 1
    assert "set NAME and VERSION" in result.stderr
    for name in ("snapshot", "submit", "cancel", "reduce", "replace", "clear"):
        assert f"FAIL {name} " in result.stderr
        assert f"Engine.java: implement {name}" in result.stderr
    single = local_checks(starter, "reduce")
    assert single.returncode == 1 and "FAIL reduce" in single.stderr
    assert "FAIL submit" not in single.stderr
    unknown = local_checks(starter, "misspelled")
    assert unknown.returncode == 2 and "Unknown check" in unknown.stderr


def test_source_dependencies_rebuild_without_stale_classes(tmp_path):
    external = tmp_path / "native source"
    external.mkdir()
    (external / "Market.java").write_text("package example; public class Market {}")
    root = project(tmp_path)
    build(root, "--sources", external)
    jar = root / "adapter.jar"
    with ZipFile(jar) as archive:
        assert "example/Market.class" in archive.namelist()
    original = jar.read_bytes()
    # Files ignored by the candidate snapshot must never influence the JAR.
    (external / ".git").mkdir()
    (external / ".git/Wrong.java").write_text("package forbidden; public class Wrong {}")
    build(root, "--sources", external)
    assert jar.read_bytes() == original
    build(root)
    with ZipFile(jar) as archive:
        assert "example/Market.class" not in archive.namelist()
    failed = build(root, "--sources", tmp_path / "absent", check=False)
    assert failed.returncode == 2 and "no Java sources" in failed.stderr


@pytest.fixture(scope="module")
def coral_root():
    root = os.environ.get("TRACEBOOK_CORAL_ROOT")
    if not root:
        pytest.skip("set TRACEBOOK_CORAL_ROOT to the three local CoralME checkouts")
    return Path(root)


@pytest.fixture(scope="module")
def coralme(tmp_path_factory, coral_root):
    from integrations.scaffold_java import trial

    run = tmp_path_factory.mktemp("Java engine")
    shutil.copytree(trial.ENGINE.verify(coral_root), run / "candidate")
    return trial.compile_adapter(run, coral_root)


def test_pinned_coralme_passes_native_and_process_checks(coralme):
    from integrations.scaffold_java import trial
    from tracebook.scaffold.doctor import diagnose

    checked = local_checks(coralme)
    assert checked.returncode == 0, checked.stderr
    report = diagnose(coralme, trial.factory(coralme))
    assert report["engine"]["name"] == "CoralME (starter)"
    assert report["engine"]["version"] == "1.11.7"
    from integrations.scaffold_java.coral import ENGINE

    assert report["engine"]["snapshot_id"] == ENGINE.snapshot
    assert report["engine"]["revision"] == ENGINE.revision
    assert report["passed"] == len(report["checks"]) == 11, report
    extra = diagnose(coralme, trial.factory(coralme), extended=True)
    assert extra["engine"] == report["engine"]
    assert extra["passed"] == len(extra["checks"]) == 21, extra


@pytest.mark.parametrize("change", ["edit", "remove", "add", "corrupt"])
def test_stale_java_translations_fail_before_handshake(starter, tmp_path, change):
    root = project(tmp_path)
    archive = root / "adapter.jar"
    archive.write_bytes((starter / archive.name).read_bytes())
    source = root / "Engine.java"
    if change == "edit":
        source.write_bytes(source.read_bytes() + b"\n// new translation\n")
    elif change == "remove":
        source.unlink()
    elif change == "add":
        (root / "Translate.java").write_text("package starter; class Translate {}")
    else:
        archive.write_bytes(b"not a jar")
    (error,) = session(root, HELLO)
    assert error["code"] == "ADAPTER_ERROR"
    assert "rerun python build.py" in error["message"]


@pytest.mark.parametrize(
    ("name", "diagnosis"),
    [
        ("example.Market", "does not directly reference"),
        ("example.Absent", "pinned source did not produce"),
    ],
)
def test_only_direct_dependencies_can_claim_a_java_source_pin(tmp_path, name, diagnosis):
    from tracebook.conformance.evidence import candidate_snapshot_id

    root = project(tmp_path)
    library = root / "library"
    library.mkdir()
    (library / "Market.java").write_text("package example; public class Market {}")
    args = ("--pin-sources", library, name, "a" * 40, candidate_snapshot_id(library))
    result = build(root, *args, check=False)
    assert result.returncode == 2 and diagnosis in result.stderr
    assert not (root / "adapter.jar").exists()
    (library / "Market.java").write_text("stale")
    failed = build(root, *args, check=False)
    assert failed.returncode == 2 and "reviewed snapshot" in failed.stderr


def test_native_and_host_detect_a_mislabeled_maker_fill(tmp_path, coral_root):
    from integrations.scaffold_java.coral import PINS
    from tracebook.conformance import ExternalProcessAdapterFactory, run_conformance
    from tracebook.scaffold.checks import cases

    root = project(tmp_path)
    original = (ROOT / "integrations/scaffold_java/Engine.java").read_text()
    changed = original.replace("new Fill(maker.id(), taker,", "new Fill(taker, taker,")
    assert original != changed
    (root / "Engine.java").write_text(changed)
    build(root, *(item for pin in PINS for item in ("--sources", pin.verify(coral_root))))
    result = local_checks(root, "priority")
    assert result.returncode == 1
    assert "expected Reply" in result.stderr and "buyId=31" in result.stderr

    case = next(check for check in cases() if check.name == "fifo")
    factory = ExternalProcessAdapterFactory([sys.executable, str(root / "adapter.py")])
    diff = run_conformance(case.events, factory).divergence
    assert diff.event_index == 3 and diff.path == "$.observation.trades[0].buy_order_id"
    assert (diff.reference, diff.candidate) == (1, 4)


def test_existing_library_jars_work_in_both_runners_and_cannot_drift(tmp_path):
    source = tmp_path / "upstream"
    source.mkdir()
    java = source / "Native.java"
    java.write_text(
        'package upstream; public class Native { public static String name() { return "real"; } }'
    )
    subprocess.run(["javac", "--release", "17", "-d", source, java], check=True, timeout=30)
    (tmp_path / "lib").mkdir()
    lib = tmp_path / "lib" / ("native library " + "a" * 70 + ".jar")
    with ZipFile(lib, "w") as archive:
        archive.write(source / "upstream/Native.class", "upstream/Native.class")
    root = project(tmp_path)
    engine = root / "Engine.java"
    engine.write_text(
        engine.read_text()
        .replace('"unbound"', "upstream.Native.name()")
        .replace('"development"', '"1"')
    )
    build(root)
    assert local_checks(root, "identity").returncode == 0
    ready, _ = session(root, HELLO, {"type": "finish", "event_count": 0}, status=0)
    assert ready["engine"]["name"] == "real"
    with ZipFile(root / "adapter.jar") as archive:
        assert "upstream/Native.class" not in archive.namelist()
    lib.write_bytes(b"other version")
    (error,) = session(root, HELLO)
    assert "inputs changed" in error["message"]


def test_java_host_rejects_wrong_build_identity(coralme):
    from dataclasses import replace

    from integrations.scaffold_java import trial
    from tracebook.conformance import (
        AdapterProtocolError,
        ConformanceConfig,
        ExternalProcessAdapter,
    )

    for field in ("name", "revision", "snapshot_id"):
        wrong = replace(trial.IDENTITY, **{field: "stale"})
        with pytest.raises(AdapterProtocolError, match=f"candidate {field} does not match"):
            ExternalProcessAdapter(
                [sys.executable, "-B", "adapter.py"],
                ConformanceConfig(),
                cwd=coralme,
                expected_identity=wrong,
            )


def test_retained_library_sources_are_also_checked(coralme, tmp_path):
    from integrations.scaffold_java import trial

    workspace = shutil.copytree(coralme.parent, tmp_path / "retained")
    trial.check_sources(workspace)
    (workspace / "build/coralds/changed").touch()
    with pytest.raises(ValueError, match="captured coralds source changed"):
        trial.check_sources(workspace)


@pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_JAVA_CAPTURE") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_JAVA_CAPTURE=1 for two complete qualifications",
)
def test_captured_java_qualifications_match_with_fresh_jars(tmp_path, coral_root):
    from integrations.scaffold_java import trial
    from tracebook.conformance.evidence import verify_evidence_manifest

    workspace = tmp_path / "pair"
    manifest = trial.capture(coral_root, workspace)
    evidence = verify_evidence_manifest(manifest, expected_revision=trial.ENGINE.revision)
    assert evidence["candidate"] == trial.IDENTITY.to_dict()
    assert evidence["status"] == "qualified"
    assert evidence["equality"]["artifact_bytes"]
    first, second = evidence["runs"]
    jars = [workspace / run["adapter_root"] / "adapter.jar" for run in (first, second)]
    assert not jars[0].samefile(jars[1])
    assert jars[0].read_bytes() == jars[1].read_bytes()
    for run in (first, second):
        assert run["generated_campaign"]["completed_traces"] == 25
        assert run["fixed_cases"]["passed"] == 3
    (workspace / first["candidate_root"] / "extra").touch()
    with pytest.raises(ValueError, match="candidate tree changed"):
        verify_evidence_manifest(manifest, expected_revision=trial.ENGINE.revision)


def test_coralme_public_api_differs_from_wire_validation(coralme):
    native = subprocess.check_output(
        ["java", "-cp", coralme / "adapter.jar", ROOT / "integrations/scaffold_java/Boundary.java"],
        text=True,
        timeout=30,
    )
    assert native.splitlines() == [
        "Zero ticks rested = true",
        "Active after removing five of four = false",
    ]
    zero = command("new", order_id=1, side="BUY", price=0, quantity=4)
    valid = command("new", order_id=2, side="BUY", price=100, quantity=4)
    over = command("reduce", order_id=2, quantity=5)
    _, rejected, accepted, excess, snapshot, _ = session(
        coralme,
        HELLO,
        zero,
        dict(valid, index=2),
        dict(over, index=3),
        {"type": "snapshot", "index": 3},
        {"type": "finish", "event_count": 3},
        status=0,
    )
    assert rejected["outcome"]["reason"] == "INVALID_ORDER"
    assert excess["outcome"]["reason"] == "INVALID_ORDER"
    assert accepted["state_hash"] == excess["state_hash"]
    (order,) = snapshot["state"]["books"][0]["bids"]
    assert (order["order_id"], order["remaining_quantity"]) == (2, "4")


def test_java_cleanup_runs_for_every_symbol_and_logs_stay_off_stdout(tmp_path):
    root = project(tmp_path)
    source = root / "Engine.java"
    body = source.read_text()
    body = body.replace(
        "    public Engine(String symbol) {",
        """
    private final String symbol;
    public Engine(String symbol) {
        this.symbol = symbol;
        System.out.println("opened " + symbol);
""",
    )
    body = body.replace(
        'throw new UnsupportedOperationException("Engine.java: implement clear");',
        "return Reply.applied();",
    )
    body = body.replace(
        'throw new UnsupportedOperationException("Engine.java: implement snapshot");',
        "return List.of();",
    )
    body = body.replace(
        "    public Engine(String symbol)",
        """
    @Override public void close() {
        System.out.println("closed " + symbol);
        if (symbol.equals("A")) throw new IllegalStateException("native flush failed");
    }
    public Engine(String symbol)""",
    )
    source.write_text(body)
    build(root)
    frames = [
        HELLO,
        {"type": "event", "index": 1, "event": {"symbol": "A", "op": "clear"}},
        {"type": "event", "index": 2, "event": {"symbol": "B", "op": "clear"}},
        {"type": "finish", "event_count": 2},
    ]
    proc = subprocess.run(
        [sys.executable, "adapter.py"],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=20,
        input="".join(json.dumps(row) + "\n" for row in frames),
    )
    assert proc.returncode == 2
    ready, first, second, error = map(json.loads, proc.stdout.splitlines())
    assert ready["type"] == "ready"
    assert first["type"] == second["type"] == "observation"
    assert error["code"] == "ADAPTER_ERROR"
    assert "close 'A'" in error["message"] and "native flush failed" in error["message"]
    assert proc.stderr.splitlines()[-4:] == ["opened A", "opened B", "closed A", "closed B"]


@pytest.mark.parametrize("changed", ["stale class", "partial pin", "missing class"])
def test_repacked_java_classes_cannot_silently_reuse_the_old_build_record(
    starter, tmp_path, changed
):
    root = project(tmp_path)
    with ZipFile(starter / "adapter.jar") as original, ZipFile(root / "adapter.jar", "w") as jar:
        for path in original.namelist():
            data = original.read(path)
            if path == "starter/Engine.class":
                if changed == "stale class":
                    data = data.replace(b"unbound", b"changed")
                if changed == "missing class":
                    continue
            if path == "META-INF/tracebook.json" and changed == "partial pin":
                data = json.dumps(dict(json.loads(data), revision="b" * 40)).encode()
            jar.writestr(path, data)
    (error,) = session(root, HELLO)
    assert error["code"] == "ADAPTER_ERROR"
    assert "invalid adapter.jar" in error["message"]


def test_embedded_jvm_cannot_relabel_old_classes_after_rebuild(tmp_path):
    root = project(tmp_path)
    build(root)
    script = """
import subprocess
import sys
from pathlib import Path
from adapter import Adapter
from tracebook.conformance import ConformanceConfig

for _ in range(2):
    Adapter(ConformanceConfig()).close()
source = Path("Engine.java")
source.write_text(source.read_text().replace('"unbound"', '"rebuilt"'))
subprocess.run([sys.executable, "build.py"], check=True)
try:
    Adapter(ConformanceConfig())
except RuntimeError as error:
    assert "fresh adapter process" in str(error)
else:
    raise AssertionError("stale JVM accepted new metadata")
"""
    subprocess.run([sys.executable, "-c", script], cwd=root, check=True, timeout=90)
    ready, _ = session(root, HELLO, {"type": "finish", "event_count": 0}, status=0)
    assert ready["engine"]["name"] == "rebuilt"


def test_jvm_architecture_error_points_to_the_runtime_selection(starter):
    script = """
import jpype
from adapter import Adapter
from tracebook.conformance import ConformanceConfig
def unavailable(**kwargs):
    raise OSError("Bad CPU type")
jpype.startJVM = unavailable
try:
    Adapter(ConformanceConfig())
except RuntimeError as error:
    assert "JAVA_HOME" in str(error) and "Bad CPU type" in str(error)
else:
    raise AssertionError("JVM startup failure ignored")
"""
    subprocess.run([sys.executable, "-c", script], cwd=starter, check=True, timeout=15)


def test_a_class_inside_ignored_git_metadata_cannot_claim_a_reviewed_source_pin(tmp_path):
    from tracebook.conformance.evidence import candidate_snapshot_id

    library = tmp_path / "engine"
    library.mkdir()
    snapshot = candidate_snapshot_id(library)
    (library / ".git").mkdir()
    (library / ".git/Market.java").write_text("package example; public class Market {}")
    assert candidate_snapshot_id(library) == snapshot
    root = project(tmp_path)
    failed = build(
        root, "--pin-sources", library, "example.Market", "a" * 40, snapshot, check=False
    )
    assert failed.returncode == 2
    assert "no Java sources" in failed.stderr and not (root / "adapter.jar").exists()


def test_rejected_id_must_remain_available_even_when_the_queue_is_unchanged(tmp_path):
    root = project(tmp_path)
    path = root / "Engine.java"
    source = path.read_text().replace(
        "    public Engine(String symbol)",
        """    private final java.util.Set<Long> seen = new java.util.HashSet<>();
    private final List<Limit> live = new java.util.ArrayList<>();
    public Engine(String symbol)""",
    )
    source = source.replace(
        'throw new UnsupportedOperationException("Engine.java: implement submit");',
        """if (!seen.add(order.id())) return Reply.rejected(Reject.DUPLICATE_ORDER_ID);
        if (order.ticks() <= 0 || order.lots() <= 0) {
            if (order.lots() != 0) seen.remove(order.id());
            return Reply.rejected(Reject.INVALID_ORDER);
        }
        live.add(order);
        return Reply.applied();""",
    ).replace(
        'throw new UnsupportedOperationException("Engine.java: implement snapshot");',
        "return List.copyOf(live);",
    )
    path.write_text(source)
    build(root)
    rejected = local_checks(root, "submit")
    assert rejected.returncode == 1
    assert "FAIL submit" in rejected.stderr and "DUPLICATE_ORDER_ID" in rejected.stderr

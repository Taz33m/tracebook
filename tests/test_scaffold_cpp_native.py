"""Build and exercise generated C++ projects when native tooling is installed."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from integrations.scaffold_cpp import trial
from tracebook.scaffold.cpp import render

PROJECT = Path(__file__).resolve().parents[1] / "src/tracebook/scaffold/cpp/project"
pytestmark = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_CPP") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_CPP=1 to build C++ projects",
)


def test_hooks_are_usable_without_protocol_or_python_headers(tmp_path):
    source = r"""
#include "engine.hpp"
#include <iostream>
#include <type_traits>

using namespace tracebook;
static_assert(!std::is_convertible_v<bool, Reply>);
static_assert(!std::is_convertible_v<int, Side>);
int main() {
    Book book{"ABC"};
    try {
        book.submit({1, Side::Sell, 123, 42, -7}, {1, std::nullopt});
    } catch (const std::logic_error& error) {
        std::cout << error.what();
        return 0;
    }
    return 1;
}
"""
    program = tmp_path / "hooks"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-I",
            PROJECT,
            "-x",
            "c++",
            "-",
            "-o",
            program,
        ],
        input=source,
        text=True,
        check=True,
        timeout=60,
    )
    message = subprocess.check_output([program], text=True, timeout=10)
    assert message == "engine.hpp: implement Book::submit"


def project(root):
    for path, body in render().items():
        (root / path).write_bytes(body)
    return root


def build(root, *options):
    subprocess.run([sys.executable, "build.py", *options], cwd=root, check=True, timeout=180)


@pytest.fixture(scope="module")
def starter(tmp_path_factory):
    root = project(tmp_path_factory.mktemp("cpp with spaces"))
    build(root)
    return root


def test_native_bridge_preserves_width_and_optional_inputs(starter):
    script = """
import _tracebook_cpp as cpp

order = cpp.Limit(2**64 - 1, cpp.Side.BUY, 99, 2**64 - 1, -(2**63))
assert (order.id, order.ticks, order.lots, order.owner) == (2**64 - 1, 99, 2**64 - 1, -(2**63))
book = cpp.Book("ABC")
try:
    book.replace(cpp.Change(order.id, 0, None), cpp.At(1, None))
except RuntimeError as error:
    assert "implement Book::replace" in str(error)
else:
    raise AssertionError("unfinished replacement accepted")
"""
    subprocess.run([sys.executable, "-c", script], cwd=starter, check=True, timeout=10)


HELLO = {"type": "hello", "protocol": "tracebook.conformance", "protocol_version": 1}


def session(root, *frames, status=2):
    proc = subprocess.run(
        [sys.executable, "adapter.py"],
        cwd=root,
        input="".join(json.dumps(frame) + "\n" for frame in frames),
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert proc.returncode == status, proc
    return [json.loads(line) for line in proc.stdout.splitlines()]


def test_shared_server_validates_frames_and_reports_cpp_identity(starter):
    ready, snapshot, complete = session(
        starter,
        HELLO,
        {"type": "snapshot", "index": 0},
        {"type": "finish", "event_count": 0},
        status=0,
    )
    assert ready["engine"] == {"name": "unbound", "language": "C++", "version": "development"}
    assert snapshot["state"]["books"] == []
    assert complete == {"type": "complete", "event_count": 0}
    (error,) = session(starter, dict(HELLO, protocol_version=2))
    assert error["code"] == "PROTOCOL_ERROR"


def event(op, **kwargs):
    payload = dict(op=op, symbol="A", **kwargs)
    return dict(type="event", index=1, event=payload)


@pytest.mark.parametrize(
    ("request_frame", "hook"),
    [
        (event("new", order_id=1, side="SELL", price=1, quantity=2), "submit"),
        (event("reduce", order_id=1, quantity=1), "reduce"),
        (event("replace", order_id=1, price=0), "replace"),
        (event("cancel", order_id=1), "cancel"),
        (event("clear"), "clear"),
    ],
)
def test_stubs_cannot_emit_successful_observations(starter, request_frame, hook):
    _, error = session(starter, HELLO, request_frame)
    assert error["code"] == "ADAPTER_ERROR"
    assert f"engine.hpp: implement Book::{hook}" in error["message"]


@pytest.fixture(scope="module")
def rejecting(tmp_path_factory):
    root = project(tmp_path_factory.mktemp("cpp rejects"))
    path = root / "engine.hpp"
    text = path.read_text().replace("public:", "    Queue orders;\npublic:")
    hooks = {
        "submit": """
        if (order.id == 88) return Fills{{4, 6, 99, 2}, {4, 0, 99, 1}};
        return Reject::InvalidOrder;""",
        "cancel": """
        if (id == 97) orders.push_back({id, Side::Sell, 6, 0, -1});
        if (id == 98) orders.push_back({id, static_cast<Side>(9), 1, 1, -1});
        if (id == 99) orders.push_back({id, Side::Buy, 1, 1, -1});
        return Reject::Inactive;""",
        "reduce": "return Reject::Inactive;",
        "replace": "return Reject::Inactive;",
        "clear": "orders.clear(); return Fills{};",
        "snapshot": "return orders;",
    }
    for hook, body in hooks.items():
        text = text.replace(f'throw std::logic_error("engine.hpp: implement Book::{hook}");', body)
    path.write_text(text)
    build(root)
    return root


@pytest.mark.parametrize(
    "frame",
    [
        event("cancel", order_id=2),
        event("reduce", order_id=2, quantity=1),
        event("replace", order_id=2, price=4),
    ],
)
def test_unknown_lifecycle_lookup_has_no_empty_book(rejecting, frame):
    _, observed, snapshot, _ = session(
        rejecting,
        HELLO,
        frame,
        {"type": "snapshot", "index": 1},
        {"type": "finish", "event_count": 1},
        status=0,
    )
    assert observed["outcome"]["reason"] == "ORDER_NOT_ACTIVE"
    assert snapshot["state"]["books"] == []


def test_rejected_native_mutations_and_empty_symbols_remain_visible(rejecting):
    frames = [
        event("cancel", order_id=99),
        event("new", order_id=9, price=-1, side="SELL", quantity=1),
        event("clear"),
    ]
    for index, symbol in enumerate(("ZZZ", "BBB", "AAA"), 1):
        frames[index - 1]["index"] = index
        frames[index - 1]["event"]["symbol"] = symbol
    _, cancel, submit, clear, snapshot, _ = session(
        rejecting,
        HELLO,
        *frames,
        {"type": "snapshot", "index": 3},
        {"type": "finish", "event_count": 3},
        status=0,
    )
    assert cancel["outcome"]["reason"] == "ORDER_NOT_ACTIVE"
    assert submit["outcome"]["reason"] == "INVALID_ORDER"
    assert clear["outcome"]["status"] == "applied"
    assert cancel["resting_order_count"] == clear["resting_order_count"] == 1
    books = snapshot["state"]["books"]
    assert [book["symbol"] for book in books] == ["AAA", "BBB", "ZZZ"]
    assert books[-1]["bids"][0]["order_id"] == 99


def native_checks(root, *cases):
    return subprocess.run(
        [sys.executable, "test_engine.py", *cases],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_native_checks_independently_name_every_missing_translation(starter):
    result = native_checks(starter)
    assert result.returncode == 1
    assert "set Book::name" in result.stderr
    for hook in ("submit", "cancel", "reduce", "replace", "clear", "snapshot"):
        assert f"implement Book::{hook}" in result.stderr
    single = native_checks(starter, "Hooks.test_reduce")
    assert single.returncode == 1
    assert "implement Book::reduce" in single.stderr
    assert "implement Book::submit" not in single.stderr


def test_local_checks_detect_implemented_but_invalid_submission(rejecting):
    result = native_checks(rejecting, "Hooks.test_submit")
    assert result.returncode == 1
    assert "INVALID_ORDER" in result.stderr


@pytest.fixture(scope="module")
def liquibook(tmp_path_factory):
    checkout = os.environ.get("TRACEBOOK_LIQUIBOOK_CHECKOUT")
    if not checkout:
        pytest.skip("set TRACEBOOK_LIQUIBOOK_CHECKOUT for the pinned C++ trial")
    root = tmp_path_factory.mktemp("native") / "C++ trial"
    assert trial.run(Path(checkout), root) == 1
    return root


def test_liquibook_public_replace_loses_priority_on_partial_reduction(liquibook):
    from tracebook.scaffold.doctor import diagnose

    report = diagnose(liquibook, trial.factory(liquibook))
    assert report["engine"]["version"] == trial.REVISION[:12]
    assert report["engine"]["revision"] == trial.REVISION
    assert report["engine"]["snapshot_id"] == trial.SNAPSHOT
    assert not report["errors"]
    (difference,) = [row for row in report["checks"] if row["status"] != "pass"]
    assert difference["name"] == "reduce"
    diff = difference["divergence"]
    assert diff["event_index"] == 3
    assert diff["path"] == "$.state.books[0].bids[0].order_id"
    assert (diff["reference"], diff["candidate"]) == (1, 2)


def test_liquibook_priority_loss_persists_after_an_intervening_fill(liquibook):
    from tracebook.scaffold.doctor import diagnose

    report = diagnose(liquibook, trial.factory(liquibook), extended=True)
    assert (report["passed"], report["errors"]) == (19, 0)
    mismatches = {
        row["name"]: row["divergence"] for row in report["checks"] if row["status"] != "pass"
    }
    assert {key: diff["event_index"] for key, diff in mismatches.items()} == {
        "reduce": 3,
        "partial-reduce": 4,
    }
    for diff in mismatches.values():
        assert diff["path"] == "$.state.books[0].bids[0].order_id"
        assert (diff["reference"], diff["candidate"]) == (1, 2)


def test_native_checks_also_detect_real_queue_reordering(liquibook):
    local = native_checks(liquibook)
    assert local.returncode == 1
    assert "a partial reduction must keep the first bid ahead of its peer" in local.stderr
    assert "FAILED (failures=1)" in local.stderr
    for case in ("test_crossing_replace", "test_trade_sequence"):
        result = native_checks(liquibook, "Hooks." + case)
        assert result.returncode == 0, result.stderr


def test_missing_build_returns_actionable_protocol_error(tmp_path):
    (error,) = session(project(tmp_path), HELLO)
    assert error["code"] == "ADAPTER_ERROR"
    assert "run python build.py" in error["message"]


@pytest.mark.parametrize("filename", ["native.hpp", "engine.hpp", "bridge.cpp"])
def test_stale_extension_cannot_pass_as_a_fresh_implementation(tmp_path, starter, filename):
    root = shutil.copytree(starter, tmp_path / "changed")
    path = root / filename
    path.write_bytes(path.read_bytes() + b"\n// edited\n")
    (error,) = session(root, HELLO)
    assert error["code"] == "ADAPTER_ERROR"
    assert "sources changed" in error["message"]
    assert "sources changed" in native_checks(root).stderr


def test_compiler_must_actually_read_the_pinned_header(tmp_path, starter):
    from tracebook.conformance.evidence import candidate_snapshot_id

    engine = tmp_path / "not linked"
    engine.mkdir()
    (engine / "unused.hpp").write_bytes(b"")
    root = shutil.copytree(starter, tmp_path / "build")
    proc = subprocess.run(
        [
            sys.executable,
            "build.py",
            "--pin-headers",
            engine,
            "unused.hpp",
            trial.REVISION,
            candidate_snapshot_id(engine),
        ],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert proc.returncode == 2
    assert "did not include pinned header" in proc.stderr
    # Both entry points must refuse the old extension after a failed pinned rebuild.
    (error,) = session(root, HELLO)
    assert error["code"] == "ADAPTER_ERROR"
    assert "run python build.py" in error["message"]
    assert "run python build.py" in native_checks(root).stderr


def test_public_liquibook_alone_moves_a_reduced_bid_to_the_tail(tmp_path):
    checkout = os.environ.get("TRACEBOOK_LIQUIBOOK_CHECKOUT")
    if not checkout:
        pytest.skip("set TRACEBOOK_LIQUIBOOK_CHECKOUT for the standalone C++ probe")
    include = trial.verify(Path(checkout))
    program = tmp_path / "reduction"
    source = Path(trial.__file__).with_name("reduction.cpp")
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-I", include, source, "-o", program],
        check=True,
        timeout=60,
    )
    observed = subprocess.check_output([program], text=True, timeout=10)
    assert observed.splitlines() == ["Before", "1 x 4", "2 x 4", "After", "2 x 4", "1 x 3"]


def test_pinned_qualification_reduces_to_two_asks_and_a_decrement(liquibook):
    from tracebook.conformance import run_conformance
    from tracebook.events import load_market_events

    root = liquibook / "qualification"
    report = json.loads((root / "qualification.json").read_bytes())
    assert not report["qualified"]
    assert report["checks"]["fixed_cases"]["passed"] == 2
    assert report["candidate_engine"]["snapshot_id"] == trial.SNAPSHOT
    failure = report["campaign"]["failure"]
    assert failure["original_divergence_event"] == 171
    assert failure["one_minimal"] and failure["minimized_event_count"] == 3
    events = tuple(load_market_events(root / "reduced.jsonl"))
    assert [event.op for event in events] == ["new", "new", "reduce"]
    replay = run_conformance(events, trial.factory(liquibook))
    assert not replay.operational_failure
    diff = replay.divergence
    assert diff.path == "$.state.books[0].asks[0].order_id"
    assert (diff.reference, diff.candidate) == (events[0].order_id, events[1].order_id)


@pytest.mark.parametrize("field", ["name", "revision", "snapshot_id"])
def test_host_rejects_a_different_pin_before_the_first_event(liquibook, field):
    from dataclasses import replace
    from tracebook.conformance import (
        AdapterProtocolError,
        ConformanceConfig,
        ExternalProcessAdapter,
    )

    identity = replace(trial.IDENTITY, **{field: "wrong"})
    with pytest.raises(AdapterProtocolError, match=f"candidate {field} does not match"):
        ExternalProcessAdapter(
            [sys.executable, str(liquibook / "adapter.py")],
            ConformanceConfig(),
            expected_identity=identity,
        )


def test_out_of_line_hook_can_link_a_native_translation_unit(tmp_path):
    from tracebook.conformance.evidence import candidate_snapshot_id

    include = tmp_path / "native code"
    include.mkdir()
    (include / "market.hpp").write_text("inline bool cancel(unsigned long long) { return false; }")
    root = project(tmp_path)
    header = root / "engine.hpp"
    code = header.read_text()
    start = code.index("    Reply cancel(")
    end = code.index("    Reply reduce(")
    header.write_text(code[:start] + "    Reply cancel(Units id, At at);\n" + code[end:])
    implementation = root / "engine.cpp"
    implementation.write_text("""
#include "engine.hpp"
#include <market.hpp>
namespace tracebook {
Reply Book::cancel(Units id, At) {
    if (!::cancel(id)) return Reject::Inactive;
    return Fills{};
}
}
""")
    build(
        root, "--pin-headers", include, "market.hpp", trial.REVISION, candidate_snapshot_id(include)
    )
    local = native_checks(root, "Hooks.test_cancel")
    assert "implement Book::snapshot" in local.stderr
    assert "implement Book::cancel" not in local.stderr
    implementation.unlink()
    (error,) = session(root, HELLO)
    assert "sources changed" in error["message"]


@pytest.mark.parametrize(
    ("command", "where", "reason"),
    [
        (event("cancel", order_id=97), "snapshot 'A' order[0]", "remaining_quantity"),
        (event("cancel", order_id=98), "snapshot 'A' order[0]", "unknown native side"),
        (
            event("new", order_id=88, price=1, quantity=2, side="SELL"),
            "fill[1]",
            "sell_order_id",
        ),
    ],
)
def test_malformed_native_rows_fail_with_exact_event_and_position(
    rejecting, command, where, reason
):
    _, error = session(rejecting, HELLO, command)
    assert error["code"] == "ADAPTER_ERROR"
    assert "event 1" in error["message"]
    assert where in error["message"]
    assert reason in error["message"]


def test_linking_a_native_archive_with_spaces_and_no_python_dependency(tmp_path):
    lib = tmp_path / "compiled matcher"
    lib.mkdir()
    (lib / "engine_api.hpp").write_text("unsigned long long engine_cancel(unsigned long long id);")
    source = lib / "engine_api.cpp"
    source.write_text("unsigned long long engine_cancel(unsigned long long id) { return id + 99; }")
    obj = lib / "engine_api.o"
    archive = lib / "lib matcher.a"
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-fPIC", "-c", source, "-o", obj],
        check=True,
        timeout=60,
    )
    subprocess.run(["ar", "rcs", archive, obj], check=True, timeout=60)
    root = project(tmp_path)
    path = root / "engine.hpp"
    text = path.read_text().replace(
        '#include "native.hpp"', '#include "native.hpp"\n#include <engine_api.hpp>'
    )
    text = text.replace(
        'throw std::logic_error("engine.hpp: implement Book::cancel");',
        'throw std::runtime_error("engine result " + std::to_string(engine_cancel(id)));',
    )
    path.write_text(text)
    build(root, "-I", lib, "--archive", archive)
    _, error = session(root, HELLO, event("cancel", order_id=5))
    assert "engine result 104" in error["message"]


@pytest.mark.parametrize(
    ("field", "value", "expect"),
    [
        ("order_id", 2**64, "order_id"),
        ("owner", -(2**63) - 1, "owner"),
        ("timestamp_ns", 2**64, "timestamp_ns"),
        ("quantity", 1e-13, "off the native lot grid"),
        ("price", 1e200, "price in ticks"),
        ("order_type", "IOC", "cannot submit IOC"),
    ],
)
def test_unsupported_input_cannot_become_a_native_rejection(starter, field, value, expect):
    command = event("new", order_id=1, side="BUY", price=10, quantity=1)
    command["event"][field] = value
    _, error = session(starter, HELLO, command)
    assert error["code"] == "ADAPTER_ERROR"
    assert expect in error["message"]
    assert "implement Book" not in error["message"]


def test_real_native_decimal_fill_and_limits(liquibook):
    max_id = 2**64 - 1
    first = event(
        "new", order_id=max_id, side="BUY", owner=-(2**63), price=1.125, quantity=0.000003
    )
    second = event("new", order_id=2, side="SELL", price=1, quantity=0.000001)
    second["index"] = 2
    _, _, observed, state, _ = session(
        liquibook,
        dict(HELLO, config={"tick_size": "0.25"}),
        first,
        second,
        {"type": "snapshot", "index": 2},
        {"type": "finish", "event_count": 2},
        status=0,
    )
    assert observed["trades"] == [
        dict(symbol="A", buy_order_id=max_id, sell_order_id=2, price="1", quantity="0.000001")
    ]
    (bid,) = state["state"]["books"][0]["bids"]
    assert bid["owner"] == -(2**63)
    assert bid["remaining_quantity"] == "0.000002"
    for size, reason in ((1e-7, "lot grid"), (2147.483648, "reduction range")):
        first["event"]["quantity"] = size
        _, error = session(liquibook, HELLO, first)
        assert error["code"] == "ADAPTER_ERROR"
        assert reason in error["message"]

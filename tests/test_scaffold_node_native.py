"""Run the generated ESM project with Node 24+. No npm install required."""

import os
from pathlib import Path
import subprocess

import pytest

from tracebook.scaffold.node import render

pytestmark = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_NODE") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_NODE=1 with Node.js 24+",
)


@pytest.fixture
def project(tmp_path):
    for name, data in render().items():
        (tmp_path / name).write_bytes(data)
    return tmp_path


def node(project: Path, *args: str, stdin: str = "", status: int = 0):
    result = subprocess.run(
        ["node", *args], cwd=project, text=True, capture_output=True, input=stdin, timeout=10
    )
    assert result.returncode == status, result.stdout + result.stderr
    return result


def evaluate(project, script):
    return node(
        project, "--input-type=module", "-e", "import assert from 'node:assert/strict';\n" + script
    )


def test_unbound_checks_exercise_each_hook_and_identity_separately(project):
    for path in project.glob("*.mjs"):
        node(project, "--check", path.name)
    report = node(project, "--test", "checks.test.mjs", status=1).stdout
    assert "set identity.name" in report
    for hook in ("submit", "cancel", "reduce", "replace", "clear", "snapshot"):
        assert f"implement {hook}" in report
    only = node(project, "--test", "--test-name-pattern=cancel", "checks.test.mjs", status=1)
    assert "implement cancel" in only.stdout
    assert "implement submit" not in only.stdout


@pytest.mark.parametrize("field", ["name", "version"])
def test_identity_rejects_padded_placeholders(project, field):
    path = project / "engine.mjs"
    name = " unbound " if field == "name" else "native"
    version = " development " if field == "version" else "1"
    path.write_text(
        path.read_text().replace("'unbound'", repr(name)).replace("'development'", repr(version))
    )
    result = node(project, "--test", "--test-name-pattern=identity", "checks.test.mjs", status=1)
    assert f"set identity.{field}" in result.stdout


def test_applied_without_native_cancellation_fails(project):
    path = project / "engine.mjs"
    text = path.read_text().replace("cancel(id, at) {", "cancel(id, at) { return applied();")
    path.write_text(text)
    result = node(project, "--test", "--test-name-pattern=cancel", "checks.test.mjs", status=1)
    assert "ORDER_NOT_ACTIVE" in result.stdout


def test_wire_preserves_source_tokens_and_rejects_collapsed_fields(project):
    evaluate(
        project,
        r"""
        import { decode, encode, ProtocolError } from './wire.mjs';
        const frame = decode('{"id":9007199254740993,"size":1.23000000000000001e-2,"s":"a:b"}');
        assert.equal(frame.id, 9007199254740993n);
        assert.equal(frame.size.source, '1.23000000000000001e-2');
        assert.equal(encode({ id: frame.id, owner: -frame.id }),
                     '{"id":9007199254740993,"owner":-9007199254740993}');
        const nested = '{"n":'.repeat(20000) + '1' + '}'.repeat(20000);
        assert.throws(() => decode(nested), ProtocolError);
        const escaped = 'a":\\b';
        assert.equal(decode(encode({ escaped })).escaped, escaped);
        for (const raw of ['{"id":0,"id":2}', '{"event":{"id":1,"i\\u0064":2}}',
                           'true', 'null', '42', '{}{}', '[]', '{"n":1e555}']) {
          assert.throws(() => decode(raw), ProtocolError);
        }
        """,
    )


def test_node_price_snap_and_exact_decimal_rendering(project):
    evaluate(
        project,
        """
        import { Grid } from './grid.mjs';
        import { decode } from './wire.mjs';
        const grid = new Grid('0.01', 12, 12);
        const ticks = price => grid.ticks(decode(JSON.stringify({price})).price);
        assert.equal(ticks(1.015), 101n);
        assert.equal(ticks(100.004), 10000n);
        assert.equal(ticks(-5), 0n);
        assert.equal(grid.price(9007199254740993n), '90071992547409.93');
        assert.equal(grid.price(100n), '1');
        assert.throws(() => grid.price(100), /bigint ticks/);
        assert.throws(() => grid.price(0n), /positive/);
        assert.throws(() => ticks(1e20), /safe tick/);
        assert.throws(() => ticks('1.5'), /JSON number/);
        const even = new Grid('2', 12, 12);
        assert.equal(even.ticks(5n), 2n);
        assert.equal(even.ticks(7n), 4n);
        for (const tick of ['0', '01', '4.00', '1e2', '-1', 0.1, '0.'+'0'.repeat(401)+'1']) {
          assert.throws(() => new Grid(tick, 1, 1), /tick_size/);
        }
        """,
    )


def test_lot_grid_uses_actual_decimal_tokens_and_rounds_only_reports(project):
    evaluate(
        project,
        """
        import { Grid } from './grid.mjs';
        import { decode } from './wire.mjs';
        const grid = new Grid('0.01', 6, 2);
        const lots = text => grid.lots(decode('{"q":' + text + '}').q);
        assert.equal(lots('9007199254740.993001'), 9007199254740993001n);
        assert.equal(lots('1.250000E-4'), 125n);
        assert.equal(lots('0e-9999999'), 0n);
        assert.equal(lots('-0.001'), 0n);
        assert.equal(lots('1E2'), 100000000n);
        assert.equal(grid.quantity(125000n), '0.12');
        assert.equal(grid.quantity(135000n), '0.14');
        assert.equal(grid.quantity(1000000n), '1');
        assert.throws(() => grid.quantity(5000n), /rounds to zero/);
        assert.throws(() => grid.quantity(1), /bigint/);
        for (const value of ['1e-999999', '1.00000000000000001', '0.00000001']) {
          assert.throws(() => lots(value), /does not fit/);
        }
        for (const precision of [19, -1, 0.2, true]) {
          assert.throws(() => new Grid('1', precision, 0), /places/);
        }
        """,
    )


def test_commands_keep_signed_owners_nanoseconds_and_omitted_replacements(project):
    evaluate(
        project,
        """
        import { Grid } from './grid.mjs';
        import { command } from './command.mjs';
        import { decode, encode } from './wire.mjs';
        const grid = new Grid('0.5', 2, 0);
        const id = 9007199254740993n;
        const at = { index: 7n, timestampNs: 1700000000000000999n };
        const invoke = event => command(decode(encode({
          symbol: 'T', order_id: id, timestamp_ns: at.timestampNs, ...event
        })), at.index, grid)(new Proxy({}, {get: (_, key) => (...args) => [key, ...args]}));
        const order = { op: 'new', owner: -id, side: 'BUY', price: 3.25, quantity: 0.03 };
        assert.deepEqual(invoke(order), ['submit', {
          id, side: 'BUY', owner: -id, ticks: 6n, lots: 3n
        }, at]);
        assert.deepEqual(invoke({op: 'cancel'}), ['cancel', id, at]);
        assert.deepEqual(invoke({op: 'clear'}), ['clear', at]);
        assert.deepEqual(invoke({op: 'reduce', quantity: 0.03}), ['reduce', id, 3n, at]);
        assert.deepEqual(invoke({op: 'replace', quantity: -1}), [
          'replace', {id, ticks: null, lots: 0n}, at
        ]);
        assert.deepEqual(invoke({op: 'replace', price: 0}), [
          'replace', {id, ticks: 0n, lots: null}, at
        ]);
        for (const bad of [{side: 0}, {symbol: ' '}, {quantity: '4'}, {timestamp_ns: -1},
                           {op: 'reduce', quantity: 0},
                           {op: 'replace', price: null, quantity: null},
                           {owner: false}, {order_id: 0}, {order_type: 'MARKET'}, {op: 'bad'}]) {
          assert.throws(() => invoke({...order, ...bad}));
        }
        """,
    )


def test_only_actual_decisions_become_observations_with_ordered_fills(project):
    evaluate(
        project,
        """
        import { applied, rejected } from './reply.mjs';
        import { Grid } from './grid.mjs';
        import { decision } from './observe.mjs';
        const grid = new Grid('0.05', 2, 2);
        const read = reply => decision('T', reply, grid);
        const fill = { buyId: 9n, sellId: 3n, ticks: 15n, lots: 40n };
        const {outcome, trades} = read(applied(fill, {...fill, buyId: 1n}));
        assert.deepEqual(outcome, {status: 'applied', message: null, reason: null});
        assert.deepEqual(trades[0], {symbol: 'T', buy_order_id: 9n, sell_order_id: 3n,
                                     price: '0.75', quantity: '0.4'});
        assert.equal(trades[1].buy_order_id, 1n);
        assert.equal(read(rejected('ORDER_NOT_ACTIVE')).outcome.reason, 'ORDER_NOT_ACTIVE');
        for (const reply of [null, undefined, {}, {status:'applied'}, rejected('other'),
                             {...rejected('INVALID_ORDER'), fills:[fill]},
                             {...applied(), reason: 'INVALID_ORDER'}, applied({...fill, ticks: 15}),
                             applied({...fill, buyId: 9}), applied({...fill, lots: -1n})]) {
          assert.throws(() => read(reply));
        }
        """,
    )


def test_node_digest_matches_host_for_unicode_priority_and_wide_ids(project):
    import json

    from tracebook.conformance.model import BookState

    result = evaluate(
        project,
        r"""
        import { Grid } from './grid.mjs';
        import { encode } from './wire.mjs';
        import { snapshot, state, summary } from './observe.mjs';
        const grid = new Grid('0.025', 3, 2);
        const bid = {id: 9007199254740993n, side: 'BUY', owner: -9007199254740993n,
                     lots: 135n, ticks: 41n};
        const first = snapshot('🚀', [bid, {...bid, id: 1n}, {...bid, id: 3n, side: 'SELL'}], grid);
        const view = state([first, snapshot('\ue000"\\', [bid], grid)]);
        console.log(encode({view, ...summary(view)}));
        for (const bad of [null, {}, [bid, bid], [{...bid, side:'bid'}], [{...bid, owner:-1}]]) {
          assert.throws(() => snapshot('TEST', bad, grid));
        }
        """,
    )
    reply = json.loads(result.stdout)
    state = BookState.from_dict(reply["view"])
    assert reply["state_hash"] == state.digest()
    assert reply["resting_order_count"] == state.order_count == 4
    book = state.books[-1]
    assert book.symbol == "🚀"
    assert [order.order_id for order in book.bids] == [9007199254740993, 1]
    assert book.bids[0].owner == -9007199254740993
    assert book.bids[0].price == "1.025"
    assert book.bids[0].remaining_quantity == "0.14"


def test_per_symbol_async_lifecycle_keeps_rejected_mutations_visible(project):
    evaluate(
        project,
        """
        import { Grid } from './grid.mjs';
        import { Session } from './session.mjs';
        import { applied, rejected } from './reply.mjs';
        const closed = [];
        class Probe {
          constructor(symbol) { this.symbol = symbol; }
          async cancel(id) {
            if (this.symbol === 'B') this.order = {id, side:'BUY', ticks:1n, lots:1n, owner:-1n};
            return rejected('ORDER_NOT_ACTIVE');
          }
          async snapshot() { return this.order ? [this.order] : []; }
          async clear() { return applied(); }
          async close() {
            closed.push(this.symbol);
            if (this.symbol === 'B') throw new Error('release failed');
          }
        }
        const session = new Session(Probe, new Grid('0.01', 0, 0));
        const cancel = {op: 'cancel', order_id: 1n};
        await session.apply({...cancel, symbol:'A'}, 1n);
        assert.deepEqual(await session.read(), {books: []});
        assert.deepEqual(closed, ['A']);
        const result = await session.apply({...cancel, symbol:'B'}, 2n);
        assert.equal(result.outcome.status, 'rejected');
        assert.equal(result.resting_order_count, 1);
        await session.apply({op:'clear', symbol:'A'}, 3n);
        assert.deepEqual((await session.read()).books.map(b => b.symbol), ['A', 'B']);
        await assert.rejects(session.close(), /release failed/);
        await session.close();
        assert.deepEqual(closed, ['A', 'B', 'A']);
        """,
    )


def test_node_framing_handles_split_utf8_and_bounded_requests(project):
    evaluate(
        project,
        r"""
        import { frames, write } from './wire.mjs';
        const stream = Buffer.from('{"s":"🚀"}\n\n{}\r\n{}');
        const chunks = [stream.subarray(0, 8), stream.subarray(8)];
        assert.deepEqual(await Array.fromAsync(frames(chunks)), ['{"s":"🚀"}', '', '{}\r', '{}']);
        await assert.rejects(Array.fromAsync(frames([Buffer.from([0xff, 10])])), /UTF-8/);
        const block = Buffer.alloc(1024 * 1024, 65);
        await assert.rejects(Array.fromAsync(frames(Array(17).fill(block))), /request exceeds/);
        await assert.rejects(write({s: 'x'.repeat(16 * 1024 * 1024)}), /response exceeds/);
        """,
    )


HELLO = '{"type":"hello","protocol":"tracebook.conformance","protocol_version":1}\n'


@pytest.mark.parametrize(
    ("stdin", "detail"),
    [
        ("", "before finish"),
        ('{"type":"hello"}\n', "protocol_version"),
        (HELLO.replace(":1}", ":1.0}"), "protocol_version"),
        (HELLO + '{"type":"event","index":true}', "event index"),
        (HELLO + '{"type":"event","index":2}', "event index"),
        (HELLO + '{"type":"snapshot","index":1}', "snapshot index"),
        (HELLO + '{"type":"finish","event_count":0.0}', "event_count"),
        (HELLO + '{"type":"finish","event_count":0,"event_count":0}', "duplicate"),
    ],
)
def test_invalid_requests_are_protocol_errors(project, stdin, detail):
    import json

    output = node(project, "adapter.mjs", stdin=stdin, status=2)
    reply = json.loads(output.stdout.splitlines()[-1])
    assert reply["code"] == "PROTOCOL_ERROR"
    assert detail in reply["message"]


def test_host_can_start_snapshot_and_close_empty_project(project):
    from tracebook.conformance.external import ExternalProcessAdapter
    from tracebook.conformance.model import ConformanceConfig

    adapter = ExternalProcessAdapter(["node", "adapter.mjs"], ConformanceConfig(), cwd=project)
    try:
        assert adapter.metadata.language == "JavaScript"
        assert adapter.snapshot().books == ()
    finally:
        adapter.close()


def test_host_receives_actionable_unbound_and_unsupported_errors(project):
    from tracebook.conformance.external import AdapterProtocolError, ExternalProcessAdapter
    from tracebook.conformance.model import ConformanceConfig
    from tracebook.scaffold.checks import cases

    command = ["node", "adapter.mjs"]
    for config in [ConformanceConfig("pro_rata"), ConformanceConfig(self_trade_policy=1)]:
        with pytest.raises(AdapterProtocolError, match="requires FIFO"):
            ExternalProcessAdapter(command, config, cwd=project)
    adapter = ExternalProcessAdapter(command, ConformanceConfig(), cwd=project)
    try:
        with pytest.raises(AdapterProtocolError, match="event 1 new TEST.*implement submit"):
            adapter.apply(cases()[0].events[0], 1)
    finally:
        adapter.close()


def test_safe_integer_helpers_prevent_number_based_engine_truncation(project):
    evaluate(
        project,
        """
        import { fromNumber, toNumber } from './integer.mjs';
        for (const n of [0, 1, -7, Number.MAX_SAFE_INTEGER, Number.MIN_SAFE_INTEGER]) {
          assert.equal(toNumber(fromNumber(n)), n);
        }
        for (const bad of [1.5, true, Infinity, NaN, 2 ** 53, '1', 11n]) {
          assert.throws(() => fromNumber(bad), /safe integer/);
        }
        for (const bad of [9007199254740993n, -9007199254740992n, null, '42', 42]) {
          assert.throws(() => toNumber(bad));
        }
        """,
    )


def test_typescript_strict_hooks_survive_recording_annotations(tmp_path):
    from tracebook.conformance.cli import main

    compiler = os.environ.get("TRACEBOOK_NODE_TSC")
    if not compiler:
        pytest.skip("set TRACEBOOK_NODE_TSC to the optional TypeScript compiler")
    project = tmp_path / "npm journal"
    recording = Path(__file__).parents[1] / "integrations/scaffold_node/recording"
    args = [
        "scaffold",
        "node",
        str(project),
        "--from-recording",
        str(recording / "commands.jsonl"),
        "--reviewed-map",
        str(recording / "reviewed.json"),
        "--expected",
        str(recording / "expected.jsonl"),
    ]
    assert main(args) == 0
    annotated = (project / "engine.mjs").read_text()
    assert annotated.count("// Review mapping.json variant indexes") == 3
    (project / "consumer.mts").write_text("""
        import type { Hooks, Limit } from './types.d.ts';
        import { Book } from './engine.mjs';
        import { applied } from './reply.mjs';
        const book: Hooks = new Book('TEST');
        const order: Limit = {id:1n, ticks:1n, lots:1n, owner:-1n, side:'SELL'};
        book.submit(order, {index:1n, timestampNs:null});
        applied({buyId:1n, sellId:2n, ticks:1n, lots:1n});
        // @ts-expect-error implicit floats are forbidden in fills
        applied({buyId:1, sellId:2, ticks:1, lots:1});
        // @ts-expect-error replacement requires explicit nulls
        book.replace({id:1n}, {index:1n,timestampNs:null});
        """)
    subprocess.run(
        [
            compiler,
            "--noEmit",
            "--allowJs",
            "--checkJs",
            "--strict",
            "--target",
            "ES2022",
            "--module",
            "NodeNext",
            "consumer.mts",
            "integer.mjs",
        ],
        cwd=project,
        timeout=30,
        check=True,
    )


def test_typescript_async_engine_roundtrips_bigints_and_reports_cleanup(project):
    from tracebook.conformance.external import AdapterProtocolError, ExternalProcessAdapter
    from tracebook.conformance.model import ConformanceConfig, PinnedCandidateIdentity
    from tracebook.events import MarketEvent

    (project / "engine.mjs").write_text("export * from './book.mts';\n")
    (project / "book.mts").write_text("""
        import type { At, Limit } from './types.d.ts';
        import { applied } from './reply.mjs';
        import { writeFile } from 'node:fs/promises';
        console.log('engine startup diagnostic');
        export const identity = {
          name: 'test', version: '1', language: 'TypeScript', revision: 'abc', snapshot_id: 'xyz'
        };
        export const lotPlaces = 6;
        export class Book {
          orders: Limit[] = [];
          async submit(order: Limit, at: At) {
            if (at.timestampNs !== 1700000000000000007n) throw new Error('timestamp changed');
            this.orders.push(order);
            return applied();
          }
          async snapshot() { return this.orders; }
          async close() { await writeFile('closed.txt', 'ok'); }
        }
        """)
    command = ["node", "adapter.mjs"]
    expected = PinnedCandidateIdentity("test", "abc", "xyz")
    adapter = ExternalProcessAdapter(
        command, ConformanceConfig(), cwd=project, expected_identity=expected
    )
    try:
        order_id = 9007199254740993
        order = MarketEvent.from_mapping(
            dict(
                op="new",
                symbol="ABC",
                side="SELL",
                order_id=order_id,
                owner=-order_id,
                timestamp_ns=1700000000000000007,
                price=25.05,
                quantity=0.000125,
            )
        )
        outcome = adapter.apply(order, 1)
        state = adapter.snapshot()
        assert outcome.state_hash == state.digest()
        ask = state.books[0].asks[0]
        assert (ask.order_id, ask.owner) == (order_id, -order_id)
        assert (ask.price, ask.remaining_quantity) == ("25.05", "0.000125")
    finally:
        adapter.close()
    assert (project / "closed.txt").read_text() == "ok"
    stale = PinnedCandidateIdentity("test", "abc", "old")
    with pytest.raises(AdapterProtocolError, match="snapshot_id"):
        ExternalProcessAdapter(command, ConformanceConfig(), cwd=project, expected_identity=stale)

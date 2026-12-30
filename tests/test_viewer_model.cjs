// node --test tests/test_viewer_model.cjs needs only Node.js.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const model = import("../viewer/replay.mjs");
const affected = () => structuredClone(require("../viewer/affected.json"));
const fixed = () => structuredClone(require("../viewer/fixed.json"));

test("reject inconsistent or lossy captures with a field path", async () => {
    const { validate } = await model;
    for (const [path, value] of [
        ["trace", "bad"],
        ["config.tick_size", "0.010"],
        ["compared", -1],
        ["failure.index", 3],
        ["frames.0.event.order_id", 9007199254740992],
        ["frames.0.event.owner", "1e45"],
        ["frames.0.event.side", {}],
        ["frames.0.reference.outcome.status", "maybe"],
        ["frames.0.candidate.state_hash", "unknown"],
        ["frames.1.candidate.resting_order_count", -1],
        ["frames.2.candidate.trades.0.price", "0"],
        ["frames.3.reference.trades.1.quantity", "1e20"],
    ]) {
        const data = affected();
        const keys = path.split(".");
        const last = keys.pop();
        keys.reduce((o, k) => o[k], data)[last] = value;
        assert.throws(
            () => validate(data),
            (e) => e.message.includes(last === "status" ? "outcome" : last),
            path,
        );
    }
});

test("empty traces and rejected orders preserve legitimate boundary values", async () => {
    const { validate } = await model;
    const data = fixed();
    validate({ ...data, compared: 0, total: 0, frames: [] });
    const frame = data.frames[0];
    frame.event.quantity = -1;
    frame.event.order_id = "9007199254740993";
    for (const o of [frame.reference, frame.candidate])
        o.outcome = {
            status: "rejected",
            reason: "NEGATIVE_QUANTITY",
            message: null,
        };
    validate(data);
});

test("only terminal differences can be reported and fill order counts duplicates", async () => {
    const { validate, alignFills, difference } = await model;
    const d = affected(),
        f = d.frames.at(-1);
    const [x, y] = f.reference.trades;
    f.reference.trades = [x, x, y];
    f.candidate.trades = [y, x, x];
    validate(d);
    assert.deepEqual(
        alignFills(f.reference.trades, f.candidate.trades).ranks,
        [1, 2, 0],
    );
    assert.equal(difference(f).path, d.failure.path);
    assert.throws(() => validate({ ...d, failure: null }), /event 4/);
    f.candidate.trades = [y, x, y];
    assert.throws(() => validate(d), /reordered/);
    f.reordered = false;
    validate(d);
    d.failure.path = "$.observation.trades";
    assert.throws(() => validate(d), /failure.path/);
    d.frames[1].candidate.resting_order_count++;
    assert.throws(() => validate(d), /event 2/);
});

test("allow terminal adapter and snapshot errors even when observations agree", async () => {
    const { validate } = await model;
    const d = fixed();
    d.failure = {
        category: "protocol",
        index: 4,
        operational: true,
        path: "$",
    };
    d.frames[0].candidate.outcome.message = "adapter-specific text";
    validate(d);
    d.frames.at(-1).candidate = null;
    validate(d);
    d.frames[0].candidate = null;
    assert.throws(() => validate(d), /candidate/);
    const mixed = affected();
    mixed.failure.operational = true;
    validate(mixed);
});

test("sum execution quantities exactly without mixing symbols or limiting precision", async () => {
    const { filledQuantity } = await model;
    const sum = (...values) =>
        filledQuantity(
            values.map((quantity) => ({ symbol: "X", quantity })),
            "X",
        );
    assert.equal(sum(), "0");
    assert.equal(sum("0.7", "0.29", "0.01"), "1");
    assert.equal(
        sum("9007199254740993", "0.000000000000000001", "0.1"),
        "9007199254740993.100000000000000001",
    );
    assert.equal(sum("0.01", "0.02", "100"), "100.03");
    const tiny = "0." + "0".repeat(397) + "1";
    assert.equal(sum(tiny, tiny), tiny.slice(0, -1) + "2");
    assert.equal(filledQuantity([{ symbol: "Y", quantity: "4" }], "X"), null);
});

const comparison = import("../viewer/compare.mjs");

test("pair only the same trace, matching settings, event data and recorded reference", async () => {
    const { compareCaptures } = await comparison;
    const a = affected(),
        b = fixed();
    b.config = Object.fromEntries(Object.entries(b.config).reverse());
    const pair = compareCaptures(a, b);
    assert.equal(pair.first.reference.index, 4);
    assert.equal(pair.first.diff.reference, "185199");
    assert.equal(pair.first.diff.candidate, "146075");
    assert.throws(
        () => compareCaptures(a, { ...b, trace: "sha256:" + "a".repeat(64) }),
        /trace hashes/,
    );
    assert.throws(
        () => compareCaptures({ ...a, total: 5 }, b),
        /number of input/,
    );
    assert.throws(
        () =>
            compareCaptures(a, {
                ...b,
                config: { ...b.config, tick_size: "0.01" },
            }),
        /tick_size/,
    );
    b.frames[2].event.timestamp_ns = "9223372036854775807";
    assert.throws(() => compareCaptures(a, b), /event 3 .*timestamp_ns/);
    b.frames[2].event.timestamp_ns = null;
    for (const peer of [b.frames[2].reference, b.frames[2].candidate])
        peer.trades[0].quantity = "14";
    assert.throws(
        () => compareCaptures(a, b),
        /reference observations at event 3/,
    );
});

test("join truncated windows on source indices and reject disjoint evidence", async () => {
    const { compareCaptures } = await comparison;
    const a = affected(),
        b = fixed();
    a.total = b.total = b.compared = 10;
    b.frames = [
        ...b.frames.slice(2),
        ...fixed().frames,
        ...fixed().frames.slice(0, 2),
    ];
    b.frames.forEach((f, i) => (f.reference.index = f.candidate.index = i + 3));
    const pair = compareCaptures(a, b);
    assert.equal(pair.rows.length, 10);
    assert.equal(pair.shared.length, 2);
    assert.equal(pair.first.reference.index, 4);
    a.total = b.total = b.compared = 12;
    b.frames.forEach((f, i) => (f.reference.index = f.candidate.index = i + 5));
    assert.throws(
        () => compareCaptures(a, b),
        /No shared events.*1–4 and 5–12/,
    );
    const empty = { ...b, frames: [], total: 0, compared: 0 };
    assert.deepEqual(compareCaptures(empty, empty).rows, []);
});

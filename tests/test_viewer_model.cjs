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

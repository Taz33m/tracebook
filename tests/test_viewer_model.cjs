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

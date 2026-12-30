// Keep decimal quantities and identifiers as strings throughout. Converting
// either to a JS number can collapse distinct executions into the same fill.
export class ReplayError extends Error {}
function requireField(valid, field) {
    if (!valid) throw new ReplayError("Invalid replay field · " + field);
}
const text = (x) => typeof x === "string" && x.trim().length > 0;
const count = (x) => Number.isSafeInteger(x) && x >= 0;
const integer = (x) => text(x) && /^(?:0|-?[1-9]\d*)$/.test(x);
const id = (x) => integer(x) && !/^[0-]/.test(x);
const decimal = (x) =>
    text(x) &&
    x.length <= 400 &&
    x !== "0" &&
    /^(?:0|[1-9]\d*)(?:\.\d*[1-9])?$/.test(x);
const digest = (x) => text(x) && /^[a-f0-9]{64}$/.test(x);

function validateInput(e, field) {
    requireField(
        ["new", "cancel", "reduce", "replace", "clear"].includes(e?.op),
        field + ".op",
    );
    requireField(text(e.symbol), field + ".symbol");
    requireField(
        e.op === "clear"
            ? e.order_id === null || integer(e.order_id)
            : id(e.order_id),
        field + ".order_id",
    );
    requireField(integer(e.owner), field + ".owner");
    requireField(
        e.timestamp_ns === null || e.timestamp_ns === "0" || id(e.timestamp_ns),
        field + ".timestamp_ns",
    );
    requireField(
        ["BUY", "SELL"].includes(e.side) || (e.op !== "new" && e.side === null),
        field + ".side",
    );
    requireField(
        ["LIMIT", "MARKET", "IOC", "FOK"].includes(e.order_type),
        field + ".order_type",
    );
    // Non-positive inputs can legitimately be present in a rejected event.
    for (const key of ["price", "quantity"])
        requireField(
            Number.isFinite(e[key]) || (e.op !== "new" && e[key] === null),
            field + "." + key,
        );
    if (e.op === "reduce") requireField(e.quantity > 0, field + ".quantity");
    if (e.op === "replace")
        requireField(e.price !== null || e.quantity !== null, field);
}

function validateObservation(o, index, field) {
    requireField(o?.index === index, field + ".index");
    requireField(count(o.resting_order_count), field + ".resting_order_count");
    requireField(digest(o.state_hash), field + ".state_hash");
    const result = o.outcome;
    requireField(
        (result?.status === "applied" && result.reason === null) ||
            (result?.status === "rejected" &&
                text(result.reason) &&
                /^[A-Z][A-Z0-9_]*$/.test(result.reason)),
        field + ".outcome",
    );
    requireField(
        result.message === null || typeof result.message === "string",
        field + ".outcome.message",
    );
    requireField(Array.isArray(o.trades), field + ".trades");
    o.trades.forEach((t, i) => {
        const path = field + ".trades[" + i + "]";
        requireField(
            typeof t?.symbol === "string" && t.symbol.length > 0,
            path + ".symbol",
        );
        for (const key of ["buy_order_id", "sell_order_id"])
            requireField(id(t[key]), path + "." + key);
        for (const key of ["price", "quantity"])
            requireField(decimal(t[key]), path + "." + key);
    });
}

export function validate(d) {
    if (d?.format !== "tracebook.replay.v1")
        throw new ReplayError(
            "Choose a Tracebook v1 JSON file generated with --replay-output.",
        );
    requireField(
        text(d.trace) && /^sha256:[a-f0-9]{64}$/.test(d.trace),
        "trace",
    );
    for (const key of ["name", "version", "language"])
        requireField(text(d.engine?.[key]), "engine." + key);
    for (const key of ["revision", "snapshot_id"])
        requireField(
            d.engine[key] == null || text(d.engine[key]),
            "engine." + key,
        );
    const config = d.config;
    requireField(
        ["fifo", "pro_rata"].includes(config?.matching_algorithm),
        "config.matching_algorithm",
    );
    requireField(decimal(config.tick_size), "config.tick_size");
    requireField(
        count(config.quantity_decimal_places) &&
            config.quantity_decimal_places <= 18,
        "config.quantity_decimal_places",
    );
    requireField(
        ["NONE", "CANCEL_RESTING", "CANCEL_INCOMING"].includes(
            config.self_trade_policy,
        ),
        "config.self_trade_policy",
    );
    requireField(count(d.total), "total");
    requireField(
        count(d.compared) &&
            d.compared <= d.total &&
            (d.failure !== null || d.total === d.compared),
        "compared",
    );
    requireField(
        Array.isArray(d.frames) && d.frames.length === Math.min(8, d.compared),
        "frames",
    );
    if (d.failure !== null) {
        const f = d.failure;
        requireField(f?.index === d.compared, "failure.index");
        requireField(text(f.path) && f.path.startsWith("$"), "failure.path");
        requireField(
            ["outcome", "trades", "book_state", "protocol"].includes(
                f.category,
            ),
            "failure.category",
        );
        requireField(
            typeof f.operational === "boolean" &&
                (f.category !== "protocol" || f.operational),
            "failure.operational",
        );
    }
    d.frames.forEach((frame, i) => {
        const path = "frames[" + i + "]";
        const index = d.compared - d.frames.length + i + 1;
        validateInput(frame?.event, path + ".event");
        validateObservation(frame.reference, index, path + ".reference");
        if (frame.candidate === null)
            requireField(
                d.failure?.category === "protocol" && index === d.compared,
                path + ".candidate",
            );
        else validateObservation(frame.candidate, index, path + ".candidate");
        requireField(typeof frame.reordered === "boolean", path + ".reordered");
    });
}

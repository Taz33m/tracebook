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

export function alignFills(a, b) {
    const match = (t) =>
        JSON.stringify([
            t.symbol,
            t.buy_order_id,
            t.sell_order_id,
            t.price,
            t.quantity,
        ]);
    // Match each occurrence exactly once. Equal executions can repeat.
    const positions = new Map();
    for (let j = b.length - 1; j >= 0; j--) {
        const key = match(b[j]);
        if (!positions.has(key)) positions.set(key, []);
        positions.get(key).push(j);
    }
    const ranks = a.map((t) => positions.get(match(t))?.pop());
    const paired = a.length === b.length && ranks.every((j) => j !== undefined);
    return { ranks, paired, moved: paired && ranks.some((k, j) => k !== j) };
}

// The comparator checks the outcome (excluding explanatory messages), then
// ordered fills in sorted field order, then resting counts and digests.
export function difference({ reference: r, candidate: c }) {
    if (!c) return null;
    for (const key of ["reason", "status"])
        if (r.outcome[key] !== c.outcome[key])
            return {
                category: "outcome",
                path: "$.observation.outcome." + key,
                key,
                reference: r.outcome[key],
                candidate: c.outcome[key],
            };
    const common = Math.min(r.trades.length, c.trades.length);
    for (let i = 0; i < common; i++) {
        for (const key of [
            "buy_order_id",
            "price",
            "quantity",
            "sell_order_id",
            "symbol",
        ])
            if (r.trades[i][key] !== c.trades[i][key])
                return {
                    category: "trades",
                    path: "$.observation.trades[" + i + "]." + key,
                    key,
                    fill: i,
                    reference: r.trades[i][key],
                    candidate: c.trades[i][key],
                };
    }
    if (r.trades.length !== c.trades.length)
        return {
            category: "trades",
            path: "$.observation.trades",
            key: "fill_count",
            fill: common,
            reference: r.trades.length,
            candidate: c.trades.length,
        };
    for (const key of ["resting_order_count", "state_hash"])
        if (r[key] !== c[key])
            return {
                category: "book_state",
                path: "$.observation." + key,
                key,
                reference: r[key],
                candidate: c[key],
            };
    return null;
}

function checkEvidence(frame, failure, path) {
    const { reference: r, candidate: c } = frame;
    const diff = difference(frame);
    const moved = c && alignFills(r.trades, c.trades).moved;
    requireField(frame.reordered === Boolean(moved), path + ".reordered");
    if (!failure) {
        if (diff)
            throw new ReplayError(
                "Unexpected difference at event " + r.index + " · " + diff.path,
            );
        return;
    }
    // State comparisons can be localized against a final snapshot, which is
    // absent from the window. A close error can follow a semantic mismatch.
    if (
        ["trades", "outcome"].includes(failure.category) ||
        ["trades", "outcome"].includes(diff?.category)
    ) {
        requireField(failure.category === diff?.category, "failure.category");
        requireField(failure.path === diff.path, "failure.path");
    }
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
        requireField(
            f?.index === d.compared && (d.compared > 0 || d.total === 0),
            "failure.index",
        );
        if (d.compared === 0)
            requireField(
                ["protocol", "book_state"].includes(f.category),
                "failure.category",
            );
        if ("values" in f)
            requireField(
                f.category === "book_state" &&
                    Array.isArray(f.values) &&
                    f.values.length === 2 &&
                    f.values.every((x) => typeof x === "string"),
                "failure.values",
            );
        if ("kind" in f)
            requireField(
                f.category === "protocol" && text(f.kind),
                "failure.kind",
            );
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
        checkEvidence(frame, index === d.compared ? d.failure : null, path);
    });
}

// Protocol decimals can contain hundreds of digits, so compare and add them
// as integers at a common decimal scale.
export function scaled(quantities) {
    const parts = quantities.map((q) => q.split("."));
    const places = Math.max(0, ...parts.map(([, f = ""]) => f.length));
    return {
        places,
        units: parts.map(([whole, f = ""]) =>
            BigInt(whole + f.padEnd(places, "0")),
        ),
    };
}

// Sum only comparable executions.
export function filledQuantity(trades, symbol) {
    if (trades.some((trade) => trade.symbol !== symbol)) return null;
    const { places, units: all } = scaled(trades.map((t) => t.quantity));
    const units = all.reduce((sum, n) => sum + n, 0n);
    if (!places) return units.toString();
    const digits = units.toString().padStart(places + 1, "0");
    const fraction = digits.slice(-places).replace(/0+$/, "");
    return digits.slice(0, -places) + (fraction ? "." + fraction : "");
}

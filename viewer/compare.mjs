import { difference, ReplayError, validate } from "./replay.mjs";

// Both v1 configuration and normalized input records contain scalar fields.
// A different JSON property order is immaterial.
function changedField(a, b) {
    return [...new Set([...Object.keys(a), ...Object.keys(b)])].find(
        (key) =>
            !Object.hasOwn(a, key) ||
            !Object.hasOwn(b, key) ||
            a[key] !== b[key],
    );
}

export function range(run) {
    if (!run.frames.length) return "none";
    return run.frames[0].reference.index + "–" + run.compared;
}

export function compareCaptures(a, b) {
    validate(a);
    validate(b);
    if (a.trace !== b.trace)
        throw new ReplayError(
            "Different trace hashes. Choose two captures of the same input.",
        );
    if (a.total !== b.total)
        throw new ReplayError(
            "The captures disagree on the number of input events.",
        );
    const field = changedField(a.config, b.config);
    if (field !== undefined)
        throw new ReplayError("Different matching settings · " + field);

    const frames = new Map();
    for (const [side, run] of [a, b].entries()) {
        for (const frame of run.frames) {
            const { event, reference } = frame;
            const index = reference.index;
            if (!frames.has(index))
                frames.set(index, { event, reference, sides: [null, null] });
            const row = frames.get(index);
            const key = changedField(row.event, event);
            if (key !== undefined)
                throw new ReplayError(
                    "Different input at event " + index + " · " + key,
                );
            if (
                side === 1 &&
                row.sides[0] &&
                (difference({
                    reference: row.reference,
                    candidate: reference,
                }) ||
                    row.reference.outcome.message !== reference.outcome.message)
            )
                throw new ReplayError(
                    "Different reference observations at event " + index + ".",
                );
            row.sides[side] = frame;
        }
    }
    const rows = [...frames.values()].sort(
        (x, y) => x.reference.index - y.reference.index,
    );
    const shared = rows.filter((row) => row.sides.every(Boolean));
    if (rows.length && !shared.length)
        throw new ReplayError(
            "No shared events. Captured ranges are " +
                range(a) +
                " and " +
                range(b) +
                ".",
        );
    for (const row of shared) {
        const [left, right] = row.sides;
        if (left.candidate && right.candidate)
            row.diff = difference({
                reference: left.candidate,
                candidate: right.candidate,
            });
    }
    return { rows, shared, first: shared.find((row) => row.diff) };
}

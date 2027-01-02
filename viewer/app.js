import { compareCaptures, range } from "./compare.mjs";
import {
    ReplayError,
    validate,
    alignFills,
    difference,
    filledQuantity,
    scaled,
} from "./replay.mjs";

const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (cls) n.className = cls;
    return n;
};

let data, mode, index, comparison, timeline, single, identity, drawn;
const fmt = (n) => String(n).padStart(2, "0");
// Lifecycle messages also carry a default LIMIT type. Only a new order
// uses that type, and a market order's zero price is a placeholder.
function describe(e) {
    const { op, symbol, order_id, side, quantity, order_type, price } = e;
    const id = "#" + order_id;
    const at = price === null ? "" : " @ " + price;
    switch (op) {
        case "new":
            return [
                side + " " + quantity + " " + symbol,
                id + (order_type === "MARKET" ? "" : at),
                order_type + " · " + side + " " + quantity,
            ];
        case "clear":
            return ["Clear " + symbol, "All orders", "Clear " + symbol];
        case "cancel":
            return ["Cancel " + symbol, id, "Cancel " + id];
        case "reduce":
            return [
                "Reduce " + symbol,
                id + " by " + quantity,
                "Reduce " + id + " by " + quantity,
            ];
        case "replace": {
            const change = (quantity === null ? "" : " to " + quantity) + at;
            return ["Replace " + symbol, id + change, "Replace " + id + change];
        }
    }
}

function openPair(files) {
    const [a, b] = files;
    const pair = { ...compareCaptures(a.run, b.run), files, pane: 2 };
    const target = pair.first ?? pair.shared.at(-1);
    load(a.run, null, a.name, pair, pair.rows.indexOf(target));
}
$("shared").onchange = () => {
    const row = timeline[index];
    comparison.filtered = $("shared").checked;
    const rows = comparison.filtered ? comparison.shared : comparison.rows;
    const position = rows.indexOf(row);
    const target =
        position >= 0
            ? position
            : row.reference.index < rows[0].reference.index
              ? 0
              : rows.length - 1;
    load(data, null, null, comparison, target);
};

function chooseSide(side) {
    ++selection;
    const file = comparison.files[side] ?? comparison.files[0];
    comparison.pane = side;
    load(file.run, null, file.name, comparison, index);
}
$("both").onclick = () => chooseSide(2);
$("left").onclick = () => chooseSide(0);
$("right").onclick = () => chooseSide(1);

$("swap").onclick = () => {
    ++selection;
    const files = comparison.files.slice().reverse();
    const pair = {
        ...comparison,
        files,
        ...compareCaptures(files[0].run, files[1].run),
    };
    if (pair.pane !== 2) pair.pane = 1 - pair.pane;
    const file = pair.files[pair.pane] ?? files[0];
    load(file.run, null, file.name, pair, index);
};
function openOnly(side) {
    ++selection;
    const { run, name, example } = comparison.files[side];
    // Use the nearest captured event when the other file has a longer tail.
    const current = timeline[index]?.reference.index;
    const target = run.frames.length
        ? Math.max(
              0,
              Math.min(
                  run.frames.length - 1,
                  current - run.frames[0].reference.index,
              ),
          )
        : -1;
    load(run, example ?? null, name, null, target);
    $(example || "add").focus({ preventScroll: true });
}
$("only-a").onclick = () => openOnly(0);
$("only-b").onclick = () => openOnly(1);

function showMetadata(run, pair) {
    const { config } = run;
    $("metadata").hidden = false;
    $("settings").textContent =
        config.matching_algorithm.toUpperCase() +
        " · " +
        config.self_trade_policy;
    $("identity").replaceChildren();
    function field(name, value) {
        if (value != null)
            $("identity").append(el("dt", name), el("dd", value));
    }
    field("Trace", run.trace);
    field("Tick size", config.tick_size);
    field("Quantity decimals", config.quantity_decimal_places);
    field("Self-trade policy", config.self_trade_policy);
    const engines = pair
        ? pair.files.map((file) => file.run.engine)
        : [run.engine];
    engines.forEach((engine, i) => {
        const label = pair ? (i ? "B" : "A") : "Candidate";
        field(label + " engine", engine.name + " · " + engine.language);
        field(label + " version", engine.version);
        field(label + " revision", engine.revision);
        field(label + " snapshot", engine.snapshot_id);
    });
}

function displayRuns(pair) {
    $("runs").replaceChildren();
    for (const [side, { run, name, example }] of pair.files.entries()) {
        const { failure, engine } = run;
        const card = el("div", null, "run");
        const heading = el("div", null, "run-heading");
        const verdict = failure?.operational
            ? "Adapter error"
            : failure
              ? "Differs"
              : "Conformant";
        const at = !failure
            ? ""
            : failure.index === 0
              ? " · Empty trace"
              : " · Event " + failure.index;
        heading.append(
            el("strong", (side ? "B" : "A") + " · " + name),
            el("span", verdict + at, failure ? "failed" : "passed"),
        );
        const id = engine.revision || engine.version;
        const version = /^[a-f0-9]{40,64}$/i.test(id) ? id.slice(0, 10) : id;
        const engineLabel = el(
            "div",
            example
                ? "orderbook-rs · " + version.split("@")[0]
                : engine.name + " · " + version,
        );
        engineLabel.title = engine.name + " · " + id;
        card.append(
            heading,
            engineLabel,
            el(
                "small",
                "Captured " +
                    range(run) +
                    " · " +
                    run.compared +
                    " / " +
                    run.total +
                    (run.frames.at(-1)?.candidate === null
                        ? " attempted"
                        : " checked"),
            ),
        );
        if (failure) {
            const terminal = run.frames.at(-1);
            const observed = terminal && difference(terminal);
            const values =
                failure.values ??
                (observed?.path === failure.path
                    ? [observed.reference, observed.candidate]
                    : null);
            const diagnosis = el("div", null, "diagnosis");
            diagnosis.append(
                el(
                    "code",
                    example && observed?.fill !== undefined
                        ? "Fill " +
                              (observed.fill + 1) +
                              " · " +
                              observed.key.replaceAll("_", " ")
                        : failure.path,
                ),
            );
            if (values)
                diagnosis.append(
                    el(
                        "span",
                        "Reference " +
                            (values[0] ?? "none") +
                            " · " +
                            (side ? "B " : "A ") +
                            (values[1] ?? "none"),
                    ),
                );
            else if (failure.category === "protocol")
                diagnosis.append(el("span", failureNote(failure, terminal)));
            if (failure.operational && failure.category !== "protocol")
                diagnosis.append(el("span", "Candidate shutdown also failed."));
            card.append(diagnosis);
        }
        $("runs").append(card);
    }
}

// Set the second half of an example headline in the color of its outcome.
function emphasize(heading, cls) {
    const [, start, end] = heading.textContent.match(/^(.*?[.,] )(.*)$/);
    heading.replaceChildren(start, el("em", end, cls));
}

// Give each resting order one color for the whole replay. The reference
// decides who was first, so a color never changes sides with the builds.
function identify(rows) {
    const colors = new Map();
    const other = { green: "orange", orange: "green" };
    for (const { event, reference } of rows) {
        const trades = reference?.trades ?? [];
        if (trades.length !== 2) continue;
        const ids = trades.map((t) => maker(event, t));
        if (ids.includes(null) || ids[0] === ids[1]) continue;
        const [a, b] = ids.map((id) => colors.get(id));
        colors.set(ids[0], a ?? other[b] ?? "green");
        if (!b) colors.set(ids[1], other[colors.get(ids[0])]);
    }
    return colors;
}
function maker(e, t) {
    if (e.side === "SELL" && e.order_id === t.sell_order_id)
        return t.buy_order_id;
    if (e.side === "BUY" && e.order_id === t.buy_order_id)
        return t.sell_order_id;
    return null;
}

function load(d, key, filename, pair = null, target) {
    comparison = pair;
    single = !pair && !key ? { run: d, name: filename } : null;
    $("add").hidden = !single;
    timeline = pair?.filtered ? pair.shared : (pair?.rows ?? d.frames);
    $("filter").hidden = !pair || pair.shared.length === pair.rows.length;
    $("shared").checked = Boolean(pair?.filtered);
    $("comparison").hidden = !pair;
    $("intro").hidden = Boolean(pair);
    showMetadata(d, pair);
    $("runs").replaceChildren();
    const previous = mode;
    data = d;
    mode = key;
    $("error").textContent = "";
    $("case").textContent = key ? "Orderbook-rs / #88" : "Local replay";
    const examplePair = Boolean(pair?.files[0].example);
    $("example-pair").setAttribute("aria-pressed", String(examplePair));
    $("modes").classList.toggle("external", !examplePair && !key);
    for (const k of ["fixed", "affected"])
        $(k).setAttribute("aria-pressed", String(key === k));
    $("title").textContent = key
        ? d.failure
            ? "Same fills. Wrong order."
            : "First in, first filled."
        : d.failure
          ? d.failure.operational
              ? "Adapter error"
              : d.compared
                ? "Difference at event " + d.failure.index
                : "Final state differs."
          : "Reported conformant.";
    $("intro").textContent = key
        ? "Two buyers bid at the same price. A seller takes 13 units from the first bid, leaving 55 at the front of the queue. Which buyer fills first on the next sell?"
        : d.engine.name +
          " · " +
          d.engine.version +
          " · " +
          (d.failure?.path ?? "Conformant");
    if (key) emphasize($("title"), d.failure ? "differs" : "agrees");
    $("reduced").hidden = !key;
    const attempted = d.frames.at(-1)?.candidate === null;
    $("count").textContent =
        d.compared + " / " + d.total + (attempted ? " attempted" : " checked");
    $("source").textContent = key
        ? "Captured with orderbook-rs " +
          d.engine.version +
          " · Flash regression"
        : filename + " · Local file · No upload";
    $("window").textContent =
        d.compared > d.frames.length
            ? "Events " + d.frames[0].reference.index + "–" + d.compared
            : "Input events";
    $("jump").textContent = d.failure
        ? "Return to " +
          (d.failure.operational ? "failure" : "difference") +
          " · Event " +
          d.compared +
          " →"
        : "Last event · " + d.compared + " →";
    if (pair) {
        $("case").textContent = examplePair
            ? "Orderbook-rs / #88"
            : "Local comparison";
        $("both").setAttribute("aria-pressed", String(pair.pane === 2));
        $("title").textContent = pair.first
            ? "Builds differ at event " + pair.first.reference.index
            : !d.total
              ? "Empty trace."
              : pair.files.every((file) => !file.run.failure)
                ? "Both builds conform."
                : "Replay comparison";
        displayRuns(pair);
        $("left").setAttribute("aria-pressed", String(pair.pane === 0));
        $("right").setAttribute("aria-pressed", String(pair.pane === 1));
        $("window").textContent = pair.filtered
            ? "Filtered events"
            : "Input events";
        if (pair.first)
            $("jump").textContent =
                "First build difference · Event " +
                pair.first.reference.index +
                " →";
        $("count").textContent = pair.shared.length + " shared";
        $("source").textContent =
            "A · " +
            pair.files[0].name +
            " / B · " +
            pair.files[1].name +
            (examplePair ? " · Flash regression" : " · No upload");
    }
    identity = identify(timeline);
    $("events").replaceChildren();
    timeline.forEach(({ event: e, reference: r }, i) => {
        const b = el("button");
        const [action, parameters] = describe(e);
        const label = el("span");
        if (e.op === "new") {
            label.className = "order";
            label.append(
                el("span", e.side, "side"),
                " ",
                el("span", String(e.quantity), "size"),
                " ",
                el("span", e.symbol, "symbol"),
            );
        } else label.append(action);
        label.append(el("small", parameters));
        if (identity.has(e.order_id)) b.classList.add(identity.get(e.order_id));
        b.append(el("b", fmt(r.index)), label);
        if (pair && timeline[i].sides.includes(null)) {
            const side = timeline[i].sides[0] ? "A" : "B";
            b.append(el("span", side + " only", "coverage"));
        }
        if (pair?.first === timeline[i])
            b.append(el("span", "Diff", "coverage drift"));
        b.onclick = () => show(i);
        $("events").append(b);
    });
    show(
        target ?? (key && index >= 0 && previous ? index : timeline.length - 1),
    );
}

function cell(t, e, rank, cls, colors) {
    if (!t) return el("div", "—", "row empty");
    const incomingSell = e.side === "SELL" && e.order_id === t.sell_order_id;
    const incomingBuy = e.side === "BUY" && e.order_id === t.buy_order_id;
    const box = el(
        "div",
        null,
        "row " + (colors.get(maker(e, t)) ?? cls),
    );
    const label = el("div");
    label.append(
        el(
            "small",
            "Fill " +
                rank +
                " · " +
                (incomingSell ? "Buy" : incomingBuy ? "Sell" : "Buy / sell"),
        ),
        el(
            "strong",
            incomingSell
                ? "#" + t.buy_order_id
                : incomingBuy
                  ? "#" + t.sell_order_id
                  : t.buy_order_id + " / " + t.sell_order_id,
        ),
    );
    if (t.symbol !== e.symbol) label.append(el("small", t.symbol));
    const amount = el("span", null, "amount");
    amount.style.setProperty("--digits", t.quantity.length);
    amount.append(el("b", t.quantity), " @ " + t.price);
    box.append(label, amount);
    return box;
}
function failureNote(failure, frame) {
    if (failure.category === "protocol") {
        if (frame && !frame.candidate) return "Candidate observation missing.";
        if (failure.kind === "adapter_close_error")
            return "Candidate shutdown failed after comparison.";
        if (failure.kind === "invalid_state_hash")
            return "Candidate state hash disagrees with its snapshot.";
        if (failure.kind === "invalid_order_count")
            return "Candidate resting count disagrees with its snapshot.";
        return failure.path === "$.state"
            ? "Candidate snapshot unavailable."
            : "Adapter failure · " + failure.path;
    }
    const suffix = failure.operational
        ? " Candidate shutdown also failed."
        : "";
    if (failure.values)
        return (
            "Snapshot difference · Reference " +
            failure.values[0] +
            " · Candidate " +
            failure.values[1] +
            suffix
        );
    const diff = frame && difference(frame);
    if (!diff) return "Final state differs at " + failure.path + suffix;
    const field = diff.key.replaceAll("_", " ");
    const fill =
        diff.fill !== undefined && diff.key !== "fill_count"
            ? "Fill " + (diff.fill + 1) + " · "
            : "";
    const order = frame.reordered ? "Same fills in a different sequence. " : "";
    return (
        order +
        fill +
        field +
        " · Reference " +
        (diff.reference ?? "none") +
        " · Candidate " +
        (diff.candidate ?? "none") +
        suffix
    );
}

function columns() {
    if (!comparison) return ["Reference", "Candidate"];
    return comparison.pane === 2
        ? ["Build A", "Build B"]
        : ["Reference", comparison.pane ? "Build B" : "Build A"];
}
// Filtering must not remove a captured prior state. Use the unfiltered
// sequence for both the summary cards and the full digest table.
function prior() {
    return comparison
        ? comparison.rows[comparison.rows.indexOf(timeline[index]) - 1]
        : timeline[index - 1];
}
function showState(frame) {
    $("state").hidden = !frame;
    $("digests").replaceChildren();
    if (!frame) return;
    const previous = prior();
    const engines = [["Reference", previous?.reference, frame.reference]];
    if (comparison) {
        for (const side of [0, 1]) {
            engines.push([
                side ? "Build B" : "Build A",
                previous?.sides[side]?.candidate,
                frame.sides[side]?.candidate,
            ]);
        }
    } else engines.push(["Candidate", previous?.candidate, frame.candidate]);
    const complete = engines.every(([, , obs]) => obs);
    const same = engines.every(
        ([, , obs]) => obs?.state_hash === frame.reference.state_hash,
    );
    $("agreement").textContent = !complete
        ? "Observation unavailable"
        : same
          ? "Hashes match"
          : "Hashes differ";
    const eventIndex = frame.reference.index;
    $("before").textContent = "Before event " + eventIndex;
    $("after").textContent = "After event " + eventIndex;
    for (const [name, before, after] of engines) {
        const row = el("tr");
        const heading = el("th", name);
        heading.scope = "row";
        row.append(heading);
        for (const observation of [before, after]) {
            const td = el("td");
            if (observation) {
                const n = observation.resting_order_count;
                td.append(
                    el(
                        "strong",
                        n + (n === 1 ? " resting order" : " resting orders"),
                    ),
                    el("code", observation.state_hash),
                );
            } else td.textContent = "Not captured";
            row.append(td);
        }
        $("digests").append(row);
    }
}

// One strand for each unit traded, up to 80. Larger or fractional fills keep
// their proportions. The eye can then weigh both fills before reading them.
function strands(e, a, moved, colors) {
    const { places, units } = scaled(a.map((t) => t.quantity));
    const total = units[0] + units[1];
    const exact = !places && total <= 80n;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 100 100");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("aria-hidden", "true");
    units.forEach((quantity, k) => {
        const n = exact
            ? Number(quantity)
            : Math.max(1, Number((quantity * 160n + total) / (total * 2n)));
        const color = colors.get(maker(e, a[k]));
        for (let i = 0; i < n; i++) {
            const y = (slot) => slot * 53.5 + 3.5 + ((i + 0.5) / n) * 39.5;
            const from = y(k);
            const to = y(moved ? 1 - k : k);
            const p = document.createElementNS(svg.namespaceURI, "path");
            p.setAttribute("class", color ?? (k ? "orange" : "green"));
            p.setAttribute("d", curve(from, to));
            p.dataset.other = curve(from, y(moved ? k : 1 - k));
            svg.append(p);
        }
    });
    return svg;
}
const curve = (from, to) =>
    "M0 " + from + "C48 " + from + " 52 " + to + " 100 " + to;

// Opening a fill draws its strands. Switching builds at the same event moves
// the candidate's fills to their new places. The DOM is already final.
function animateFills(rows, moved) {
    const key = timeline[index].reference.index + "/" + comparison?.pane;
    const previous = drawn;
    drawn = { key, moved };
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const svg = rows.querySelector("svg");
    if (previous?.key !== key) {
        svg.animate(
            { clipPath: ["inset(0 100% 0 0)", "inset(0 0 0 0)"] },
            { duration: 700, easing: "cubic-bezier(.6,0,.2,1)" },
        );
        return;
    }
    if (previous.moved === moved) return;
    const timing = {
        duration: 760,
        easing: "cubic-bezier(.7,0,.2,1)",
        fill: "backwards",
    };
    const paths = [...svg.children];
    paths.forEach((p, i) =>
        p.animate(
            {
                d: [p.dataset.other, p.getAttribute("d")].map(
                    (d) => 'path("' + d + '")',
                ),
            },
            { ...timing, delay: (i / paths.length) * 160 },
        ),
    );
    const cells = [...rows.querySelectorAll(".pair > .row:last-child")];
    cells.forEach((box, i) => {
        const distance = cells[1 - i].offsetTop - box.offsetTop;
        box.animate(
            {
                transform: [
                    "translateY(" + distance + "px)",
                    "translateY(0)",
                ],
            },
            { ...timing, delay: 80 },
        );
    });
}

// The summary an engine usually reports, then the evidence it leaves out.
function showChecks(frame) {
    const list = $("checks");
    list.replaceChildren();
    const r = frame?.reference,
        c = frame?.candidate;
    list.hidden = !r || !c;
    if (list.hidden) return;
    const check = (name, same, value, verdict) => {
        const item = el("div", null, same ? "agrees" : "differs");
        if (same === null) item.className = "unknown";
        item.append(
            el("dt", name),
            el("dd", verdict ?? (same ? "Match" : "Differs")),
            el("dd", value, "value"),
        );
        list.append(item);
    };
    const pair = (a, b) => (a === b ? a : a + " ≠ " + b);
    const diff = difference(frame);
    if (r.outcome.reason || c.outcome.reason)
        check(
            "Outcome",
            r.outcome.reason === c.outcome.reason,
            pair(
                ...[r, c].map((o) => o.outcome.reason ?? "Applied"),
            ),
        );
    const units = [r, c].map((o) => filledQuantity(o.trades, frame.event.symbol));
    // Fills in several symbols have no single total, so there is no verdict.
    const totals = !units.includes(null);
    check(
        "Units traded",
        totals ? units[0] === units[1] : null,
        pair(...units.map((u) => u ?? "mixed symbols")),
        totals ? null : "Not compared",
    );
    check(
        "Resting orders",
        r.resting_order_count === c.resting_order_count,
        pair(String(r.resting_order_count), String(c.resting_order_count)),
    );
    check(
        "Book state",
        r.state_hash === c.state_hash,
        pair(r.state_hash.slice(0, 8), c.state_hash.slice(0, 8)),
    );
    const { paired, moved } = alignFills(r.trades, c.trades);
    const same = paired && !moved;
    const first = diff?.fill;
    check(
        "Fill order",
        same,
        !r.trades.length && !c.trades.length
            ? "No fills"
            : same
              ? r.trades.length + (r.trades.length === 1 ? " fill" : " fills")
              : paired
                ? "Same fills, moved"
                : "Different fills",
        same
            ? null
            : "Differs" +
                  (first === undefined ? "" : " at fill " + (first + 1)),
    );
    // A final snapshot can expose a difference that no frame recorded.
    if (!comparison && !diff && data.failure?.index === r.index)
        check("Final check", false, data.failure.path);
}

function renderFills(chart, frame) {
    const { reference: r, candidate: c, event: e } = frame;
    const a = r?.trades ?? [],
        b = c?.trades ?? [],
        n = Math.max(a.length, b.length);
    const rows = el("div", null, "fills");
    chart.append(rows);
    const { ranks, paired, moved } = alignFills(a, b);
    const linked = paired && n === 2;
    // Orders that first met other partners can share a color. Rank decides here.
    const met = a.map((t) => identity.get(maker(e, t)));
    const colors = linked && met[0] === met[1] ? new Map() : identity;
    const pageSize = 24;
    const first = r ? difference(frame)?.fill : undefined;
    const controls = el("div", null, "fill-nav");
    const range = el("span");
    range.setAttribute("aria-live", "polite");
    const prev = el("button", "←");
    prev.setAttribute("aria-label", "Previous fills");
    const next = el("button", "→");
    next.setAttribute("aria-label", "Next fills");
    const jump = el("button", "First difference");
    if (n > pageSize) {
        controls.append(range, prev, next);
        if (first !== undefined) controls.append(jump);
    }
    let aligned = false;
    const align = el("button", "Align matching fills");
    if (moved && !linked) {
        align.setAttribute("aria-pressed", "false");
        controls.append(align);
    }
    if (controls.childElementCount) rows.before(controls);
    function renderPage(target) {
        const start = Math.floor(target / pageSize) * pageSize;
        const end = Math.min(n, start + pageSize);
        range.textContent = "Fills " + (start + 1) + "–" + end + " of " + n;
        prev.disabled = start === 0;
        next.disabled = end === n;
        prev.onclick = () => renderPage(start - 1);
        next.onclick = () => renderPage(end);
        jump.onclick = () => renderPage(first);
        align.onclick = () => {
            const top = [...rows.children].findIndex(
                (row) => row.offsetTop + row.offsetHeight > rows.scrollTop,
            );
            aligned = !aligned;
            align.setAttribute("aria-pressed", String(aligned));
            renderPage(start + Math.max(0, top));
        };
        rows.replaceChildren();
        for (let j = start; j < end; j++) {
            const row = el("div", null, "pair");
            if (j === first && !linked) row.classList.add("first-diff");
            const color = (k) => (linked ? (k ? "orange" : "green") : "");
            const destination = aligned ? ranks[j] : j;
            const rank = el(
                "span",
                paired && n > 2 ? "→ #" + (ranks[j] + 1) : "",
                "rank",
            );
            if (paired && n > 2 && ranks[j] !== j) rank.classList.add("moved");
            row.append(
                cell(a[j], e, j + 1, color(j), colors),
                rank,
                cell(
                    b[destination],
                    e,
                    destination + 1,
                    color(linked ? ranks.indexOf(j) : j),
                    colors,
                ),
            );
            rows.append(row);
        }
        // Keep the document in place when the file opens.
        rows.scrollTop = rows.children[target - start].offsetTop;
    }
    if (n) renderPage(first ?? 0);
    if (paired && n > 2)
        chart.append(
            el(
                "small",
                comparison?.pane === 2
                    ? "Arrows show the original fill number in build B for each build A fill."
                    : moved
                      ? "Arrows show original candidate ranks. Align matching fills to compare each execution side by side."
                      : "Arrows give the candidate fill number for each reference fill.",
            ),
        );
    if (linked) {
        rows.classList.add("linked");
        rows.append(strands(e, a, moved, colors));
        animateFills(rows, moved);
    } else drawn = null;
    if (!n) {
        const line = el("div", null, "pair");
        for (const [side, o] of [r, c].entries()) {
            line.append(
                el(
                    "div",
                    o
                        ? o.outcome.reason
                            ? "Rejected · " + o.outcome.reason
                            : "Applied · no fills"
                        : "No observation",
                    "row",
                ),
            );
            if (comparison?.pane === 2 && o) {
                const box = line.lastChild;
                const before = prior()?.sides[side]?.candidate;
                const after = o.resting_order_count;
                const count =
                    (before ? before.resting_order_count + " → " : "") + after;
                const expected = timeline[index].reference;
                const matches =
                    after === expected.resting_order_count &&
                    o.state_hash === expected.state_hash;
                box.classList.add("resting", matches ? "green" : "orange");
                box.prepend(el("small", "Resting orders"), el("strong", count));
                box.append(
                    el(
                        "small",
                        matches
                            ? "Matches reference state"
                            : "Differs from reference state",
                    ),
                );
            }
            if (!side) line.append(el("span"));
        }
        rows.append(line);
    }
}

function frameAt(i) {
    const row = timeline[i];
    if (!comparison || !row) return row;
    if (comparison.pane !== 2) return row.sides[comparison.pane];
    return {
        event: row.event,
        reference: row.sides[0]?.candidate ?? null,
        candidate: row.sides[1]?.candidate ?? null,
    };
}
function show(i) {
    index = i;
    const f = frameAt(i),
        chart = $("chart");
    chart.replaceChildren();
    showChecks(f);
    showState(timeline[i]);
    $("prev").disabled = i <= 0;
    $("next").disabled = i >= timeline.length - 1;
    $("jump").hidden = comparison
        ? !comparison.first || comparison.first === timeline[i]
        : Boolean(mode) ||
          $("next").disabled ||
          (!data.failure && timeline.length === data.compared);
    [...$("events").children].forEach((b, j) => {
        b.setAttribute("aria-current", String(i === j));
        if (i === j) {
            const box = $("events"),
                x =
                    b.getBoundingClientRect().left -
                    box.getBoundingClientRect().left;
            if (x < 0 || x + b.offsetWidth > box.clientWidth)
                box.scrollLeft += x - (box.clientWidth - b.offsetWidth) / 2;
        }
    });
    $("raw").textContent = JSON.stringify(
        comparison?.pane === 2
            ? {
                  trace: data.trace,
                  config: data.config,
                  builds: Object.fromEntries(
                      comparison.files.map(({ run }, side) => [
                          side ? "B" : "A",
                          {
                              engine: run.engine,
                              compared: run.compared,
                              total: run.total,
                              failure: run.failure,
                              frame: timeline[i]?.sides[side] ?? null,
                          },
                      ]),
                  ),
              }
            : {
                  trace: data.trace,
                  config: data.config,
                  engine: data.engine,
                  failure: data.failure,
                  frame: f,
              },
        null,
        2,
    );
    $("raw").scrollTop = 0;
    $("raw").scrollLeft = 0;
    if (comparison && timeline[i]) {
        const row = timeline[i];
        $("step").textContent =
            "Event " +
            fmt(row.reference.index) +
            " / " +
            describe(row.event)[2];
        if (!f) {
            const side = comparison.pane ? "B" : "A";
            $("note").textContent =
                "Build " + side + " did not capture this event.";
            return;
        }
    }
    if (!f) {
        $("step").textContent = "No observations";
        $("note").textContent =
            comparison?.pane === 2
                ? "Neither run recorded input events."
                : data.failure
                  ? failureNote(data.failure)
                  : "Empty trace";
        return;
    }
    const { reference: r, candidate: c, event: e } = f;
    $("step").textContent =
        "Event " + fmt(timeline[i].reference.index) + " / " + describe(e)[2];
    const header = el("div", null, "label");
    for (const [side, o] of [r, c].entries()) {
        const name = columns()[side];
        const h = el(
            "div",
            o
                ? o.resting_order_count +
                      " resting · " +
                      o.trades.length +
                      (o.trades.length === 1 ? " fill" : " fills")
                : "Unavailable",
        );
        h.prepend(el("strong", name));
        if (o && (r?.trades.length || c?.trades.length)) {
            const amount = filledQuantity(o.trades, e.symbol);
            h.append(
                el(
                    "span",
                    amount === null
                        ? "Symbol mismatch"
                        : amount +
                              (amount === "1"
                                  ? " unit traded"
                                  : " units traded"),
                    "volume",
                ),
            );
        }
        if (o?.outcome.reason && (r?.trades.length || c?.trades.length))
            h.append(el("span", "Rejected · " + o.outcome.reason, "rejection"));
        header.append(h);
        if (!side) header.append(el("span"));
    }
    chart.append(header);
    renderFills(chart, f);
    if (comparison?.pane === 2) {
        const diff = timeline[i].diff;
        if (timeline[i].sides.includes(null)) {
            const missing = timeline[i].sides.indexOf(null);
            const reason =
                timeline[i].reference.index >
                comparison.files[missing].run.compared
                    ? "comparison stopped earlier."
                    : "outside the captured window.";
            $("note").textContent =
                "Build " + (missing ? "B" : "A") + " unavailable · " + reason;
            return;
        }
        $("note").textContent =
            !r || !c
                ? "Comparison unavailable. An observation is missing."
                : diff
                  ? (diff.fill !== undefined && diff.key !== "fill_count"
                        ? "Fill " + (diff.fill + 1) + " · "
                        : "") +
                    diff.key.replaceAll("_", " ") +
                    " · A " +
                    (diff.reference ?? "none") +
                    " · B " +
                    (diff.candidate ?? "none")
                  : "Build observations match at this event.";
        return;
    }
    const diff = data.failure;
    const notes = [
        "Buy #146075 takes the first spot at 33532.",
        "Buy #185199 joins behind #146075 at the same price.",
        "The first buyer fills 13 of 68 units. Its remaining 55 retain priority.",
        f.reordered
            ? "Both engines traded 69 units and ended empty. The candidate filled #185199 before #146075."
            : "Both engines filled #146075 first, then #185199. The final 6 units expired.",
    ];
    $("note").textContent = mode
        ? notes[i]
        : diff?.index === r.index
          ? failureNote(diff, f)
          : "State hashes " +
            (r.state_hash === c.state_hash ? "match." : "differ.");
}
function selectEvent(i) {
    if (i < 0 || i >= timeline.length) return;
    show(i);
    $("events").children[i].focus({ preventScroll: true });
}
$("jump").onclick = () => {
    if (!comparison) return selectEvent(timeline.length - 1);
    if (comparison.pane !== 2) chooseSide(2);
    selectEvent(timeline.indexOf(comparison.first));
};
$("prev").onclick = () => show(index - 1);
$("next").onclick = () => show(index + 1);
document.addEventListener("keydown", (e) => {
    if (
        (!timeline?.length && !comparison) ||
        e.defaultPrevented ||
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        e.shiftKey
    )
        return;
    if (e.target.closest("pre, input, textarea, select, [contenteditable]"))
        return;
    if (comparison && $("views").contains(e.target)) {
        const buttons = [...$("views").children];
        const current = buttons.indexOf(e.target);
        const destinations = {
            ArrowUp: (current + buttons.length - 1) % buttons.length,
            ArrowDown: (current + 1) % buttons.length,
            Home: 0,
            End: buttons.length - 1,
        };
        if (Object.hasOwn(destinations, e.key)) {
            e.preventDefault();
            const button = buttons[destinations[e.key]];
            button.click();
            button.focus();
            return;
        }
    }
    const inList = $("events").contains(e.target);
    const targets = { ArrowLeft: index - 1, ArrowRight: index + 1 };
    if (inList)
        Object.assign(targets, {
            Home: 0,
            End: timeline.length - 1,
            ArrowUp: index - 1,
            ArrowDown: index + 1,
        });
    if (!Object.hasOwn(targets, e.key)) return;
    e.preventDefault();
    const target = targets[e.key];
    if (target < 0 || target >= timeline.length) return;
    if (inList) selectEvent(target);
    else show(target);
});
$("open").onclick = () => $("file").click();
// A file read may finish after another file is selected or the user
// returns to a captured example. Only the latest selection may commit.
let selection = 0;
async function readCapture(file, position) {
    try {
        const run = JSON.parse(await file.text());
        if (run?.format !== "tracebook.replay.v1") {
            throw new ReplayError(
                "Choose a v1 replay from the same case. Look for candidate.json with baseline.json or control.json, or export with --replay-output.",
            );
        }
        validate(run);
        return { run, name: file.name };
    } catch (error) {
        const reason =
            error instanceof ReplayError
                ? error.message
                : error instanceof SyntaxError
                  ? "Invalid JSON. Choose a file generated with --replay-output."
                  : "Could not read this replay. Try another file.";
        throw new ReplayError(
            "File " + position + " · " + file.name + " · " + reason,
        );
    }
}

async function openFile(files, existing = null) {
    if (!files.length) return;
    const request = ++selection;
    const chosen = [...files];
    if (existing && chosen.length !== 1) {
        $("error").textContent = "Choose one more replay to compare.";
        return;
    }
    if (chosen.length > 2) {
        $("error").textContent =
            "Choose one replay or two to compare, up to 5 MB each.";
        return;
    }
    const oversized = chosen.find((file) => file.size > 5000000);
    if (oversized) {
        $("error").textContent =
            oversized.name + " exceeds the 5 MB limit per replay.";
        return;
    }
    try {
        const captures = await Promise.all(
            chosen.map((file, i) => readCapture(file, existing ? 2 : i + 1)),
        );
        if (request !== selection) return;
        if (existing) captures.unshift(existing);
        if (captures.length === 2) openPair(captures);
        else load(captures[0].run, null, captures[0].name);
    } catch (error) {
        if (request !== selection) return;
        $("error").textContent =
            error instanceof ReplayError
                ? error.message
                : "Could not open this selection. Try another replay.";
    }
}
$("add").onclick = () => $("second").click();
$("second").onchange = (e) => {
    openFile(e.target.files, single);
    e.target.value = "";
};
$("file").onchange = (e) => {
    openFile(e.target.files);
    e.target.value = "";
};
document.addEventListener("dragover", (e) => {
    if (!e.dataTransfer.types.includes("Files")) return;
    e.preventDefault();
    $("drop").hidden = false;
});
document.addEventListener("dragleave", (e) => {
    if (!e.relatedTarget) $("drop").hidden = true;
});
document.addEventListener("drop", (e) => {
    if (!e.dataTransfer.types.includes("Files")) return;
    e.preventDefault();
    $("drop").hidden = true;
    openFile(e.dataTransfer.files);
});
const examples = [];
for (const key of ["affected", "fixed"]) {
    try {
        const response = await fetch(key + ".json");
        if (!response.ok) throw new Error();
        const d = await response.json();
        validate(d);
        examples.push({
            run: d,
            name: key === "affected" ? "Affected" : "Fixed",
            example: key,
        });
        $(key).onclick = () => {
            ++selection;
            load(
                d,
                key,
                undefined,
                null,
                comparison?.files[0].example ? index : undefined,
            );
        };
        $(key).disabled = false;
        if (!data && !selection) load(d, key);
    } catch {
        $(key).title = "Example unavailable";
        if (!selection && !data)
            $("error").textContent =
                "Example unavailable. Open a local replay or reload.";
    }
}

if (examples.length === 2) {
    $("example-pair").disabled = false;
    $("example-pair").onclick = () => {
        ++selection;
        try {
            openPair(examples);
        } catch (error) {
            $("error").textContent = error.message;
        }
    };
}

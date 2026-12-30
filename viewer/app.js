const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (cls) n.className = cls;
    return n;
};

let data, mode, index;
const fmt = (n) => String(n).padStart(2, "0");
function validate(d) {
    const string = (x) => typeof x === "string";
    const obs = (o) =>
        Number.isSafeInteger(o.index) &&
        Number.isSafeInteger(o.resting_order_count) &&
        string(o.outcome.status) &&
        string(o.state_hash) &&
        Array.isArray(o.trades) &&
        o.trades.every((t) =>
            [
                t.symbol,
                t.price,
                t.quantity,
                t.buy_order_id,
                t.sell_order_id,
            ].every(string),
        );
    if (
        d.format !== "tracebook.replay.v1" ||
        !string(d.engine.name) ||
        !string(d.engine.version) ||
        !Number.isSafeInteger(d.total) ||
        !Number.isSafeInteger(d.compared) ||
        d.total < d.compared ||
        !Array.isArray(d.frames) ||
        d.frames.length > 8 ||
        d.frames.length !== Math.min(8, d.compared) ||
        (!d.failure && d.total !== d.compared) ||
        !(
            d.failure === null ||
            (string(d.failure.path) &&
                Number.isSafeInteger(d.failure.index) &&
                typeof d.failure.operational === "boolean")
        ) ||
        !d.frames.every(
            (f, i) =>
                string(f.event.op) &&
                string(f.event.symbol) &&
                obs(f.reference) &&
                f.reference.index === d.compared - d.frames.length + i + 1 &&
                (f.candidate === null
                    ? d.failure?.operational
                    : obs(f.candidate) &&
                      f.candidate.index === f.reference.index) &&
                typeof f.reordered === "boolean",
        )
    )
        throw Error("Invalid replay");
}
function load(d, key) {
    validate(d);
    const previous = mode;
    data = d;
    mode = key;
    $("error").textContent = "";
    $("case").textContent = key ? "Orderbook-rs / #88" : "Local replay";
    for (const k of ["fixed", "affected"])
        $(k).setAttribute("aria-pressed", String(key === k));
    $("title").textContent = key
        ? d.failure
            ? "Same fills. Wrong order."
            : "First in, first filled."
        : d.failure
          ? d.failure.operational
              ? "Adapter error"
              : "Difference at event " + d.failure.index
          : "Reported conformant.";
    $("intro").textContent = key
        ? "Two buyers bid at the same price. A seller takes 13 units from the first bid, leaving 55 at the front of the queue. Which buyer fills first on the next sell?"
        : d.engine.name +
          " · " +
          d.engine.version +
          " · " +
          (d.failure?.path ?? "Conformant");
    $("count").textContent = d.compared + " / " + d.total + " checked";
    $("source").textContent = key
        ? "Captured with orderbook-rs " +
          d.engine.version +
          " · Flash regression"
        : "Local file · No upload";
    $("events").replaceChildren();
    d.frames.forEach(({ event: e, reference: r }, i) => {
        const b = el("button");
        const label = el(
            "span",
            [e.side || e.op, e.quantity, e.symbol]
                .filter((x) => x != null)
                .join(" "),
        );
        label.append(
            el(
                "small",
                [
                    e.order_id && "#" + e.order_id,
                    e.price != null && "@ " + e.price,
                ]
                    .filter(Boolean)
                    .join(" "),
            ),
        );
        b.append(el("b", fmt(r.index)), label);
        b.onclick = () => show(i);
        $("events").append(b);
    });
    show(key && index >= 0 && previous ? index : d.frames.length - 1);
}

function cell(t, e, rank, cls) {
    if (!t) return el("div", "—", "row");
    const incomingSell = e.side === "SELL" && e.order_id === t.sell_order_id;
    const incomingBuy = e.side === "BUY" && e.order_id === t.buy_order_id;
    const box = el("div", null, "row " + cls);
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
    box.append(label, el("span", t.quantity + " @ " + t.price));
    return box;
}
function show(i) {
    index = i;
    const f = data.frames[i],
        chart = $("chart");
    chart.replaceChildren();
    $("prev").disabled = i <= 0;
    $("next").disabled = i >= data.frames.length - 1;
    [...$("events").children].forEach((b, j) => {
        b.setAttribute("aria-current", String(i === j));
        if (i === j) {
            const box = $("events"),
                y =
                    b.getBoundingClientRect().top -
                    box.getBoundingClientRect().top;
            if (y < 0 || y + b.offsetHeight > box.clientHeight)
                box.scrollTop += y;
        }
    });
    $("raw").textContent = JSON.stringify(
        {
            trace: data.trace,
            config: data.config,
            engine: data.engine,
            failure: data.failure,
            frame: f,
        },
        null,
        2,
    );
    if (!f) {
        $("step").textContent = "No observations";
        $("note").textContent = data.failure?.path ?? "Empty trace";
        return;
    }
    const { reference: r, candidate: c, event: e } = f;
    $("step").textContent =
        "Event " +
        fmt(r.index) +
        " / " +
        (e.order_type || e.op) +
        " · " +
        (e.side || e.op) +
        " " +
        (e.quantity ?? "");
    const header = el("div", null, "label");
    for (const [name, o] of [
        ["Reference", r],
        ["Candidate", c],
    ]) {
        const h = el(
            "div",
            o
                ? o.resting_order_count +
                      " resting · " +
                      o.trades.length +
                      " fills"
                : "Unavailable",
        );
        h.prepend(el("strong", name));
        header.append(h);
        if (o === r) header.append(el("span"));
    }
    chart.append(header);
    const a = r.trades,
        b = c?.trades ?? [],
        n = Math.max(a.length, b.length);
    const rows = el("div", null, "fills");
    chart.append(rows);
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
    const linked = paired && n === 2;
    const moved = paired && ranks.some((k, j) => k !== j);
    for (let j = 0; j < Math.min(100, n); j++) {
        const row = el("div", null, "pair");
        const color = (k) => (linked ? (k ? "orange" : "green") : "");
        row.append(
            cell(a[j], e, j + 1, color(j)),
            el("span", paired && n > 2 ? "→ #" + (ranks[j] + 1) : "", "rank"),
            cell(b[j], e, j + 1, color(linked ? ranks.indexOf(j) : j)),
        );
        rows.append(row);
    }
    if (paired && n > 2)
        chart.append(
            el(
                "small",
                "Arrows give the candidate fill number for each reference fill.",
            ),
        );
    if (n > 100)
        chart.append(
            el(
                "small",
                "Showing the first 100 fills per engine. Inspect JSON for the full event.",
            ),
        );
    if (linked) {
        const svg = document.createElementNS(
            "http://www.w3.org/2000/svg",
            "svg",
        );
        svg.setAttribute("viewBox", "0 0 100 100");
        svg.setAttribute("preserveAspectRatio", "none");
        svg.setAttribute("aria-hidden", "true");
        for (const [y, col] of [
            [23, "#178267"],
            [77, "#cc5729"],
        ]) {
            const end = moved ? 100 - y : y;
            const p = document.createElementNS(svg.namespaceURI, "path");
            p.setAttribute(
                "d",
                "M0 " + y + " C45 " + y + " 55 " + end + " 100 " + end,
            );
            p.setAttribute("stroke", col);
            p.setAttribute("stroke-width", "2");
            p.setAttribute("fill", "none");
            svg.append(p);
        }
        rows.append(svg);
    }
    if (!n) {
        const line = el("div", null, "pair");
        for (const o of [r, c]) {
            line.append(
                el(
                    "div",
                    o ? o.outcome.status + " · no fills" : "No observation",
                    "row",
                ),
            );
            if (o === r) line.append(el("span"));
        }
        rows.append(line);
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
        : !c
          ? "Candidate observation missing."
          : moved
            ? "Same fills in a different sequence."
            : diff?.index === r.index
              ? diff.path
              : "State hashes " +
                (r.state_hash === c.state_hash ? "match." : "differ.");
}
$("prev").onclick = () => show(index - 1);
$("next").onclick = () => show(index + 1);
document.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    if (e.key === "ArrowLeft") $("prev").click();
    if (e.key === "ArrowRight") $("next").click();
});
$("open").onclick = () => $("file").click();
$("file").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    e.target.value = "";
    if (file.size > 5000000) {
        $("error").textContent = "Choose a replay smaller than 5 MB.";
        return;
    }
    try {
        load(JSON.parse(await file.text()), null);
    } catch {
        $("error").textContent =
            "Choose a Tracebook v1 JSON file generated with --replay-output.";
    }
};
for (const key of ["affected", "fixed"]) {
    $(key).disabled = true;
    try {
        const d = await (await fetch(key + ".json")).json();
        validate(d);
        $(key).onclick = () => load(d, key);
        $(key).disabled = false;
        if (!data) load(d, key);
    } catch {
        $("error").textContent =
            "Example unavailable. Open a local replay or reload.";
    }
}

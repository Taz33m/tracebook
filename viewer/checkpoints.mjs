const byId = (id) => document.getElementById(id);
const settings = byId("settings");

function element(tag, text) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
}

function selectedCase(data) {
    const values = new FormData(settings);
    return data.cases[values.get("sample") + "-" + values.get("fields")];
}

function row(title, left, right, change) {
    const line = element("tr");
    const label = element("th", title);
    label.scope = "row";
    if (left !== right) line.className = "diff";
    line.append(label, element("td", left), element("td", right));
    if (change !== undefined) {
        const cell = element("td", change);
        cell.className = "amount";
        line.append(cell);
    }
    return line;
}

function show(frame, index) {
    const action = byId("events").children[index - 1].querySelector("b").textContent;
    byId("title").textContent = "After event " + index + " · " + action;
    const panel = byId("evidence");
    if (!frame) {
        panel.replaceChildren(element("p", "No book was sampled here."));
        byId("note").textContent = "Select Every event to inspect this state.";
        return;
    }
    const { reference, native } = frame;
    const table = element("table");
    const headers = table.createTHead().insertRow();
    const columns = ["Remaining", "Reference", "Go"];
    if (frame.changes) columns.push("Go − reference");
    for (const name of columns) {
        const heading = element("th", name);
        heading.scope = "col";
        if (name === "Go − reference") heading.className = "amount";
        headers.append(heading);
    }
    const body = table.createTBody();
    const right = new Map(native.orders);
    for (const [i, [id, quantity]] of (reference.orders || []).entries()) {
        body.append(row("#" + id, quantity, right.get(id), frame.changes[i]));
    }
    body.append(row("Total", reference.total, native.total, frame.changes ? frame.totalChange : undefined));
    panel.replaceChildren(table);
    let note = "The resting quantities agree.";
    if (reference.total === "0") note = "Both books are empty. The final state cannot tell us how earlier trades were split.";
    else if (!reference.orders) note = "A level total hides the remaining quantity on each order.";
    else if (table.querySelector(".diff")) note = "Go records whole millionths of a unit. The reference keeps twelve decimal places. The two differences cancel in the total.";
    byId("note").textContent = note;
}

function start(data) {
    let index = 3;
    const buttons = data.events.map(({ id, side, size }, i) => {
        const item = element("li");
        const action = element("button");
        action.type = "button";
        action.append(element("span", "0" + (i + 1)), element("b", side === "SELL" ? "Sell " + size : "Buy " + size), element("span", "#" + id), element("small"));
        action.addEventListener("click", () => {
            index = i + 1;
            draw();
        });
        item.append(action);
        byId("events").append(item);
        return action;
    });
    function draw() {
        const { frames, different } = selectedCase(data);
        const available = new Map(frames.map((frame) => [frame.index, frame]));
        const status = byId("verdict");
        status.textContent = different
            ? different + " of " + frames.length + " checkpoints " + (different === 1 ? "differs" : "differ")
            : "All " + frames.length + " sampled checkpoints agree";
        status.classList.toggle("diff", different > 0);
        buttons.forEach((button, i) => {
            const frame = available.get(i + 1);
            const label = !frame ? "Skipped" : frame.matches ? "Match" : "Different";
            button.setAttribute("aria-pressed", String(index === i + 1));
            button.lastChild.textContent = label;
            button.lastChild.className = label.toLowerCase();
        });
        show(available.get(index), index);
    }
    settings.addEventListener("change", draw);
    draw();
    byId("compare").hidden = false;
}

try {
    byId("verdict").hidden = false;
    const response = await fetch("checkpoints.json");
    if (!response.ok) throw new Error("Missing capture");
    const data = await response.json();
    if (data.events.length !== 4) throw new Error("Incomplete capture");
    for (const [sample, indexes] of [["all", [1, 2, 3, 4]], ["even", [2, 4]]]) {
        for (const fields of ["orders", "depth"]) {
            const { frames, different } = data.cases[sample + "-" + fields];
            if (frames.length !== indexes.length ||
                frames.some((frame, i) => frame.index !== indexes[i] || typeof frame.matches !== "boolean") ||
                frames.filter(frame => !frame.matches).length !== different) {
                throw new Error("Incomplete sample");
            }
        }
    }
    start(data);
    settings.hidden = false;
} catch {
    byId("verdict").textContent = "The recorded books could not be loaded. Reload or use the reproduction guide.";
    for (const group of settings.querySelectorAll("fieldset")) group.disabled = true;
}

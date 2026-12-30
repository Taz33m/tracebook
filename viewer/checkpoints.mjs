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

function row(title, left, right) {
    const line = element("tr");
    const label = element("th", title);
    label.scope = "row";
    if (left !== right) line.className = "diff";
    line.append(label, element("td", left), element("td", right));
    return line;
}

function show(frame, index) {
    byId("title").textContent = "After event " + index;
    const panel = byId("evidence");
    if (!frame) {
        panel.replaceChildren(element("p", "No book was sampled here."));
        byId("note").textContent = "Select Every event to inspect this state.";
        return;
    }
    const { reference, native } = frame;
    const table = element("table");
    const headers = table.createTHead().insertRow();
    for (const name of ["Remaining", "Reference", "Go"]) {
        const heading = element("th", name);
        heading.scope = "col";
        headers.append(heading);
    }
    const body = table.createTBody();
    const right = new Map(native.orders);
    for (const [id, quantity] of reference.orders || []) {
        body.append(row("#" + id, quantity, right.get(id)));
    }
    body.append(row("Total", reference.total, native.total));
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
            ? "1 of " + frames.length + " checkpoints differs"
            : "All " + frames.length + " sampled checkpoints agree";
        status.classList.toggle("diff", different > 0);
        buttons.forEach((button, i) => {
            const frame = available.get(i + 1);
            const label = !frame ? "Skipped" : JSON.stringify(frame.reference) === JSON.stringify(frame.native) ? "Match" : "Different";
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
    const response = await fetch("checkpoints.json");
    if (!response.ok) throw new Error("Missing capture");
    start(await response.json());
} catch {
    byId("verdict").textContent = "The recorded books could not be loaded. Reload or use the reproduction guide.";
    for (const group of settings.querySelectorAll("fieldset")) group.disabled = true;
}

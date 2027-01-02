// Optional browser checks from the repository root
// npm install --no-save --package-lock=false playwright
// npx playwright install chromium
// node --test tests/test_viewer_browser.cjs
// Set PLAYWRIGHT_CHANNEL=chrome to use an installed Chrome instead.
const { test, before, after } = require("node:test");
const assert = require("node:assert/strict");
const { join } = require("node:path");
const { chromium } = require("playwright");

const origin = "https://viewer.test";
const directory = join(__dirname, "../viewer");
const affected = () => structuredClone(require("../viewer/affected.json"));
const fixed = () => structuredClone(require("../viewer/fixed.json"));
let browser;
before(async () => {
    browser = await chromium.launch({
        channel: process.env.PLAYWRIGHT_CHANNEL,
    });
});
after(async () => browser?.close());

async function surface(t, width, file, ready, options = {}) {
    const page = await browser.newPage({
        viewport: { width, height: 840 },
        javaScriptEnabled: options.javaScriptEnabled ?? true,
    });
    page.setDefaultTimeout(3000);
    const errors = [],
        requests = [];
    page.on("pageerror", (e) => errors.push(e.message));
    // Serve exactly the checked-in viewer. No server or external network.
    await page.route("**/*", (route) => {
        const url = new URL(route.request().url());
        if (options.capture && url.href === origin + "/checkpoints.json")
            return route.fulfill({ json: options.capture });
        if (
            url.origin === origin &&
            /^\/[\w.-]+\.(js|mjs|css|html|json|svg|woff2)$/.test(url.pathname)
        )
            return route.fulfill({ path: join(directory, url.pathname) });
        errors.push(url.href);
        return route.abort();
    });
    t.after(async () => {
        await page.close();
        assert.deepEqual(errors, []);
        assert.deepEqual(
            requests,
            [],
            "loading a local file must stay offline",
        );
    });
    await page.goto(origin + "/" + file);
    await page.waitForSelector(ready);
    page.on("request", (request) => requests.push(request.url()));
    return page;
}

function viewer(t, width = 1200) {
    return surface(t, width, "index.html", "#fixed:enabled");
}

async function upload(page, data, name = "capture.json") {
    await page.setInputFiles("#file", {
        name,
        mimeType: "application/json",
        buffer: Buffer.from(
            typeof data === "string" ? data : JSON.stringify(data),
        ),
    });
}

for (const width of [375, 1200]) {
    test("recorded regression and repair at " + width + "px", async (t) => {
        const page = await viewer(t, width);
        const candidate = page
            .locator(".pair")
            .first()
            .locator("strong")
            .last();
        assert.equal(await candidate.innerText(), "#185199");
        await page.click("#fixed");
        assert.equal(await candidate.innerText(), "#146075");
        await page.keyboard.press("ArrowLeft");
        assert.match(await page.innerText("#note"), /13 of 68/);
        await page.click("#affected");
        for (let i = 0; i < 4; i++) {
            await page.locator("#events button").nth(i).click();
            assert.deepEqual(
                JSON.parse(await page.textContent("#raw")).frame,
                affected().frames[i],
            );
            assert.equal(await page.isDisabled("#prev"), i === 0);
            assert.equal(await page.isDisabled("#next"), i === 3);
            assert.ok(
                await page.evaluate(
                    () => document.body.scrollWidth <= innerWidth,
                ),
            );
        }
    });
}

test("the checks isolate the fill order while every total still matches", async (t) => {
    const page = await viewer(t);
    const verdicts = () =>
        page.locator("#checks dd:not(.value)").allTextContents();
    assert.deepEqual(await verdicts(), [
        "Match",
        "Match",
        "Match",
        "Differs at fill 1",
    ]);
    assert.equal(await page.locator("#checks .differs").count(), 1);
    await page.click("#fixed");
    assert.deepEqual(await verdicts(), ["Match", "Match", "Match", "Match"]);
    const data = affected();
    data.frames.at(-1).candidate.outcome = {
        status: "rejected",
        reason: "INVALID_ORDER",
        message: null,
    };
    data.failure.category = "outcome";
    data.failure.path = "$.observation.outcome.reason";
    await upload(page, data);
    await page.waitForSelector("#source:text('capture.json')");
    assert.equal((await verdicts())[0], "Differs");
    assert.match(
        await page.innerText("#checks .value >> nth=0"),
        /Applied ≠ INVALID_ORDER/,
    );
});

test("each unit draws one strand and an order keeps its color on either side", async (t) => {
    const page = await viewer(t);
    const strands = async () => [
        await page.locator(".fills path.green").count(),
        await page.locator(".fills path.orange").count(),
    ];
    const first = page.locator(".pair").first().locator(".row").first();
    assert.deepEqual(await strands(), [55, 14]);
    assert.match(await first.getAttribute("class"), /green/);
    assert.match(
        await page.locator("#events button").first().getAttribute("class"),
        /green/,
    );
    // Build A filled the second order first. Its color must not change.
    await page.click("#example-pair");
    assert.match(await first.innerText(), /#185199/);
    assert.match(await first.getAttribute("class"), /orange/);
    assert.deepEqual(await strands(), [55, 14]);
});

// A partial fill of each waiting order, then the sweep that removes both.
function twoSweeps() {
    const d = fixed();
    const partial = d.frames[2];
    partial.event.quantity = 20;
    partial.reference.trades = ["185199", "146075"].map((id, i) => ({
        ...partial.reference.trades[0],
        buy_order_id: id,
        quantity: i ? "13" : "7",
    }));
    partial.candidate.trades = structuredClone(partial.reference.trades);
    return d;
}

test("an order keeps its color through every fill in the replay", async (t) => {
    const page = await viewer(t);
    await upload(page, twoSweeps());
    await page.waitForSelector("#source:text('capture.json')");
    const colors = () =>
        page.$$eval(".pair .row:first-child", (rows) =>
            Object.fromEntries(
                rows.map((row) => [
                    row.querySelector("strong").textContent,
                    row.classList.contains("green") ? "green" : "orange",
                ]),
            ),
        );
    const last = await colors();
    assert.deepEqual(last, { "#185199": "green", "#146075": "orange" });
    await page.locator("#events button").nth(2).click();
    assert.deepEqual(await colors(), last);
    assert.equal(await page.locator(".fills path.green").count(), 7);
    assert.equal(await page.locator(".fills path.orange").count(), 13);
});

for (const width of [320, 368, 375, 820, 1200])
    test(`long values stay inside their cards at ${width}px`, async (t) => {
        const page = await viewer(t, width);
        const long = "9".repeat(60);
        for (const [name, sizes, price = "33532"] of [
            ["thirds.json", ["0.666666666667", "1.333333333333"]],
            ["digits.json", [long, "0." + "0".repeat(50) + "1"]],
            ["price.json", ["55", "14"], long],
        ]) {
            const d = fixed(),
                f = d.frames.at(-1);
            for (const side of [f.reference, f.candidate])
                side.trades.forEach((trade, i) =>
                    Object.assign(trade, { quantity: sizes[i], price }),
                );
            await upload(page, d, name);
            await page.waitForSelector(`#source:text('${name}')`);
            const spills = await page.$$eval(".pair .amount", (amounts) =>
                amounts.filter((amount) => {
                    const text = document.createRange();
                    text.selectNodeContents(amount.lastChild);
                    const outer = amount.closest(".row").getBoundingClientRect();
                    return [amount.firstChild, text].some((part) => {
                        const inner = part.getBoundingClientRect();
                        return (
                            inner.left < outer.left ||
                            inner.right > outer.right ||
                            inner.bottom > outer.bottom
                        );
                    });
                }).length,
            );
            assert.equal(spills, 0);
            assert.ok(
                await page.evaluate(
                    () => document.documentElement.scrollWidth <= innerWidth,
                ),
            );
        }
        const open = await page.locator("#open").boundingBox();
        const bar = await page.locator("header > div").boundingBox();
        assert.ok(open.height < 45, "the button stays on one line");
        assert.ok(open.x + open.width <= bar.x + bar.width + 0.5);
    });

test("strands keep their proportions beyond floating-point range", async (t) => {
    const page = await viewer(t);
    for (const [name, sizes] of [
        ["huge.json", ["3" + "0".repeat(320), "1" + "0".repeat(320)]],
        ["tiny.json", ["0." + "0".repeat(330) + "3", "0." + "0".repeat(330) + "1"]],
    ]) {
        const d = fixed(),
            f = d.frames.at(-1);
        for (const side of [f.reference, f.candidate])
            side.trades.forEach((trade, i) => (trade.quantity = sizes[i]));
        await upload(page, d, name);
        await page.waitForSelector(`#source:text('${name}')`);
        assert.equal(await page.locator(".fills path.green").count(), 60);
        assert.equal(await page.locator(".fills path.orange").count(), 20);
    }
});

test("fills in several symbols never claim that their totals match", async (t) => {
    const page = await viewer(t);
    const d = fixed(),
        f = d.frames.at(-1);
    for (const side of [f.reference, f.candidate]) side.trades[1].symbol = "OTHER";
    await upload(page, d);
    await page.waitForSelector("#source:text('capture.json')");
    const units = page.locator("#checks > div", { hasText: "Units traded" });
    assert.match(await units.innerText(), /Not compared\s+mixed symbols/);
    assert.equal(await units.getAttribute("class"), "unknown");
});

test("changing builds animates the strands unless motion is reduced", async (t) => {
    const page = await viewer(t);
    const running = () =>
        page.evaluate(
            () =>
                document
                    .getAnimations()
                    .filter((a) => a.effect.target.closest(".fills")).length,
        );
    await page.click("#fixed");
    assert.ok((await running()) > 69);
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.click("#affected");
    assert.equal(await running(), 0);
    assert.equal(await page.locator(".fills path").count(), 69);
});

test("an invalid upload keeps the last good replay and permits recovery", async (t) => {
    const page = await viewer(t);
    await upload(page, "broken");
    await page.waitForSelector("#error:not(:empty)");
    assert.equal(await page.getAttribute("#affected", "aria-pressed"), "true");
    const data = fixed();
    data.engine.name = "<button>local candidate</button>";
    await upload(page, data);
    await page.waitForSelector("#error:empty", { state: "attached" });
    assert.ok((await page.textContent("#intro")).includes(data.engine.name));
    assert.equal(await page.locator("#intro button").count(), 0);
    assert.deepEqual(
        JSON.parse(await page.textContent("#raw")).frame,
        data.frames.at(-1),
    );
});

test("a slow file cannot replace a newer selection", async (t) => {
    const page = await viewer(t);
    await page.evaluate(() => {
        const read = File.prototype.text;
        File.prototype.text = function () {
            if (this.name === "slow.json")
                return new Promise((resolve) => {
                    window.finish = resolve;
                });
            return read.call(this);
        };
    });
    await upload(page, affected(), "slow.json");
    await upload(page, fixed(), "new.json");
    await page.waitForSelector("#source:text('new.json')");
    await page.evaluate(() => window.finish("invalid"));
    assert.equal(await page.innerText("#error"), "");
    await upload(page, fixed(), "slow.json");
    await page.click("#affected");
    await page.evaluate((d) => window.finish(JSON.stringify(d)), fixed());
    assert.equal(await page.getAttribute("#affected", "aria-pressed"), "true");
});

test("drop opens one local capture and leaves the page intact for excess files", async (t) => {
    const page = await viewer(t);
    const drag = await page.evaluateHandle((data) => {
        const transfer = new DataTransfer();
        transfer.items.add(new File([JSON.stringify(data)], "dropped.json"));
        return transfer;
    }, fixed());
    await page.dispatchEvent("body", "dragover", { dataTransfer: drag });
    assert.ok(await page.isVisible("#drop"));
    await page.dispatchEvent("body", "drop", { dataTransfer: drag });
    await page.waitForSelector("#source:text('dropped.json')");
    assert.ok(await page.isHidden("#drop"));
    await drag.evaluate((d) => {
        d.items.add(new File(["bad"], "extra.json"));
        d.items.add(new File(["bad"], "third.json"));
    });
    await page.dispatchEvent("body", "drop", { dataTransfer: drag });
    assert.match(await page.innerText("#error"), /one replay/);
    assert.match(await page.innerText("#source"), /dropped.json/);
});

test("lifecycle inputs show the operation, target and actual change", async (t) => {
    const page = await viewer(t, 320);
    const data = fixed();
    const id = "9007199254740993",
        symbol = "X".repeat(70);
    const event = {
        order_id: id,
        symbol,
        price: null,
        quantity: null,
        side: null,
        order_type: "LIMIT",
    };
    for (const [i, e] of [
        { op: "reduce", quantity: 3 },
        { op: "replace", price: 2 },
        { op: "cancel" },
        { op: "clear", order_id: null },
    ].entries())
        Object.assign(data.frames[i].event, event, e);
    await upload(page, data);
    await page.waitForSelector("#source:text('capture.json')");
    const buttons = page.locator("#events button");
    for (const [i, label] of [
        "Reduce #" + id + " by 3",
        "Replace #" + id + " @ 2",
        "Cancel #" + id,
        "Clear " + symbol,
    ].entries()) {
        await buttons.nth(i).click();
        assert.ok((await page.textContent("#step")).endsWith(label));
        assert.ok(
            await page.evaluate(() => document.body.scrollWidth <= innerWidth),
        );
    }
    Object.assign(data.frames[0].event, {
        op: "new",
        order_type: "MARKET",
        price: 0,
        side: "BUY",
    });
    await upload(page, data, "market.json");
    await page.waitForSelector("#source:text('market.json')");
    assert.doesNotMatch(await buttons.first().textContent(), /@ 0/);
});

test("identify the differing values, snapshot fields and terminal failures", async (t) => {
    const page = await viewer(t, 375);
    const d = affected();
    await upload(page, d);
    await page.waitForSelector("#note:text('buy order id')");
    assert.match(
        await page.innerText("#note"),
        /Fill 1 .*Reference 146075 .*Candidate 185199/,
    );
    await page.click("#prev");
    assert.doesNotMatch(await page.innerText("#note"), /185199/);
    const state = fixed();
    state.failure = {
        category: "book_state",
        index: 4,
        path: "$.state.books[0].bids[0].owner",
        operational: true,
        values: ["9007199254740993", "9007199254740994"],
    };
    await upload(page, state);
    await page.waitForSelector("#note:text('9007199254740994')");
    assert.match(
        await page.innerText("#note"),
        /9007199254740993 .*shutdown also failed/,
    );
    state.failure = {
        category: "protocol",
        index: 4,
        operational: true,
        path: "$",
    };
    state.frames.at(-1).candidate = null;
    await upload(page, state);
    await page.waitForSelector("#note:text('observation missing')");
    assert.equal(await page.textContent("#count"), "4 / 4 attempted");
    state.failure.kind = "adapter_close_error";
    state.failure.index = state.total = state.compared = 0;
    state.frames = [];
    await upload(page, state);
    await page.waitForSelector("#note:text('shutdown failed')");
    assert.equal(await page.textContent("#step"), "No observations");
    assert.equal(await page.locator(".pair").count(), 0);
});

test("inspect adjacent captured states without inventing an earlier snapshot", async (t) => {
    const page = await viewer(t, 375);
    await page.click("#state summary");
    const rows = page.locator("#digests tr");
    assert.match(await rows.first().innerText(), /2 resting orders/);
    assert.match(await rows.last().innerText(), /0 resting orders/);
    assert.equal(
        await rows.last().locator("code").first().textContent(),
        affected().frames[2].candidate.state_hash,
    );
    await page.click("#prev");
    assert.equal(await page.textContent("#before"), "Before event 3");
    assert.equal(
        await rows.last().locator("code").last().textContent(),
        affected().frames[2].candidate.state_hash,
    );
    const d = fixed();
    d.frames = Array.from({ length: 8 }, (_, i) => {
        const f = fixed().frames[0];
        f.reference.index = f.candidate.index = 18 + i;
        return f;
    });
    d.total = d.compared = 25;
    d.frames.at(-1).candidate.state_hash = "a".repeat(64);
    d.failure = {
        index: 25,
        path: "$.state.books",
        operational: false,
        category: "book_state",
    };
    await upload(page, d);
    await page.waitForSelector("#agreement:text('Hashes differ')");
    await page.locator("#events button").first().click();
    assert.match(await rows.first().innerText(), /Not captured/);
    assert.equal(await page.textContent("#before"), "Before event 18");
    assert.ok(
        await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
});

function sweep(size) {
    const d = fixed(),
        f = d.frames.at(-1);
    f.reference.trades = Array.from({ length: size }, (_, j) => ({
        ...f.reference.trades[0],
        buy_order_id: String(j + 1),
        quantity: "1",
    }));
    f.candidate.trades = structuredClone(f.reference.trades);
    f.event.quantity = size;
    return d;
}

test("large sweeps open on the first divergence and every fill is reachable", async (t) => {
    const page = await viewer(t, 375);
    const d = sweep(209);
    d.frames.at(-1).candidate.trades[115].quantity = "0.1";
    d.failure = {
        index: 4,
        path: "$.observation.trades[115].quantity",
        operational: false,
        category: "trades",
    };
    await upload(page, d);
    await page.waitForSelector(".first-diff");
    const selected = page.locator(".first-diff");
    assert.match(await selected.innerText(), /Fill 116/);
    assert.ok(
        await selected.evaluate((row) => {
            const { top, bottom } = row.getBoundingClientRect();
            const box = row.parentElement.getBoundingClientRect();
            return top >= box.top - 1 && bottom <= box.bottom + 1;
        }),
    );
    const prev = page.getByRole("button", { name: "Previous fills" });
    const next = page.getByRole("button", { name: "Next fills" });
    while (await prev.isEnabled()) await prev.click();
    assert.match(await page.innerText(".fill-nav"), /Fills 1–24/);
    let count = 0;
    for (;;) {
        const rows = await page.locator(".pair").allInnerTexts();
        assert.ok(rows.length <= 24);
        for (const row of rows)
            assert.ok(row.startsWith("Fill " + ++count + " "));
        if (await next.isDisabled()) break;
        await next.click();
    }
    assert.equal(count, 209);
    await page.getByRole("button", { name: "First difference" }).click();
    assert.match(await selected.innerText(), /Fill 116/);
    assert.ok(
        await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
    await page.click("#prev");
    assert.equal(await page.locator(".fill-nav").count(), 0);
});

test("align repeated executions with their original candidate ranks across pages", async (t) => {
    const page = await viewer(t, 375);
    const d = sweep(50);
    const frame = d.frames.at(-1);
    frame.reference.trades[1] = frame.reference.trades[0];
    frame.candidate.trades = frame.reference.trades.slice().reverse();
    frame.reordered = true;
    d.failure = {
        index: 4,
        path: "$.observation.trades[0].buy_order_id",
        operational: false,
        category: "trades",
    };
    await upload(page, d);
    const align = page.getByRole("button", { name: "Align matching fills" });
    await align.click();
    const cell = (j) => page.locator(".pair").nth(j).locator(".row").last();
    assert.match(await cell(0).innerText(), /Fill 49 .*\n#1\n/);
    assert.match(await cell(1).innerText(), /Fill 50 .*\n#1\n/);
    await page.getByRole("button", { name: "Next fills" }).click();
    await page.getByRole("button", { name: "Next fills" }).click();
    assert.equal(await align.getAttribute("aria-pressed"), "true");
    assert.match(await cell(1).innerText(), /Fill 1 .*\n#50\n/);
    await align.click();
    assert.match(await cell(1).innerText(), /Fill 50 .*\n#1\n/);
    assert.equal(await page.locator(".rank").last().textContent(), "→ #1");
    assert.deepEqual(JSON.parse(await page.textContent("#raw")).frame, frame);
});

test("event volume counts all pages and distinguishes missing observations from zero", async (t) => {
    const page = await viewer(t, 375);
    assert.deepEqual(await page.locator(".volume").allTextContents(), [
        "69 units traded",
        "69 units traded",
    ]);
    const d = sweep(100);
    d.frames.at(-1).reference.trades[0].quantity = "0.000000000000000001";
    d.frames.at(-1).candidate.trades = [];
    d.frames.at(-1).candidate.outcome = {
        status: "rejected",
        reason: "INVALID_ORDER",
        message: null,
    };
    d.failure = {
        category: "outcome",
        index: 4,
        path: "$.observation.outcome.reason",
        operational: false,
    };
    await upload(page, d);
    await page.waitForSelector(".rejection");
    assert.deepEqual(await page.locator(".volume").allTextContents(), [
        "99.000000000000000001 units traded",
        "0 units traded",
    ]);
    assert.match(await page.innerText(".rejection"), /INVALID_ORDER/);
    d.frames.at(-1).candidate = null;
    d.failure = {
        category: "protocol",
        index: 4,
        path: "$",
        operational: true,
    };
    await upload(page, d);
    await page.waitForSelector(".label > div:text('Unavailable')");
    assert.equal(await page.locator(".volume").count(), 1);
});

test("navigate truncated evidence, return to the failure and scroll JSON independently", async (t) => {
    const page = await viewer(t, 375);
    const d = affected();
    d.frames = [...fixed().frames, ...d.frames];
    d.frames.forEach(
        (f, i) => (f.reference.index = f.candidate.index = 120 + i),
    );
    d.total = 253;
    d.compared = d.failure.index = 127;
    await upload(page, d);
    await page.waitForSelector("#window:text('Events 120–127')");
    assert.equal(await page.textContent("#count"), "127 / 253 checked");
    const current = page.locator("#events [aria-current=true]");
    await current.focus();
    for (const [key, expected] of [
        ["Home", 120],
        ["ArrowDown", 121],
        ["ArrowRight", 122],
        ["End", 127],
        ["ArrowUp", 126],
        ["ArrowLeft", 125],
    ]) {
        await page.keyboard.press(key);
        assert.equal(
            await current.locator("b").textContent(),
            String(expected),
        );
        assert.ok(await current.evaluate((n) => n === document.activeElement));
    }
    await page.click("#jump");
    assert.equal(await current.locator("b").textContent(), "127");
    assert.ok(await page.isHidden("#jump"));
    await page.getByText("Inspect event JSON").click();
    await page.focus("#raw");
    await page.keyboard.press("ArrowLeft");
    assert.equal(await current.locator("b").textContent(), "127");
    await page.click("#fixed");
    assert.equal(await page.textContent("#window"), "Input events");
    assert.ok(await page.isHidden("#jump"));
});

const localFile = (data, name) => ({
    name,
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(data)),
});
async function openComparison(page, a = affected(), b = fixed()) {
    await page.setInputFiles("#file", [
        localFile(a, "one.json"),
        localFile(b, "two.json"),
    ]);
    await page.waitForSelector("#comparison");
}

test("pair selection is atomic and switches builds at the same event", async (t) => {
    const page = await viewer(t);
    await openComparison(page);
    await page.click("#left");
    assert.equal(
        await page.locator(".row strong").nth(1).innerText(),
        "#185199",
    );
    await page.click("#right");
    assert.equal(
        await page.locator(".row strong").nth(1).innerText(),
        "#146075",
    );
    await page.click("#prev");
    await page.click("#left");
    assert.match(await page.textContent("#step"), /Event 03/);
    const wrong = fixed();
    wrong.config.tick_size = "0.5";
    await page.setInputFiles("#file", [
        localFile(affected(), "a.json"),
        localFile(wrong, "x.json"),
    ]);
    await page.waitForSelector("#error:text('tick_size')");
    assert.match(await page.textContent("#step"), /Event 03/);
    await page.click("#affected");
    assert.ok(await page.isHidden("#comparison"));
});

test("add a second capture later and keep the first after incompatible input", async (t) => {
    const page = await viewer(t);
    await upload(page, affected(), "initial.json");
    await page.waitForSelector("#add");
    const choose = async (data) => {
        const picked = page.waitForEvent("filechooser");
        await page.click("#add");
        await (await picked).setFiles(localFile(data, "extra.json"));
    };
    await choose({ ...fixed(), trace: "sha256:" + "f".repeat(64) });
    await page.waitForSelector("#error:text('trace hashes')");
    assert.match(await page.textContent("#source"), /initial.json/);
    await choose(fixed());
    await page.waitForSelector("#comparison");
    assert.ok(await page.isHidden("#add"));
    assert.match(
        await page.textContent("#source"),
        /initial.json .*extra.json/,
    );
});

test("drop a pair of local files in either order", async (t) => {
    const page = await viewer(t);
    const drag = await page.evaluateHandle(
        (items) => {
            const dt = new DataTransfer();
            for (const d of items)
                dt.items.add(new File([JSON.stringify(d)], "run.json"));
            return dt;
        },
        [fixed(), affected()],
    );
    await page.dispatchEvent("body", "drop", { dataTransfer: drag });
    await page.waitForSelector("#comparison");
    await page.click("#right");
    assert.equal(
        await page.locator(".row strong").nth(1).innerText(),
        "#185199",
    );
});

test("compare the actual build executions and pivot to either shared reference", async (t) => {
    const page = await viewer(t);
    await openComparison(page);
    assert.deepEqual(await page.locator(".label strong").allTextContents(), [
        "Build A",
        "Build B",
    ]);
    assert.deepEqual(
        await page.locator(".pair").first().locator("strong").allTextContents(),
        ["#185199", "#146075"],
    );
    assert.match(
        await page.textContent("#note"),
        /buy order id .*A 185199 .*B 146075/,
    );
    await page.click("#prev");
    assert.match(await page.textContent("#note"), /observations match/);
    for (const id of ["#left", "#right", "#both"]) {
        await page.click(id);
        assert.match(await page.textContent("#step"), /Event 03/);
    }
});

test("report both independent verdicts without guessing roles from the names", async (t) => {
    const page = await viewer(t, 375);
    const show = async (a, b) => {
        await page.setInputFiles("#file", [
            localFile(a, "control.json"),
            localFile(b, "candidate.json"),
        ]);
    };
    await show(affected(), fixed());
    await page.waitForSelector(".failed");
    const cards = page.locator(".run");
    assert.match(
        await cards.first().innerText(),
        /control.json.*\s+Differs · Event 4/,
    );
    assert.match(
        await cards.last().innerText(),
        /candidate.json.*\s+Conformant/,
    );
    await show(fixed(), fixed());
    await page.waitForSelector("#title:text('Both builds conform')");
    assert.equal(await page.locator(".passed").count(), 2);
    await show(affected(), affected());
    await page.waitForSelector(".failed");
    assert.equal(await page.locator(".failed").count(), 2);
    assert.doesNotMatch(await page.innerText("#title"), /fixed|conform/i);
});

test("explain localized snapshot values separately from changed observation fields", async (t) => {
    const page = await viewer(t);
    const d = fixed();
    d.failure = {
        index: 4,
        path: "$.state.books[0].asks",
        category: "book_state",
        operational: false,
        values: ["1", "0"],
    };
    d.frames.at(-1).candidate.resting_order_count = 2;
    await openComparison(page, fixed(), d);
    assert.match(
        await page.innerText(".diagnosis"),
        /asks\s+Reference 1 · B 0/,
    );
    assert.match(
        await page.innerText("#note"),
        /resting order count .*A 0 .*B 2/,
    );
    const missing = fixed();
    missing.failure = {
        index: 4,
        category: "protocol",
        operational: true,
        path: "$",
    };
    missing.frames.at(-1).candidate = null;
    await page.setInputFiles("#file", [
        localFile(missing, "x.json"),
        localFile(fixed(), "y.json"),
    ]);
    await page.waitForSelector(".diagnosis span:text('observation missing')");
    assert.match(await page.innerText("#note"), /Comparison unavailable/);
    assert.match(await page.innerText(".failed"), /Adapter error/);
});

function staggered() {
    const a = affected(),
        b = fixed();
    a.total = b.total = b.compared = 10;
    b.frames = [
        ...b.frames.slice(2),
        ...fixed().frames,
        ...fixed().frames.slice(0, 2),
    ];
    b.frames.forEach((f, i) => (f.reference.index = f.candidate.index = i + 3));
    return [a, b];
}
test("staggered captures keep both tails and distinguish stopped runs from earlier history", async (t) => {
    const page = await viewer(t, 375);
    await openComparison(page, ...staggered());
    assert.equal(await page.textContent("#count"), "2 shared");
    assert.equal(await page.locator("#events button").count(), 10);
    assert.match(await page.textContent("#step"), /Event 04/);
    await page.click("#next");
    assert.match(
        await page.textContent("#note"),
        /Build A unavailable .*stopped earlier/,
    );
    await page.click("#left");
    assert.match(await page.textContent("#note"), /Build A did not capture/);
    assert.equal(await page.locator(".row").count(), 0);
    await page.click("#both");
    await page.locator("#events button").first().click();
    assert.match(
        await page.textContent("#note"),
        /Build B unavailable .*outside/,
    );
    assert.ok(
        await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
});

test("restrict stepping to shared events and jump back to the first observed build difference", async (t) => {
    const page = await viewer(t, 375);
    await openComparison(page, ...staggered());
    await page.locator("#events button").first().click();
    await page.check("#shared");
    assert.equal(await page.locator("#events button").count(), 2);
    assert.match(await page.textContent("#step"), /Event 03/);
    assert.ok(await page.isDisabled("#prev"));
    await page.click("#right");
    await page.click("#jump");
    assert.equal(await page.getAttribute("#both", "aria-pressed"), "true");
    assert.match(await page.textContent("#step"), /Event 04/);
    assert.ok(await page.isDisabled("#next"));
    assert.ok(
        await page.locator("#events [aria-current=true] .drift").isVisible(),
    );
    await page.uncheck("#shared");
    assert.match(await page.textContent("#step"), /Event 04/);
    assert.ok(await page.isEnabled("#next"));
    await page.click("#fixed");
    assert.ok(await page.isHidden("#filter"));
});

test("compare three resting states and preserve the earlier observation when filtering", async (t) => {
    const page = await viewer(t, 375);
    const [a, b] = staggered();
    await openComparison(page, a, b);
    await page.check("#shared");
    await page.click("#prev");
    await page.click("#state summary");
    const rows = page.locator("#digests tr");
    assert.deepEqual(await page.locator("#digests th").allTextContents(), [
        "Reference",
        "Build A",
        "Build B",
    ]);
    assert.ok(
        (await rows.nth(1).innerText()).includes(
            a.frames[1].candidate.state_hash,
        ),
    );
    assert.match(await rows.nth(2).innerText(), /Not captured/);
    await page.uncheck("#shared");
    await page.click("#both");
    await page.locator("#events button").nth(1).click();
    assert.equal(await page.locator(".resting strong").textContent(), "1 → 2");
    assert.match(await page.innerText(".resting"), /Matches reference/);
    assert.ok(
        await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
});

test("identify builds from exact metadata and expose both source frames without local filenames", async (t) => {
    const page = await viewer(t, 320);
    const [a, b] = staggered();
    a.engine.revision = "c".repeat(40);
    b.engine.snapshot_id = "snapshot-" + "a".repeat(80);
    await openComparison(page, a, b);
    await page.click("#metadata summary");
    const meta = await page.textContent("#identity");
    for (const value of [
        a.engine.revision,
        b.engine.snapshot_id,
        a.trace,
        a.config.tick_size,
    ])
        assert.ok(meta.includes(value));
    const evidence = JSON.parse(await page.textContent("#raw"));
    assert.deepEqual(evidence.builds.A.frame, a.frames[3]);
    assert.deepEqual(evidence.builds.B.frame, b.frames[1]);
    assert.deepEqual(evidence.builds.A.failure, a.failure);
    assert.ok(!(await page.textContent("#raw")).includes("one.json"));
    await page.click("#next");
    assert.equal(
        JSON.parse(await page.textContent("#raw")).builds.A.frame,
        null,
    );
    assert.ok(
        await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
    await page.click("#fixed");
    assert.ok(
        !(await page.textContent("#identity")).includes(a.engine.revision),
    );
});

test("swap builds and keep either file at the current or nearest captured event", async (t) => {
    const page = await viewer(t, 375);
    await openComparison(page, ...staggered());
    await page.check("#shared");
    await page.click("#left");
    await page.click("#prev");
    await page.click("#swap");
    assert.equal(await page.getAttribute("#right", "aria-pressed"), "true");
    assert.equal(await page.locator("#events button").count(), 2);
    assert.match(await page.textContent("#step"), /Event 03/);
    await page.click("#both");
    await page.click("#next");
    assert.match(await page.textContent("#note"), /A 146075 .*B 185199/);
    await page.uncheck("#shared");
    await page.click("#next");
    await page.click("#only-b");
    assert.ok(await page.isHidden("#comparison"));
    assert.match(await page.textContent("#source"), /one.json/);
    assert.match(await page.textContent("#step"), /Event 04/);
    await openComparison(page, ...staggered());
    await page.click("#prev");
    await page.click("#only-a");
    assert.match(await page.textContent("#step"), /Event 03/);
    assert.ok(await page.isVisible("#add"));
});

test("keyboard users pivot vertically while stepping horizontally on a narrow comparison", async (t) => {
    const page = await viewer(t, 320);
    await openComparison(page);
    await page.focus("#both");
    await page.keyboard.press("ArrowLeft");
    for (const [key, view] of [
        ["ArrowDown", "left"],
        ["ArrowDown", "right"],
        ["ArrowDown", "both"],
        ["ArrowUp", "right"],
        ["Home", "both"],
        ["End", "right"],
    ]) {
        await page.keyboard.press(key);
        assert.equal(
            await page.evaluate(() => document.activeElement.id),
            view,
        );
        assert.equal(
            await page.getAttribute("#" + view, "aria-pressed"),
            "true",
        );
        assert.match(await page.textContent("#step"), /Event 03/);
    }
    await page.keyboard.press("ArrowRight");
    assert.match(await page.textContent("#step"), /Event 04/);
    assert.ok(
        await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
    assert.ok(
        await page
            .locator("#views button, #manage button")
            .evaluateAll((items) => items.every((n) => n.offsetHeight >= 40)),
    );
});

test("empty pairs preserve both terminal outcomes without inventing an event", async (t) => {
    const page = await viewer(t, 375);
    const empty = { ...fixed(), total: 0, compared: 0, frames: [] };
    const broken = {
        ...empty,
        failure: {
            category: "protocol",
            operational: true,
            path: "$",
            kind: "adapter_close_error",
            index: 0,
        },
    };
    await openComparison(page, broken, empty);
    assert.match(await page.innerText(".run .failed"), /Adapter error · Empty trace/);
    assert.match(await page.innerText(".diagnosis"), /shutdown failed/);
    assert.match(await page.innerText("#note"), /Neither run/);
    assert.equal(await page.locator("#events button").count(), 0);
    assert.ok(await page.isDisabled("#next"));
    await page.click("#only-b");
    assert.match(await page.innerText("#note"), /Empty trace/);
});

test("the built-in comparison uses the two genuine examples and preserves their single-run narrative", async (t) => {
    const page = await viewer(t, 375);
    await page.getByRole("button", { name: "Compare examples" }).click();
    assert.equal(
        await page.getAttribute("#example-pair", "aria-pressed"),
        "true",
    );
    assert.match(await page.textContent("#case"), /#88/);
    const { builds } = JSON.parse(await page.textContent("#raw"));
    assert.deepEqual(builds.A.frame, affected().frames.at(-1));
    assert.deepEqual(builds.B.frame, fixed().frames.at(-1));
    await page.click("#prev");
    await page.click("#swap");
    await page.click("#only-a");
    assert.equal(await page.getAttribute("#fixed", "aria-pressed"), "true");
    assert.match(await page.innerText("#note"), /13 of 68/);
    assert.ok(await page.isHidden("#add"));
    assert.ok(
        await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
});

test("paired sweeps retain build B ranks under alignment and preserve raw execution order", async (t) => {
    const page = await viewer(t, 375);
    const a = sweep(50),
        b = sweep(50);
    const last = b.frames.at(-1);
    last.candidate.trades.reverse();
    last.reordered = true;
    b.failure = {
        category: "trades",
        operational: false,
        path: "$.observation.trades[0].buy_order_id",
        index: 4,
    };
    await openComparison(page, a, b);
    assert.match(
        await page.innerText("#chart"),
        /original fill number in build B/,
    );
    await page.getByRole("button", { name: "Align matching fills" }).click();
    assert.deepEqual(
        await page.locator(".pair").first().locator("strong").allTextContents(),
        ["#1", "#1"],
    );
    assert.equal(await page.locator(".rank").first().innerText(), "→ #50");
    assert.deepEqual(
        JSON.parse(await page.textContent("#raw")).builds.B.frame,
        last,
    );
    assert.ok(
        await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    );
});

test("identify a mistaken report or oversized file without discarding an active comparison", async (t) => {
    const page = await viewer(t, 375);
    await openComparison(page);
    await page.setInputFiles("#file", [
        localFile(fixed(), "candidate.json"),
        localFile({ cases: [] }, "comparison.json"),
    ]);
    await page.waitForSelector("#error:text('comparison.json')");
    assert.match(
        await page.innerText("#error"),
        /File 2 .*comparison.json .*baseline.json or control.json/,
    );
    await page.setInputFiles("#file", [
        localFile(fixed(), "candidate.json"),
        {
            name: "oversize.json",
            mimeType: "application/json",
            buffer: Buffer.alloc(5000001),
        },
    ]);
    assert.match(await page.textContent("#error"), /oversize.json .*5 MB/);
    assert.ok(await page.isVisible("#comparison"));
    assert.match(await page.textContent("#note"), /A 185199 .*B 146075/);
    await page.setInputFiles("#file", [
        localFile(fixed(), "candidate.json"),
        localFile(affected(), "control.json"),
    ]);
    await page.waitForSelector("#error:empty", { state: "attached" });
    assert.match(await page.textContent("#note"), /A 146075 .*B 185199/);
});

test("an unfinished pair read cannot displace a newer example", async (t) => {
    const page = await viewer(t);
    await page.evaluate(() => {
        const read = File.prototype.text;
        File.prototype.text = function () {
            if (this.name === "pending.json")
                return new Promise((resolve) => {
                    window.finishPair = resolve;
                });
            return read.call(this);
        };
    });
    await page.setInputFiles("#file", [
        localFile(fixed(), "first.json"),
        localFile(affected(), "pending.json"),
    ]);
    await page.click("#fixed");
    await page.evaluate(
        (data) => window.finishPair(JSON.stringify(data)),
        affected(),
    );
    assert.equal(await page.getAttribute("#fixed", "aria-pressed"), "true");
    assert.ok(await page.isHidden("#comparison"));
    assert.equal(await page.innerText("#error"), "");
});

for (const width of [320, 375, 820, 1280]) {
    test(`checkpoint sampling and precision at ${width}px`, async (t) => {
        const page = await surface(t, width, "checkpoints.html", "#evidence table");
        const selected = page.locator('#events [aria-pressed="true"]');
        const verdict = page.locator("#verdict");
        const detail = page.locator("#evidence");
        assert.match(await selected.innerText(), /Buy 1/);
        const background = () =>
            selected.evaluate((b) => getComputedStyle(b).backgroundColor);
        const resting = await background();
        await selected.hover();
        assert.equal(await background(), resting);
        assert.match(await verdict.innerText(), /1 of 4/);
        const rows = page.locator("#evidence tbody tr");
        assert.deepEqual(await rows.first().locator("td").allTextContents(), [
            "0.666666666667", "0.666666", "-0.000000666667",
        ]);
        assert.deepEqual(await rows.last().locator("td").allTextContents(), ["2", "2", "0"]);
        assert.equal(await page.locator("tr.diff").count(), 2);
        const fits = () => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth);
        assert.ok(await fits());
        await page.getByLabel("Totals").check();
        assert.match(await verdict.innerText(), /All 4/);
        assert.equal(await rows.count(), 1);
        await page.getByLabel("Orders", { exact: true }).check();
        await page.getByLabel("Every 2nd event").check();
        assert.match(await verdict.innerText(), /All 2/);
        assert.match(await selected.innerText(), /Skipped/);
        assert.match(await detail.innerText(), /No book was sampled/);
        await page.locator("#events button").last().press("Enter");
        assert.match(await page.innerText("#note"), /Both books are empty/);
        await page.getByLabel("Every event").check();
        assert.match(await selected.innerText(), /Buy 2/);
        assert.match(await verdict.innerText(), /1 of 4/);
        assert.ok(await fits());
    });
}

test("printable report keeps the field map visible on paper without loading any scripts", async (t) => {
    const page = await surface(t, 320, "pro-rata.html", "main h1");
    assert.equal(await page.innerText("h1"), "First difference at event 3");
    assert.match(await page.innerText("main"), /0\.666666666667/);
    assert.equal(await page.locator("script, link, iframe, img").count(), 0);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    const map = page.locator("details pre");
    assert.equal(await map.isVisible(), false);
    await page.emulateMedia({ media: "print" });
    assert.ok(await map.isVisible());
    assert.match(await map.innerText(), /client_order_id/);
    assert.ok((await page.pdf({ format: "A4" })).length > 1000);
});

test("an incomplete capture never turns into a matching checkpoint result", async (t) => {
    const capture = structuredClone(require("../viewer/checkpoints.json"));
    capture.cases["even-depth"].frames.pop();
    const page = await surface(t, 375, "checkpoints.html", "#verdict", { capture });
    await page.getByText(/could not be loaded/).waitFor();
    assert.ok(await page.isHidden("#settings"));
    assert.ok(await page.isHidden("#compare"));
});

test("checkpoint evidence remains available without JavaScript", async (t) => {
    const page = await surface(t, 375, "checkpoints.html", "noscript a", {
        javaScriptEnabled: false,
    });
    assert.equal(await page.getAttribute("noscript a", "href"), "pro-rata.html");
    assert.ok(await page.isHidden("#settings"));
    assert.ok(await page.isHidden("#verdict"));
});

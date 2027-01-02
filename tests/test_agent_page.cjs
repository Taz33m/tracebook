// Browser checks for the page from `tracebook agent connect --format html`.
// See test_viewer_browser.cjs for setup.
const { test, before, after } = require("node:test");
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { copyFileSync, mkdtempSync, rmSync } = require("node:fs");
const { homedir, tmpdir } = require("node:os");
const { join } = require("node:path");
const { chromium } = require("playwright");

const root = join(__dirname, "..");
const folder = mkdtempSync(join(tmpdir(), "tracebook-page-"));
const html = (...flags) =>
    execFileSync(
        "python3",
        ["-m", "tracebook.conformance.cli", "agent", "connect", "--format", "html", ...flags],
        { cwd: folder, env: { ...process.env, PYTHONPATH: join(root, "src") } },
    ).toString();
let browser, demo;
before(async () => {
    demo = html();
    browser = await chromium.launch({ channel: process.env.PLAYWRIGHT_CHANNEL });
});
after(async () => {
    await browser?.close();
    rmSync(folder, { recursive: true });
});

async function open(t, content, width = 1200) {
    const page = await browser.newPage({ viewport: { width, height: 900 } });
    page.setDefaultTimeout(3000);
    const problems = [];
    page.on("pageerror", (e) => problems.push(e.message));
    page.on("request", (r) => {
        if (!r.url().startsWith("data:")) problems.push(r.url());
    });
    t.after(async () => {
        await page.close();
        assert.deepEqual(problems, [], "the page must work offline");
    });
    await page.setContent(content);
    await page.waitForSelector("#task input");
    return page;
}

function answer(content, task) {
    const views = JSON.parse(
        content.split('id="payload">')[1].split("</script>")[0],
    );
    const { packet } = views[task];
    const findings = {};
    for (const [name, c] of Object.entries(packet.captures))
        findings[name] = {
            source_sha256: c.source_sha256,
            observations: c.observations,
            inconsistent_observations: c.inconsistent_observations,
            violations: c.violations,
            first_line: c.examples[0]?.line ?? null,
        };
    const reply = { ...packet.reply_shape, case_id: packet.case_id, findings };
    if (task === "regression")
        reply.proposal = { offered: 5, total: 6, display: 1 };
    return reply;
}
const give = (page, reply, name = "reply.json") =>
    page.setInputFiles("#file", {
        name,
        mimeType: "application/json",
        buffer: Buffer.from(
            typeof reply === "string" ? reply : JSON.stringify(reply),
        ),
    });

for (const width of [375, 1200])
    test(`the story and its control at ${width}px`, async (t) => {
        assert.ok(!demo.includes(homedir()) && !demo.includes(root));
        const page = await open(t, demo, width);
        assert.equal(await page.innerText("h1"), "Filled. Still trading.");
        assert.equal(await page.innerText("#verdict"), "FILLED");
        assert.equal(await page.locator("#findings li").count(), 3);
        await page.click("#control");
        assert.equal(await page.innerText("#verdict"), "NEW");
        assert.equal(await page.innerText("#count"), "All 5 observations agree");
        assert.ok(
            await page.evaluate(
                () => document.documentElement.scrollWidth <= innerWidth,
            ),
        );
    });

test("a reply is checked against the selected task", async (t) => {
    const page = await open(t, demo);
    const review = page.locator("#review");
    await give(page, answer(demo, "regression"));
    await page.waitForSelector("#drop.good");
    assert.match(await review.innerText(), /Matches the recording/);
    const wrong = answer(demo, "regression");
    wrong.proposal.offered = 65;
    for (const reply of [wrong, "{", answer(demo, "explain")]) {
        await page.getByText("Explain what went wrong").click();
        await page.getByText("Propose a Go regression test").click();
        assert.equal(await review.innerText(), "Drop reply.json here");
        await give(page, reply);
        await page.waitForSelector("#drop.wrong");
    }
});

test("a slow file cannot replace a newer reply or a newer task", async (t) => {
    const page = await open(t, demo);
    await page.evaluate(() => {
        const read = File.prototype.text;
        File.prototype.text = async function () {
            if (this.name === "slow.json")
                await new Promise((done) => (window.release = done));
            return read.call(this);
        };
    });
    const settle = async () => {
        await page.evaluate(() => window.release());
        await page.waitForTimeout(50);
    };
    await give(page, answer(demo, "regression"), "slow.json");
    await give(page, "{}");
    await page.waitForSelector("#drop.wrong");
    await settle();
    assert.equal(await page.getAttribute("#drop", "class"), "wrong");
    assert.equal(await page.locator("#return[open]").count(), 0);
    await give(page, "{", "slow.json");
    await page.getByText("Explain what went wrong").click();
    await settle();
    assert.equal(await page.innerText("#review"), "Drop reply.json here");
});

test("settings stay valid for any recording name", async (t) => {
    const name = 'day ] "one" $& [2].jsonl';
    copyFileSync(
        join(root, "src/tracebook/recording/samples/affected.jsonl"),
        join(folder, name),
    );
    const page = await open(
        t,
        html("--input", name, "--revision", "a".repeat(40)),
    );
    assert.equal(await page.innerText("h1"), "Something doesn’t add up.");
    await page.locator("#client").getByText("MCP").click();
    const { command, args } = JSON.parse(await page.textContent("#command"))
        .mcpServers.tracebook;
    assert.equal(command, "tracebook");
    assert.ok(args[args.indexOf("--input") + 1].endsWith(name));
    assert.match(await page.innerText("#privacy"), /includes the path/);
});

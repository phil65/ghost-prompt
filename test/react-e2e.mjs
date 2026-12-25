import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, "..");

function findChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  return null;
}

const chromePath = findChrome();
if (!chromePath) {
  console.log("Skipping React E2E test: no local Chrome/Chromium binary found.");
  process.exit(0);
}

const workDir = mkdtempSync(join(tmpdir(), "ghost-prompt-react-e2e-"));
const entryPath = join(workDir, "entry.mjs");
const bundlePath = join(workDir, "bundle.mjs");

writeFileSync(
  entryPath,
  `
import { createElement, useMemo, useState } from "${join(rootDir, "node_modules/react/index.js")}";
import { createRoot } from "${join(rootDir, "node_modules/react-dom/client.js")}";
import { GhostTextarea, useGhostPrompt } from "${join(rootDir, "dist/react.js")}";

const calls = [];
const mockProvider = {
  id: "mock-react",
  async isSupported() { return { supported: true }; },
  async load() {},
  async complete(req) {
    calls.push(req.prefix);
    await new Promise((r) => setTimeout(r, 30));
    if (req.signal?.aborted || !req.prefix.endsWith("can you ")) {
      return { text: "", p0: 0, geoMeanP: 0, source: "none", latencyMs: 30 };
    }
    return { text: "add a unit", p0: 0.9, geoMeanP: 0.85, source: "model", latencyMs: 30 };
  },
  async dispose() {},
};

// Like the README example: the arrays are new on every render
function ChatComposer({ messages }) {
  const [value, setValue] = useState("");
  const [lastLineOnly, setLastLineOnly] = useState(false);
  const [look, setLook] = useState({});
  const provider = useMemo(() => mockProvider, []);
  const start = lastLineOnly ? value.lastIndexOf("\\n") + 1 : 0;
  const ghost = useGhostPrompt({
    value: value.slice(start),
    onChange: (next) => setValue(value.slice(0, start) + next),
    provider,
    history: { storageKey: null },
    debounceMs: 60,
    wordBoundaryDebounceMs: 20,
    turn1Mode: "normal",
    conversationTail: messages.slice(-2),
    contextHints: ["src/auth.ts"],
  });
  Object.assign(window.__REACT_E2E__, { ghost, setValue, setLastLineOnly, setLook });
  return createElement(GhostTextarea, {
    ...look,
    value,
    onChange: setValue,
    suggestion: ghost.suggestion,
    onKeyDown: ghost.onKeyDown,
    onCompositionStart: ghost.onCompositionStart,
    onCompositionEnd: ghost.onCompositionEnd,
  });
}

window.__REACT_E2E__ = { calls };
createRoot(document.getElementById("root")).render(
  createElement(ChatComposer, { messages: [{ role: "assistant", text: "Fixed src/auth.ts." }] }),
);
`,
);

execFileSync("bun", ["build", entryPath, "--outfile", bundlePath, "--target", "browser", "--format", "esm"], {
  cwd: rootDir,
  stdio: "pipe",
});

const TEST_HTML = `<!doctype html>
<html>
<head><meta charset="utf-8" /></head>
<body>
  <div id="root"></div>
  <script type="module" src="/bundle.mjs"></script>
</body>
</html>`;

const server = http.createServer((req, res) => {
  const u = (req.url || "/").split("?")[0];
  if (u === "/") {
    res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
    res.end(TEST_HTML);
    return;
  }
  if (u === "/bundle.mjs") {
    res.writeHead(200, { "content-type": "application/javascript; charset=utf-8" });
    res.end(readFileSync(bundlePath));
    return;
  }
  res.writeHead(404);
  res.end("404");
});

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  ignoreDefaultArgs: ["--hide-scrollbars"],
});
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(5000);
  page.on("pageerror", (err) => {
    throw err;
  });

  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => Boolean(window.__REACT_E2E__?.ghost));
  await page.evaluate(() => window.__REACT_E2E__.ghost.loadModel());

  const box = page.locator("textarea");
  const waitForSuggestion = (text) =>
    page.waitForFunction((expected) => window.__REACT_E2E__.ghost.suggestion === expected, text);

  // 1. Context arrays that are new on every render do not restart the request
  await box.click();
  await page.keyboard.type("can you ");
  await waitForSuggestion("add a unit");
  const calls = await page.evaluate(() => window.__REACT_E2E__.calls.slice());
  assert.equal(calls.filter((prefix) => prefix.endsWith("can you ")).length, 1);
  assert.ok(calls.at(-1).includes("Context: src/auth.ts"));
  assert.ok(calls.at(-1).includes("Fixed src/auth.ts."));

  // 2. ... and a history hit does not end in an update loop
  await page.evaluate(() => {
    window.__REACT_E2E__.ghost.recordPrompt("commit and push");
    window.__REACT_E2E__.setValue("");
  });
  await page.keyboard.type("comm");
  await waitForSuggestion("it and push");

  // 3. The accept keys keep their normal function when the caret or a selection is not at the end
  for (const keys of [
    ["Home", "Control+ArrowRight"],
    ["Control+a", "Tab"],
    ["ArrowLeft", "ArrowLeft", "Tab"],
  ]) {
    await box.fill("");
    await box.click();
    await page.keyboard.type("can you ");
    await waitForSuggestion("add a unit");
    for (const key of keys) await page.keyboard.press(key);
    await waitForSuggestion("");
    assert.equal(await box.inputValue(), "can you ");
  }

  // 4. Typing before the end asks for no suggestion
  await box.fill("n you ");
  await box.click();
  await page.keyboard.press("Home");
  const callsBefore = await page.evaluate(() => window.__REACT_E2E__.calls.length);
  await page.keyboard.type("ca");
  await page.waitForTimeout(150);
  assert.equal(await box.inputValue(), "can you ");
  assert.equal(await page.evaluate(() => window.__REACT_E2E__.calls.length), callsBefore);

  // 5. An accepted suggestion can be undone, and what was typed before it as well
  await box.fill("");
  await page.keyboard.type("can you ");
  await waitForSuggestion("add a unit");
  await page.keyboard.press("Alt+ArrowRight");
  assert.equal(await box.inputValue(), "can you add");
  await waitForSuggestion(" a unit");
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "can you add a unit");
  const undone = [];
  for (let i = 0; i < 3; i++) {
    await page.keyboard.press("Control+z");
    undone.push(await box.inputValue());
  }
  assert.equal(undone[1], "can you ", undone.join("|"));
  assert.notEqual(undone[2], "can you ");

  // 6. Without execCommand (jsdom, happy-dom) the text is still accepted
  await page.evaluate(() => {
    window.__REACT_E2E__.execCommand = document.execCommand;
    document.execCommand = undefined;
  });
  await box.fill("");
  await page.keyboard.type("can you ");
  await waitForSuggestion("add a unit");
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "can you add a unit");
  await page.evaluate(() => (document.execCommand = window.__REACT_E2E__.execCommand));

  // 7. The hook may complete only a part of the text of the element
  await page.evaluate(() => window.__REACT_E2E__.setLastLineOnly(true));
  await box.fill("");
  await page.keyboard.type("first line");
  await page.keyboard.press("Enter");
  await page.keyboard.type("can you ");
  await waitForSuggestion("add a unit");
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "first line\ncan you add a unit");
  await page.evaluate(() => window.__REACT_E2E__.setLastLineOnly(false));

  // 8. Nothing is accepted into a read-only textarea
  await box.fill("");
  await page.keyboard.type("can you ");
  await waitForSuggestion("add a unit");
  await box.evaluate((el) => (el.readOnly = true));
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "can you ");

  await box.evaluate((el) => (el.readOnly = false));

  // 9. A background is drawn behind the ghost text, also after it has changed
  const backgrounds = () =>
    box.evaluate((el) => [el.previousElementSibling, el].map((e) => getComputedStyle(e).backgroundColor));
  for (const style of [
    { background: "rgb(1, 2, 3)" },
    { backgroundColor: "rgb(4, 5, 6)" },
    { backgroundColor: "rgb(7, 8, 9)" },
  ]) {
    await page.evaluate((style) => window.__REACT_E2E__.setLook({ style }), style);
    // React may render after `evaluate` has returned
    const expected = [Object.values(style)[0], "rgba(0, 0, 0, 0)"];
    const end = Date.now() + 5000;
    while (Date.now() < end && String(await backgrounds()) !== String(expected)) await page.waitForTimeout(20);
    assert.deepEqual(await backgrounds(), expected);
  }

  // 10. The ghost text stays at the end of the text when a scrollbar makes the lines shorter
  await page.evaluate(() => {
    const { setLook, setValue } = window.__REACT_E2E__;
    setLook({ style: { width: 300, height: 90 } });
    setValue("one two three four five six seven ".repeat(12));
  });
  await page.waitForFunction(() => document.querySelector("textarea").scrollHeight > 200);
  const scroll = await box.evaluate((el) => {
    const lineWidth = (e) => {
      const { paddingLeft, paddingRight } = getComputedStyle(e);
      return e.clientWidth - Number.parseFloat(paddingLeft) - Number.parseFloat(paddingRight);
    };
    return {
      bar: el.offsetWidth - el.clientWidth - 2 * el.clientLeft,
      overlay: [lineWidth(el.previousElementSibling), el.previousElementSibling.scrollHeight],
      textarea: [lineWidth(el), el.scrollHeight],
    };
  });
  assert.ok(scroll.bar > 0, "this browser has no classic scrollbars");
  assert.deepEqual(scroll.overlay, scroll.textarea);

  console.log("Playwright React E2E (10 scenarios): OK");
} finally {
  await browser.close();
  server.close();
  rmSync(workDir, { recursive: true, force: true });
}

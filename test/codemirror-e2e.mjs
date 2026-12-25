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
  console.log("Skipping CodeMirror E2E test: no local Chrome/Chromium binary found.");
  process.exit(0);
}

const workDir = mkdtempSync(join(tmpdir(), "ghost-prompt-cm6-e2e-"));
const entryPath = join(workDir, "entry.mjs");
const bundlePath = join(workDir, "bundle.mjs");

writeFileSync(
  entryPath,
  `
import { Compartment, EditorState } from "${join(rootDir, "node_modules/@codemirror/state/dist/index.js")}";
import { EditorView } from "${join(rootDir, "node_modules/@codemirror/view/dist/index.js")}";
import { createGhostPromptExtension } from "${join(rootDir, "dist/codemirror.js")}";

const calls = [];
const mockProvider = {
  id: "mock-cm6",
  async isSupported() { return { supported: true }; },
  async load() {},
  async complete(req) {
    calls.push(req.prefix);
    if (req.prefix.endsWith("add a unit")) {
      return { text: " test for auth?", p0: 0.92, geoMeanP: 0.88, source: "model", latencyMs: 4 };
    }
    if (req.prefix.endsWith("can you ")) {
      return {
        text: "add a unit",
        p0: 0.9,
        geoMeanP: 0.85,
        source: "model",
        latencyMs: 4,
        candidates: [
          { text: "add a unit", p0: 0.9, geoMeanP: 0.85, source: "model" },
          { text: "explain the fix", p0: 0.45, geoMeanP: 0.78, source: "model" },
        ],
      };
    }
    return { text: "", p0: 0.1, geoMeanP: 0.1, source: "none", latencyMs: 2 };
  },
  async dispose() {},
};

const handle = createGhostPromptExtension({
  provider: mockProvider,
  history: { storageKey: null },
  debounceMs: 60,
  wordBoundaryDebounceMs: 20,
  turn1Mode: "normal",
  getConversationTail: () => [{ role: "assistant", text: "Fixed src/auth.ts." }],
  getContextHints: () => ["src/auth.ts"],
});

await handle.loadModel();

const readOnly = new Compartment();
const view = new EditorView({
  state: EditorState.create({
    doc: "",
    extensions: [readOnly.of([]), handle.extension],
  }),
  parent: document.getElementById("editor"),
});

const setReadOnly = (on) => view.dispatch({ effects: readOnly.reconfigure(EditorState.readOnly.of(on)) });
window.__CM_E2E__ = { view, handle, calls, setReadOnly };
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
  <div id="editor"></div>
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

const browser = await chromium.launch({ executablePath: chromePath, headless: true });
try {
  const page = await browser.newPage();
  page.on("pageerror", (err) => {
    throw err;
  });

  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => Boolean(window.__CM_E2E__));

  const cmContent = page.locator(".cm-content");
  const ghost = page.locator(".cm-ghost-prompt");

  // 1. Typing renders Decoration.widget inline at caret with contextHints
  await cmContent.click();
  await page.keyboard.type("can you ");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt")?.textContent === "add a unit");
  const callsAfter1 = await page.evaluate(() => window.__CM_E2E__.calls.slice());
  assert.ok(callsAfter1.length >= 1);
  assert.ok(callsAfter1[callsAfter1.length - 1].includes("Context: src/auth.ts"));

  // 2. Zero-flicker typeahead trims widget text without re-calling provider
  await page.keyboard.type("ad");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt")?.textContent === "d a unit");
  assert.equal(await page.evaluate(() => window.__CM_E2E__.calls.length), callsAfter1.length);

  // 3. Alt+ArrowRight accepts one word ("d") and leaves " a unit"
  await page.keyboard.press("Alt+ArrowRight");
  assert.equal(await page.evaluate(() => window.__CM_E2E__.view.state.doc.toString()), "can you add");
  assert.equal(await ghost.textContent(), " a unit");

  // 4. Tab accepts remaining phrase (" a unit") AND chains next completion immediately
  await page.keyboard.press("Tab");
  assert.equal(await page.evaluate(() => window.__CM_E2E__.view.state.doc.toString()), "can you add a unit");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt")?.textContent === " test for auth?");

  // 5. Moving cursor away from end suppresses ghost widget
  await page.keyboard.press("ArrowLeft");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt") === null);

  // 6. Moving back to end + Escape dismisses cleanly
  await page.keyboard.press("ArrowRight");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt")?.textContent === " test for auth?");
  await page.keyboard.press("Escape");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt") === null);

  // 7. Opt-in multi-candidate cycling (Alt+] / Alt+[) and 0 ms secondary typeahead
  await page.evaluate(() => {
    const { view, handle } = window.__CM_E2E__;
    handle.store.setMaxCandidates(2);
    view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: "" } });
  });
  await cmContent.click();
  await page.keyboard.type("can you ");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt")?.textContent === "add a unit");
  await page.keyboard.press("Alt+]");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt")?.textContent === "explain the fix");
  await page.keyboard.press("Alt+[");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt")?.textContent === "add a unit");
  const callsBeforeSwitch = await page.evaluate(() => window.__CM_E2E__.calls.length);
  await page.keyboard.type("ex");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt")?.textContent === "plain the fix");
  assert.equal(await page.evaluate(() => window.__CM_E2E__.calls.length), callsBeforeSwitch);

  // 8. A read-only editor shows and accepts no suggestion, and asks for none
  await page.evaluate(() => {
    const { view } = window.__CM_E2E__;
    view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: "" } });
  });
  await cmContent.click();
  await page.keyboard.type("can you ");
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt")?.textContent === "add a unit");
  await page.evaluate(() => window.__CM_E2E__.setReadOnly(true));
  await page.waitForFunction(() => document.querySelector(".cm-ghost-prompt") === null);
  const callsBeforeReadOnly = await page.evaluate(() => window.__CM_E2E__.calls.length);
  await page.keyboard.press("ArrowLeft");
  await page.keyboard.press("End");
  await page.waitForTimeout(100);
  assert.equal(await page.evaluate(() => window.__CM_E2E__.calls.length), callsBeforeReadOnly);
  await page.keyboard.press("Alt+ArrowRight");
  await page.keyboard.press("Tab");
  assert.equal(await page.evaluate(() => window.__CM_E2E__.view.state.doc.toString()), "can you ");

  // 9. Clean destroy
  await page.evaluate(async () => {
    window.__CM_E2E__.view.destroy();
    await window.__CM_E2E__.handle.destroy();
  });

  console.log("Playwright CodeMirror 6 E2E (9 scenarios): OK");
} finally {
  await browser.close();
  server.close();
  rmSync(workDir, { recursive: true, force: true });
}

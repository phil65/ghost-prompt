import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import http from "node:http";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, "..");
const distDir = join(rootDir, "dist");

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

const TEST_HTML = `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    textarea { width: 420px; height: 90px; font: 14px/1.5 monospace; padding: 8px; }
  </style>
</head>
<body>
  <div id="host"><textarea id="box"></textarea></div>
  <script type="module">
    import { attachGhostPrompt } from "/dist/dom.js";

    const calls = [];
    const mockProvider = {
      id: "mock-e2e",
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
        if (req.prefix.endsWith("über ")) {
          return { text: "WebGPU laufen?", p0: 0.85, geoMeanP: 0.8, source: "model", latencyMs: 4 };
        }
        return { text: "", p0: 0.1, geoMeanP: 0.1, source: "none", latencyMs: 2 };
      },
      async dispose() {},
    };

    const textarea = document.getElementById("box");
    const attached = attachGhostPrompt(textarea, {
      provider: mockProvider,
      history: { storageKey: null },
      debounceMs: 60,
      wordBoundaryDebounceMs: 20,
      turn1Mode: "normal",
      getConversationTail: () => [{ role: "assistant", text: "Fixed src/auth.ts." }],
      getContextHints: () => ["src/auth.ts", "test/auth.test.ts"],
    });

    await attached.loadModel();
    window.__E2E__ = { attached, calls, textarea, attachGhostPrompt, mockProvider };
  </script>
</body>
</html>`;

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
};

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];
  if (urlPath === "/") {
    res.writeHead(200, { "content-type": MIME[".html"] });
    res.end(TEST_HTML);
    return;
  }
  if (urlPath.startsWith("/dist/")) {
    const file = join(distDir, urlPath.slice("/dist/".length));
    if (existsSync(file)) {
      res.writeHead(200, { "content-type": MIME[extname(file)] || "application/octet-stream" });
      res.end(readFileSync(file));
      return;
    }
  }
  res.writeHead(404);
  res.end("Not found");
});

const chromePath = findChrome();
if (!chromePath) {
  console.log("Skipping DOM E2E test: no local Chrome/Chromium binary found.");
  process.exit(0);
}

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  ignoreDefaultArgs: ["--hide-scrollbars"],
});
try {
  const page = await browser.newPage();
  page.on("pageerror", (err) => {
    throw err;
  });

  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => Boolean(window.__E2E__));

  const box = page.locator("#box");
  const ghost = page.locator("[data-ghost-prompt-text]");

  // 1. Typing triggers overlay ghost text with contextHints
  await box.click();
  await box.type("can you ");
  await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
  const callsAfter1 = await page.evaluate(() => window.__E2E__.calls.slice());
  assert.ok(callsAfter1.length >= 1);
  assert.ok(callsAfter1[callsAfter1.length - 1].includes("Context: src/auth.ts, test/auth.test.ts"));

  // 2. Zero-flicker typeahead trims ghost text without calling provider again
  await box.type("ad");
  assert.equal(await ghost.textContent(), "d a unit");
  assert.equal(await page.evaluate(() => window.__E2E__.calls.length), callsAfter1.length);

  // 3. Alt+ArrowRight accepts one word ("d") and leaves " a unit"
  await page.keyboard.press("Alt+ArrowRight");
  assert.equal(await box.inputValue(), "can you add");
  assert.equal(await ghost.textContent(), " a unit");

  // 4. Tab accepts remaining phrase (" a unit") AND immediately chains next completion
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "can you add a unit");
  await page.waitForFunction(
    () => document.querySelector("[data-ghost-prompt-text]")?.textContent === " test for auth?",
  );

  // 5. Escape dismisses ghost text cleanly
  await page.keyboard.press("Escape");
  assert.equal(await ghost.textContent(), "");

  // 6. IME composition guard: dismisses and ignores input/Tab until compositionend
  await box.fill("");
  await page.evaluate(() => {
    const el = document.getElementById("box");
    el.dispatchEvent(new CompositionEvent("compositionstart", { data: "" }));
    el.value = "über ";
    el.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await page.waitForTimeout(50);
  assert.equal(await ghost.textContent(), "");
  await page.evaluate(() => {
    const el = document.getElementById("box");
    el.dispatchEvent(new CompositionEvent("compositionend", { data: "über " }));
  });
  await page.waitForFunction(
    () => document.querySelector("[data-ghost-prompt-text]")?.textContent === "WebGPU laufen?",
  );

  // 7. History frequency × recency ranking returns habitual prompt in 0 ms
  await page.evaluate(() => {
    const { attached } = window.__E2E__;
    attached.recordPrompt("commit and push to main");
    attached.recordPrompt("commit and push to main");
    attached.recordPrompt("commit and tag");
  });
  await box.fill("");
  await box.type("commit and ");
  assert.equal(await ghost.textContent(), "push to main");

  // 8. Opt-in multi-candidate cycling (Alt+] / Alt+[) and 0 ms secondary typeahead
  await page.evaluate(() => window.__E2E__.attached.store.setMaxCandidates(2));
  await box.fill("");
  await box.type("can you ");
  await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
  await page.keyboard.press("Alt+]");
  assert.equal(await ghost.textContent(), "explain the fix");
  await page.keyboard.press("Alt+[");
  assert.equal(await ghost.textContent(), "add a unit");
  const callsBeforeTypeahead = await page.evaluate(() => window.__E2E__.calls.length);
  await box.type("ex");
  assert.equal(await ghost.textContent(), "plain the fix");
  assert.equal(await page.evaluate(() => window.__E2E__.calls.length), callsBeforeTypeahead);

  // 9. The accept keys keep their normal function when the caret or a selection is not at the end
  for (const keys of [
    ["Home", "Control+ArrowRight"],
    ["Control+a", "Tab"],
    ["ArrowLeft", "ArrowLeft", "Tab"],
  ]) {
    await box.fill("");
    await box.click();
    await page.keyboard.type("can you ");
    await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
    await page.keyboard.press(keys[0]);
    assert.equal(await ghost.textContent(), "");
    for (const key of keys.slice(1)) await page.keyboard.press(key);
    assert.equal(await box.inputValue(), "can you ");
  }
  // ... also when the caret was moved without a key or click
  await box.fill("");
  await page.keyboard.type("can you ");
  await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
  await box.evaluate((el) => el.setSelectionRange(0, 0));
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "can you ");

  // 10. An accepted suggestion can be undone, and what was typed before it as well
  await box.fill("");
  await page.keyboard.type("can you ");
  await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
  await page.evaluate(() => {
    window.__E2E__.inputs = 0;
    window.__E2E__.textarea.addEventListener("input", () => window.__E2E__.inputs++);
  });
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "can you add a unit");
  assert.equal(await page.evaluate(() => window.__E2E__.inputs), 1);
  const undone = [];
  for (let i = 0; i < 2; i++) {
    await page.keyboard.press("Control+z");
    undone.push(await box.inputValue());
  }
  assert.equal(undone[0], "can you ");
  assert.notEqual(undone[1], "can you ");

  // 11. maxlength holds for accepted text
  await box.fill("");
  await box.evaluate((el) => (el.maxLength = 12));
  await page.keyboard.type("can you ");
  await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "can you add ");
  await box.fill("");
  await box.evaluate((el) => (el.maxLength = 8));
  await page.keyboard.type("can you ");
  await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
  await page.keyboard.press("Tab");
  await page.waitForTimeout(50);
  assert.equal(await box.inputValue(), "can you ");
  assert.equal(await ghost.textContent(), "");
  await box.evaluate((el) => el.removeAttribute("maxlength"));

  // 12. Nothing is accepted into a read-only textarea
  await box.fill("");
  await page.keyboard.type("can you ");
  await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
  await box.evaluate((el) => (el.readOnly = true));
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "can you ");
  await box.evaluate((el) => (el.readOnly = false));

  // 13. Without execCommand (jsdom, happy-dom) the text is still accepted
  await page.evaluate(() => (document.execCommand = undefined));
  await box.fill("");
  await page.keyboard.type("can you ");
  await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
  await page.keyboard.press("Tab");
  assert.equal(await box.inputValue(), "can you add a unit");

  // 14. destroy() unwraps overlay DOM cleanly
  await page.evaluate(() => window.__E2E__.attached.destroy());
  assert.equal(await page.locator("[data-ghost-prompt-wrapper]").count(), 0);
  assert.equal(await page.locator("#box").count(), 1);

  // 15. The overlay covers the textarea, whatever sets its width and margin, and attaching keeps the size
  /** Replaces the page's textarea by one with `style` that shows a suggestion for `value`. */
  const attachStyled = async (style, value = "can you ") => {
    await page.evaluate(
      async ([style, value]) => {
        window.__E2E__.attached.destroy();
        const host = document.getElementById("host");
        host.innerHTML = `<textarea id="box"></textarea>`;
        const textarea = host.firstElementChild;
        textarea.style.cssText = style;
        const { attachGhostPrompt, mockProvider } = window.__E2E__;
        window.__E2E__.sizeBefore = textarea.getBoundingClientRect().toJSON();
        const attached = attachGhostPrompt(textarea, {
          provider: mockProvider,
          history: { storageKey: null },
          debounceMs: 0,
          wordBoundaryDebounceMs: 0,
          turn1Mode: "normal",
        });
        Object.assign(window.__E2E__, { attached, textarea });
        await attached.loadModel();
        textarea.value = value;
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
      },
      [style, value],
    );
    await page.waitForFunction(() => document.querySelector("[data-ghost-prompt-text]")?.textContent === "add a unit");
  };
  const layout = () =>
    page.evaluate(() => {
      const { textarea, sizeBefore } = window.__E2E__;
      const rect = (el) => {
        const { x, y, width, height } = el.getBoundingClientRect();
        return [x, y, width, height].map(Math.round);
      };
      const before = [sizeBefore.width, sizeBefore.height].map(Math.round);
      return {
        before,
        textarea: rect(textarea),
        overlay: rect(document.querySelector("[data-ghost-prompt-backdrop]")),
      };
    });
  for (const style of ["", "width: 300px", "width: 50%", "margin: 30px", "width: 50%; box-sizing: border-box"]) {
    await attachStyled(style);
    const { before, textarea, overlay } = await layout();
    assert.deepEqual(overlay, textarea, style);
    assert.deepEqual(textarea.slice(2), before, style);
  }

  // 16. The ghost text is drawn over the background of the textarea, which stays as it is
  await attachStyled("background: rgb(255, 255, 255); color: rgb(0, 0, 0)");
  const inFront = await page.evaluate(() => {
    const { textarea } = window.__E2E__;
    const overlay = document.querySelector("[data-ghost-prompt-backdrop]");
    overlay.style.pointerEvents = "auto";
    const { x, y } = textarea.getBoundingClientRect();
    const top = document.elementFromPoint(x + 5, y + 5);
    overlay.style.pointerEvents = "none";
    return { background: getComputedStyle(textarea).backgroundColor, overlayOnTop: overlay.contains(top) };
  });
  assert.deepEqual(inFront, { background: "rgb(255, 255, 255)", overlayOnTop: true });

  // 17. The ghost text stays at the end of the text when a scrollbar makes the lines shorter
  for (const style of ["width: 300px", "width: 300px; padding: 3px 20px 9px 30px; border: 5px solid"]) {
    await attachStyled(style, `${"one two three four five six seven ".repeat(12)}can you `);
    const scroll = await page.evaluate(() => {
      const { textarea } = window.__E2E__;
      const overlay = document.querySelector("[data-ghost-prompt-backdrop]");
      document.querySelector("[data-ghost-prompt-text]").textContent = "";
      const lineWidth = (el) => {
        const { paddingLeft, paddingRight } = getComputedStyle(el);
        return el.clientWidth - Number.parseFloat(paddingLeft) - Number.parseFloat(paddingRight);
      };
      return {
        bar: textarea.offsetWidth - textarea.clientWidth - 2 * textarea.clientLeft,
        overlay: [lineWidth(overlay), overlay.scrollHeight],
        textarea: [lineWidth(textarea), textarea.scrollHeight],
      };
    });
    assert.ok(scroll.bar > 0, "this browser has no classic scrollbars");
    assert.deepEqual(scroll.overlay, scroll.textarea, style);
  }

  // 18. Attaching and destroy() keep focus, selection and scroll position
  const states = await page.evaluate(() => {
    const { attached, attachGhostPrompt, mockProvider } = window.__E2E__;
    attached.destroy();
    const host = document.getElementById("host");
    host.innerHTML = `<textarea id="box"></textarea>`;
    const textarea = host.firstElementChild;
    textarea.value = "one\n".repeat(30);
    textarea.focus();
    textarea.setSelectionRange(4, 7);
    textarea.scrollTop = 40;
    const state = () => [
      document.activeElement === textarea,
      textarea.selectionStart,
      textarea.selectionEnd,
      textarea.scrollTop,
    ];
    const next = attachGhostPrompt(textarea, { provider: mockProvider, history: false });
    const states = [state()];
    next.destroy();
    states.push(state());
    return states;
  });
  assert.deepEqual(states, [
    [true, 4, 7, 40],
    [true, 4, 7, 40],
  ]);

  console.log("Playwright DOM E2E (18 scenarios): OK");
} finally {
  await browser.close();
  server.close();
}

import { GhostPromptStore } from "../src/index.js";
import { attachGhostPrompt } from "../src/dom.js";
import { WebGpuWorkerProvider } from "../src/webgpu.js";
import { mountCodeMirror } from "./cm-entry.js";

interface DemoScenario {
  text: string;
  hints: string[];
}

const SCENARIOS: Record<string, DemoScenario> = {
  "en-auth": {
    text: "I fixed the token refresh race condition in `src/auth.ts` by deduplicating concurrent refresh calls with a shared in-flight promise.",
    hints: ["src/auth.ts", "test/auth.test.ts", "refreshToken()"],
  },
  "de-deploy": {
    text: "Es gibt drei Deployment-Optionen: lokal per llama-server mit Vulkan, im Browser über WebGPU mit transformers.js, oder auf einem GPU-Server mit vLLM.",
    hints: ["llama-server", "transformers.js", "vLLM"],
  },
  "en-mem": {
    text: "WebGPU buffers for past_key_values are not automatically garbage-collected by JavaScript.",
    hints: ["src/webgpu-worker.ts", "DynamicCache.dispose()"],
  },
  none: { text: "", hints: [] },
};

const presetEl = document.getElementById("preset") as HTMLSelectElement;
const editorModeEl = document.getElementById("editorMode") as HTMLSelectElement;
const loadBtn = document.getElementById("loadBtn") as HTMLButtonElement;
const clearBtn = document.getElementById("clearBtn") as HTMLButtonElement;
const statusEl = document.getElementById("status") as HTMLSpanElement;
const scenarioEl = document.getElementById("scenario") as HTMLSelectElement;
const assistantBox = document.getElementById("assistantBox") as HTMLDivElement;
const cmHost = document.getElementById("cmHost") as HTMLDivElement;
const taHost = document.getElementById("taHost") as HTMLDivElement;
const promptEl = document.getElementById("prompt") as HTMLTextAreaElement;
const submitBtn = document.getElementById("submitBtn") as HTMLButtonElement;

function createProvider(preset: string): WebGpuWorkerProvider {
  return new WebGpuWorkerProvider({
    model: preset,
    createWorker: () => new Worker(new URL("./worker.bundle.mjs", import.meta.url), { type: "module" }),
  });
}

function currentContext() {
  const sc = SCENARIOS[scenarioEl.value] ?? SCENARIOS.none;
  return {
    tail: sc.text ? [{ role: "assistant" as const, text: sc.text }] : [],
    hints: sc.hints,
  };
}

function updateScenario() {
  const sc = SCENARIOS[scenarioEl.value] ?? SCENARIOS.none;
  assistantBox.style.display = sc.text ? "block" : "none";
  assistantBox.textContent = sc.text
    ? `Context: ${sc.hints.join(", ")}\nAssistant: ${sc.text}`
    : "";
}

const store = new GhostPromptStore({
  provider: createProvider(presetEl.value),
});

scenarioEl.addEventListener("change", () => {
  updateScenario();
  const ctx = currentContext();
  void store.prewarm(ctx.tail, ctx.hints);
});
updateScenario();

store.subscribe(() => {
  const snap = store.getSnapshot();
  if (snap.providerState === "loading") {
    const pct = snap.loadProgress?.progress ? `${Math.round(snap.loadProgress.progress)}%` : "…";
    statusEl.textContent = `Downloading ${snap.loadProgress?.file ?? ""} ${pct}`;
  } else if (snap.providerState === "ready") {
    const lat = snap.lastLatencyMs != null ? ` · ${snap.lastLatencyMs}ms (${snap.source})` : "";
    statusEl.textContent = `WebGPU ready${lat}`;
  } else if (snap.providerState === "unsupported") {
    statusEl.textContent = `History-only (${snap.support?.reason ?? "No WebGPU"})`;
    loadBtn.disabled = true;
  } else if (snap.providerState === "error") {
    statusEl.textContent = `Error: ${snap.error}`;
  }
});

const cm = mountCodeMirror(cmHost, {
  store,
  getConversationTail: () => currentContext().tail,
  getContextHints: () => currentContext().hints,
});

attachGhostPrompt(promptEl, {
  store,
  getConversationTail: () => currentContext().tail,
  getContextHints: () => currentContext().hints,
});

function syncEditorMode() {
  store.dismiss();
  const isCm = editorModeEl.value === "codemirror";
  cmHost.style.display = isCm ? "block" : "none";
  taHost.style.display = isCm ? "none" : "block";
  if (isCm) cm.view.focus();
  else promptEl.focus();
}
editorModeEl.addEventListener("change", syncEditorMode);

const supported = await store.checkSupport();
if (supported) {
  statusEl.textContent = "WebGPU available (click Enable to load)";
}

presetEl.addEventListener("change", async () => {
  store.setProvider(createProvider(presetEl.value));
  const ok = await store.checkSupport();
  loadBtn.disabled = !ok;
  if (ok) statusEl.textContent = "WebGPU available (click Enable to load)";
});

loadBtn.addEventListener("click", async () => {
  loadBtn.disabled = true;
  const ok = await store.loadModel();
  loadBtn.disabled = false;
  if (ok) {
    const ctx = currentContext();
    void store.prewarm(ctx.tail, ctx.hints);
  }
  if (editorModeEl.value === "codemirror") cm.view.focus();
  else promptEl.focus();
});

clearBtn.addEventListener("click", async () => {
  await store.clearCache();
  statusEl.textContent = "Cache cleared";
});

submitBtn.addEventListener("click", () => {
  const isCm = editorModeEl.value === "codemirror";
  const val = isCm ? cm.getValue() : promptEl.value;
  if (!val.trim()) return;
  store.recordPrompt(val);
  if (isCm) {
    cm.setValue("");
    cm.view.focus();
  } else {
    promptEl.value = "";
    promptEl.focus();
  }
});

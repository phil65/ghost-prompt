import assert from "node:assert/strict";
import test from "node:test";
import {
  GhostPromptStore,
  MODEL_PRESETS,
  PromptCompleter,
  PromptHistory,
  computeHealPlan,
  formatPromptContext,
  trimCompletion,
} from "../dist/index.js";
import { OpenAICompatibleProvider } from "../dist/openai.js";
import { WebGpuWorkerProvider, resolveModelId } from "../dist/webgpu.js";

test("Node ESM smoke test across zero-dep exports", async () => {
  assert.equal(resolveModelId("quality"), MODEL_PRESETS.quality.modelId);
  assert.equal(
    formatPromptContext("add ", [{ role: "assistant", text: "Done." }]),
    "Assistant: Done.\n\nUser: add ",
  );
  assert.equal(trimCompletion("unit test?\nAssistant: ok"), "unit test?");

  const plan = computeHealPlan([1, 2, 3], (ids) => ids.map((i) => ["", "a", " mem", "o"][i]).join(""));
  assert.equal(plan?.tail, " memo");

  const hist = new PromptHistory({ storageKey: null });
  hist.record("commit and push");
  const completer = new PromptCompleter({ history: { storageKey: null } });
  completer.recordPrompt("commit and push");
  const res = await completer.complete({ prefix: "commit " });
  assert.equal(res.text, "and push");

  const store = new GhostPromptStore({ history: { storageKey: null } });
  await store.dispose();

  const openai = new OpenAICompatibleProvider({ baseUrl: "http://127.0.0.1:8080", model: "test" });
  assert.equal((await openai.isSupported()).supported, true);

  const webgpu = new WebGpuWorkerProvider({ model: "fast" });
  assert.equal((await webgpu.isSupported()).supported, false);
});

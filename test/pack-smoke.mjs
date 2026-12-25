import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, "..");

const workDir = mkdtempSync(join(tmpdir(), "ghost-prompt-pack-smoke-"));
let tarballPath = "";

try {
  // 1. Pack actual npm tarball
  const packOut = execFileSync("npm", ["pack", "--json"], {
    cwd: rootDir,
    encoding: "utf8",
  });
  const [{ filename }] = JSON.parse(packOut);
  tarballPath = resolve(rootDir, filename);
  console.log(`Packed ${filename}`);

  // 2. Install into isolated external consumer project (zero optional peer deps installed)
  const consumerDir = join(workDir, "consumer");
  execFileSync("mkdir", ["-p", consumerDir]);
  writeFileSync(
    join(consumerDir, "package.json"),
    JSON.stringify(
      {
        name: "ghost-prompt-consumer-smoke",
        private: true,
        type: "module",
        dependencies: {
          "ghost-prompt": `file:${tarballPath}`,
        },
      },
      null,
      2,
    ),
  );
  execFileSync("npm", ["install", "--no-audit", "--no-fund"], {
    cwd: consumerDir,
    stdio: "pipe",
  });

  // 3. External TypeScript typecheck under NodeNext AND Bundler with skipLibCheck: false
  const consumerTs = `
import {
  GhostPromptStore,
  MODEL_PRESETS,
  PromptCompleter,
  PromptHistory,
  checkWebGpuSupport,
  computeHealPlan,
  discoverHuggingFaceModels,
  extractNextWord,
  fetchModelCatalog,
  formatPromptContext,
  sliceTypeahead,
  trimCompletion,
  type CompletionProvider,
  type CompletionRequest,
  type CompletionResult,
  type GhostPromptSnapshot,
} from "ghost-prompt";
import { WebGpuWorkerProvider, resolveModelId } from "ghost-prompt/webgpu";
import { OpenAICompatibleProvider } from "ghost-prompt/openai";
import { attachGhostPrompt } from "ghost-prompt/dom";

export const check = {
  GhostPromptStore,
  MODEL_PRESETS,
  PromptCompleter,
  PromptHistory,
  checkWebGpuSupport,
  computeHealPlan,
  discoverHuggingFaceModels,
  extractNextWord,
  fetchModelCatalog,
  formatPromptContext,
  sliceTypeahead,
  trimCompletion,
  WebGpuWorkerProvider,
  resolveModelId,
  OpenAICompatibleProvider,
  attachGhostPrompt,
};
export type P = CompletionProvider;
export type Req = CompletionRequest;
export type Res = CompletionResult;
export type Snap = GhostPromptSnapshot;
`;
  writeFileSync(join(consumerDir, "check.ts"), consumerTs);

  const tscBin = resolve(rootDir, "node_modules/.bin/tsc");
  for (const mode of ["NodeNext", "Bundler"]) {
    const cfg = {
      compilerOptions: {
        target: "ES2022",
        module: mode === "NodeNext" ? "NodeNext" : "ESNext",
        moduleResolution: mode,
        lib: ["ES2022", "DOM"],
        strict: true,
        skipLibCheck: false,
        noEmit: true,
      },
      include: ["check.ts"],
    };
    const cfgPath = join(consumerDir, `tsconfig.${mode}.json`);
    writeFileSync(cfgPath, JSON.stringify(cfg, null, 2));
    execFileSync(tscBin, ["-p", cfgPath], { cwd: consumerDir, stdio: "inherit" });
    console.log(`External TS check (${mode}, skipLibCheck=false): OK`);
  }

  // 4. Runtime import smoke from packed tarball in Node
  const runtimeCheck = `
import assert from "node:assert/strict";
import { PromptCompleter, MODEL_PRESETS } from "ghost-prompt";
import { OpenAICompatibleProvider } from "ghost-prompt/openai";
import { resolveModelId } from "ghost-prompt/webgpu";

assert.equal(resolveModelId("quality"), MODEL_PRESETS.quality.modelId);
const c = new PromptCompleter({ history: { storageKey: null } });
c.recordPrompt("run pytest and push");
const r = await c.complete({ prefix: "run py" });
assert.equal(r.text, "test and push");
assert.equal(typeof OpenAICompatibleProvider, "function");
console.log("Packed runtime smoke: OK");
`;
  writeFileSync(join(consumerDir, "runtime.mjs"), runtimeCheck);
  execFileSync("node", ["runtime.mjs"], { cwd: consumerDir, stdio: "inherit" });

  // 5. The README's one-line worker file keeps the worker: its bare import must not be tree-shaken
  writeFileSync(join(consumerDir, "ghost.worker.ts"), 'import "ghost-prompt/webgpu/worker";\n');
  execFileSync(
    "bun",
    [
      "build",
      "ghost.worker.ts",
      "--outfile=ghost.worker.mjs",
      "--target=browser",
      "--format=esm",
      "--external=@huggingface/transformers",
    ],
    { cwd: consumerDir, stdio: "pipe" },
  );
  assert.match(readFileSync(join(consumerDir, "ghost.worker.mjs"), "utf8"), /onmessage/);
  console.log("Bundled worker smoke: OK");
} finally {
  if (tarballPath) rmSync(tarballPath, { force: true });
  rmSync(workDir, { recursive: true, force: true });
}

# ghost-prompt — Agent Guide

Standalone TypeScript package for in-browser WebGPU and local-LLM ghost-text prompt/prose autocompletion.

## Structure

- `src/index.ts` — Zero-dependency core (`PromptCompleter`, `GhostPromptStore`, `PromptHistory`, `checkWebGpuSupport`, `computeHealPlan`, `formatPromptContext`, `trimCompletion`, `MODEL_PRESETS`).
- `src/webgpu.ts` — Zero-dependency worker client (`WebGpuWorkerProvider`).
- `src/webgpu-worker.ts` — Browser Web Worker running `@huggingface/transformers` v4 (`LogitsProcessor` token healing + exact logprobs + streaming + `InterruptableStoppingCriteria`).
- `src/openai.ts` — Zero-dependency HTTP provider (`/v1/completions` and `llama-server` `/infill`).
- `src/dom.ts` — Zero-dependency vanilla `<textarea>` mirror-overlay enhancer (`attachGhostPrompt`).
- `src/codemirror.ts` — CodeMirror 6 `Decoration.widget` extension (`createGhostPromptExtension` / `ghostPrompt`; optional peers `@codemirror/state` + `@codemirror/view`).
- `src/react.ts` — React 18/19 `useGhostPrompt` hook (`useSyncExternalStore`) + `<GhostTextarea />`.
- `demo/` — Local interactive demo (`bun run demo`) with live CodeMirror 6 vs. `<textarea>` switcher.

## Verification

```bash
ONNXRUNTIME_NODE_INSTALL_CUDA=skip bun install
bun run test:all   # fmt:check + lint + build + typecheck + bun test + node smoke + npm pack external TS check + e2e
bun run fmt        # bun fmt; typecheck is bun check, tsc only builds dist/ and plays the consumer in test:pack
```

## Key Invariants

- Keep core (`ghost-prompt`), `./webgpu`, `./openai`, and `./dom` **zero-dependency** so `test:pack` passes with `skipLibCheck: false` under both `NodeNext` and `Bundler` without any optional peer deps installed.
- Never hold persistent GPU buffers across calls in `src/webgpu-worker.ts`: static turn-boundary
  snapshots are read once into plain CPU `TypedArray`s (~3.6 MB for 300 tokens on LFM2-700M),
  cloned into a fresh `DynamicCache` per completion, and explicitly `.dispose()`d in `finally`
  (verified flat GPU RSS across 60 rapid cancel cycles and 65% faster on 300-token contexts).
- Always `await navigator.gpu?.requestAdapter()` in capability checks (never trust `"gpu" in navigator` alone).

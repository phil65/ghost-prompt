# ghost-prompt — Agent Guide

Standalone TypeScript package for in-browser WebGPU and local-LLM ghost-text prompt/prose autocompletion.

## Structure

- `src/index.ts` — Zero-dependency core (`PromptCompleter`, `GhostPromptStore`, `PromptHistory`, `checkWebGpuSupport`, `computeHealPlan`, `formatPromptContext`, `trimCompletion`, `MODEL_PRESETS`).
- `src/webgpu.ts` — Zero-dependency worker client (`WebGpuWorkerProvider`).
- `src/webgpu-worker.ts` — Browser Web Worker running `@huggingface/transformers` v4 (`LogitsProcessor` token healing + exact logprobs + streaming + `InterruptableStoppingCriteria`).
- `src/openai.ts` — Zero-dependency HTTP provider (`/v1/completions` and `llama-server` `/infill`).
- `src/dom.ts` — Zero-dependency vanilla `<textarea>` mirror-overlay enhancer (`attachGhostPrompt`).
- `src/react.ts` — React 18/19 `useGhostPrompt` hook (`useSyncExternalStore`) + `<GhostTextarea />`.
- `demo/` — Local interactive demo (`bun run demo`).

## Verification

```bash
ONNXRUNTIME_NODE_INSTALL_CUDA=skip bun install
bun run test:all   # build + typecheck + bun test + node smoke + npm pack external TS check
```

## Key Invariants

- Keep core (`ghost-prompt`), `./webgpu`, `./openai`, and `./dom` **zero-dependency** so `test:pack` passes with `skipLibCheck: false` under both `NodeNext` and `Bundler` without any optional peer deps installed.
- Never keep `past_key_values` alive across calls in `src/webgpu-worker.ts` unless explicitly disposing every replaced GPU tensor; letting `transformers.js` v4 auto-dispose keeps WebGPU VRAM completely flat across rapid cancel cycles.
- Always `await navigator.gpu?.requestAdapter()` in capability checks (never trust `"gpu" in navigator` alone).

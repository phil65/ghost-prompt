# ghost-prompt

Zero-dependency core for in-browser **WebGPU** and **local-LLM** ghost-text prompt & prose autocompletion.

**[Try the live WebGPU demo → https://phil65.github.io/ghost-prompt/](https://phil65.github.io/ghost-prompt/)** *(runs 100% locally in your browser; CodeMirror 6 & `<textarea>`)*

Designed for AI chat composers, agent UIs, and writing tools that want Gmail Smart Compose / Copilot-style inline ghost text with:
- **Zero server inference cost & zero network RTT** on WebGPU desktops (`LFM2-700M` / `LFM2-350M` via `@huggingface/transformers` v4 in a Web Worker)
- **Static turn-boundary KV/conv caching (`prewarm()`)** cutting 300-token WebGPU latency by **65%** (`1,831 ms → 633 ms`) with **zero VRAM leaks** across rapid cancel cycles
- **Instant (`0 ms`) frequency × recency local prompt-history fallback** when WebGPU isn't available (mobile, headless, or Linux browsers without Vulkan)
- **Pluggable HTTP backend** (`ghost-prompt/openai`) with SSE `stream: true` for local `llama-server`, Ollama, `vLLM`, or `SGLang` (including `/infill` FIM)
- **Framework-agnostic core** + CodeMirror 6 (`ghost-prompt/codemirror`), React 18/19 (`ghost-prompt/react`), and vanilla DOM (`ghost-prompt/dom`)

---

## Install

```bash
npm install ghost-prompt
# Optional: for in-browser WebGPU inference
npm install @huggingface/transformers
```

Core (`ghost-prompt`), `ghost-prompt/dom`, `ghost-prompt/openai`, and `ghost-prompt/webgpu` have **zero runtime dependencies**.

---

## Subpath Exports

| Import | Purpose | Optional Peer |
| :--- | :--- | :--- |
| `ghost-prompt` | Core engine (`PromptCompleter`, `GhostPromptStore`, `PromptHistory`, `checkWebGpuSupport`, `computeHealPlan`, `splitPromptContext`, `fetchModelCatalog`, `discoverHuggingFaceModels`, `MODEL_PRESETS`) | None |
| `ghost-prompt/webgpu` | `WebGpuWorkerProvider` (Web Worker lifecycle, progress, streaming, `prewarm()`, Cache Storage) | None |
| `ghost-prompt/webgpu/worker` | Web Worker runtime (`LogitsProcessor` word-boundary healing, exact logprobs, CPU-snapshot turn cache, cooperative cancel) | `@huggingface/transformers >= 4` |
| `ghost-prompt/openai` | `OpenAICompatibleProvider` (SSE `stream: true` `/v1/completions` and `llama-server` `/infill`) | None |
| `ghost-prompt/codemirror` | `createGhostPromptExtension()` / `ghostPrompt()` native CodeMirror 6 `Decoration.widget` extension | `@codemirror/state >= 6`, `@codemirror/view >= 6` |
| `ghost-prompt/react` | `useGhostPrompt()` hook (`useSyncExternalStore`, StrictMode-safe, IME-guarded) + `<GhostTextarea />` | `react >= 18` |
| `ghost-prompt/dom` | `attachGhostPrompt(textarea, opts)` vanilla DOM mirror-overlay enhancer (IME-guarded) | None |

---

## Quickstart

### 1. CodeMirror 6 (`ghost-prompt/codemirror`) — Cleanest Ghost-Text UX

```ts
import { EditorState } from "@codemirror/state";
import { EditorView } from "@codemirror/view";
import { createGhostPromptExtension } from "ghost-prompt/codemirror";
import { WebGpuWorkerProvider } from "ghost-prompt/webgpu";

const ghost = createGhostPromptExtension({
  provider: new WebGpuWorkerProvider({
    model: "quality", // LFM2-700M (~496 MB) or "fast" (LFM2-350M, ~255 MB)
    createWorker: () =>
      new Worker(new URL("./ghost.worker.ts", import.meta.url), { type: "module" }),
  }),
  getConversationTail: () => currentMessages.slice(-2),
  getContextHints: () => ["src/auth.ts", "test/auth.test.ts"],
});

const view = new EditorView({
  state: EditorState.create({ doc: "", extensions: [ghost.extension] }),
  parent: document.getElementById("editor")!,
});

// Call once user opts in; call ghost.prewarm() whenever the assistant finishes replying
await ghost.loadModel();
await ghost.prewarm();
```

### 2. React (`useGhostPrompt` + `<GhostTextarea />`)

```tsx
import { useMemo, useState } from "react";
import { GhostTextarea, useGhostPrompt } from "ghost-prompt/react";
import { WebGpuWorkerProvider } from "ghost-prompt/webgpu";

export function ChatComposer({ messages }: { messages: Array<{ role: "user" | "assistant"; text: string }> }) {
  const [value, setValue] = useState("");

  const provider = useMemo(
    () =>
      new WebGpuWorkerProvider({
        model: "quality",
        createWorker: () =>
          new Worker(new URL("./ghost.worker.ts", import.meta.url), { type: "module" }),
      }),
    [],
  );

  const ghost = useGhostPrompt({
    value,
    onChange: setValue,
    provider,
    conversationTail: messages.slice(-2),
  });

  return (
    <div>
      {ghost.providerState === "idle" && (
        <button onClick={() => ghost.loadModel()}>Enable Local Autocomplete (~496 MB)</button>
      )}
      <GhostTextarea
        value={value}
        onChange={setValue}
        suggestion={ghost.suggestion}
        onKeyDown={ghost.onKeyDown}
        onCompositionStart={ghost.onCompositionStart}
        onCompositionEnd={ghost.onCompositionEnd}
        placeholder="Type a follow-up prompt…"
      />
    </div>
  );
}
```

### 3. Vanilla DOM (`attachGhostPrompt`) + Local `llama-server`

```ts
import { attachGhostPrompt } from "ghost-prompt/dom";
import { OpenAICompatibleProvider } from "ghost-prompt/openai";

const attached = attachGhostPrompt(document.querySelector("textarea")!, {
  provider: new OpenAICompatibleProvider({
    baseUrl: "http://127.0.0.1:8080", // llama-server / Ollama / vLLM
    model: "lfm2-700m",
    // stream: true is enabled by default for progressive ghost text
  }),
  getConversationTail: () => currentMessages.slice(-2),
});

await attached.loadModel();
```

Keyboard shortcuts across all adapters:
- `Tab`: accept full ghost suggestion (and immediately pre-fetch the next chunk on non-terminal phrases)
- `Alt+ArrowRight` or `Ctrl+ArrowRight`: accept next word
- `Alt+]` / `Alt+[`: cycle through alternative predictions when `maxCandidates > 1` (opt-in; default `1`)
- `Escape`: dismiss suggestion

### Opt-in Multi-Candidate Predictions (`maxCandidates`)

Single-prediction inline ghost text (`maxCandidates: 1`) is the default. To generate multiple distinct completions in one batched pass (shared prefill + top-K first-token branching on WebGPU, `n > 1` on OpenAI-compatible HTTP endpoints, and top-K prefix matches from `PromptHistory`):

```ts
const ghost = createGhostPromptExtension({
  provider,
  maxCandidates: 3, // default: 1
});
```

- **Zero-flicker multi-candidate typeahead:** if you keep typing characters that match candidate #2 or #3 instead of #1, the store switches to that candidate in `0 ms` with no new model call.
- **Inline cycling:** press `Alt+]` / `Alt+[` (or call `nextCandidate()` / `prevCandidate()`) to cycle through `snapshot.candidates` (`snapshot.activeIndex` tracks the active index so you can render a `1/3` indicator or custom picker UI).

---

## Bundler Worker Setup (Vite, Next.js, Bun)

Create a 1-line worker file in your app (`src/ghost.worker.ts`):

```ts
import "ghost-prompt/webgpu/worker";
```

Then instantiate it with your bundler's standard worker syntax:

- **Vite (5/6+):**
  ```ts
  import GhostWorker from "./ghost.worker.ts?worker";
  const provider = new WebGpuWorkerProvider({ createWorker: () => new GhostWorker() });
  ```
- **Next.js (App Router, client component):**
  ```ts
  const provider = new WebGpuWorkerProvider({
    createWorker: () => new Worker(new URL("./ghost.worker.ts", import.meta.url), { type: "module" }),
  });
  ```
- **Bun (`Bun.build`):**
  ```bash
  bun build src/ghost.worker.ts --outfile public/ghost.worker.mjs --target browser --format esm --minify
  ```
  ```ts
  const provider = new WebGpuWorkerProvider({
    createWorker: () => new Worker("/ghost.worker.mjs", { type: "module" }),
  });
  ```

No `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` headers are required.

---

## Interactive Demo

Try the hosted demo at **[phil65.github.io/ghost-prompt](https://phil65.github.io/ghost-prompt/)**, or run it locally (with both **CodeMirror 6** and **`<textarea>`** on a shared WebGPU model):

```bash
bun run demo
# Open http://localhost:4173 in a WebGPU-enabled desktop browser
```

---

## Benchmarked WebGPU Model Presets

All presets point to verified ungated (`gated=False`) Hugging Face `onnx-community` repos:

| Preset | Model | Download (`q4f16`) | Languages | Chrome WebGPU (Radeon 780M iGPU) |
| :--- | :--- | ---: | :--- | :--- |
| `"quality"` *(default)* | `onnx-community/LFM2-700M-ONNX` | ~496 MB | EN, DE, multilingual | ~428 ms / 8 tok (65% faster w/ turn cache on 300-tok ctx) · 291 MB GPU RSS · 3.95 s warm reload |
| `"fast"` | `onnx-community/LFM2-350M-ONNX` | ~255 MB | EN, DE, multilingual | ~335 ms / 8 tok · 267 MB GPU RSS |
| `"english"` | `onnx-community/SmolLM2-360M-Instruct-ONNX` | ~272 MB | EN | Strong English prompt/prose |
| `"coder-fim"` | `onnx-community/Qwen2.5-Coder-0.5B-ONNX` | ~478 MB | Code, EN | Native FIM (`~2×` RAM of LFM2) |

### Dynamic Model Catalog & Live HF Discovery

- **Verified remote catalog:** `fetchModelCatalog()` fetches [`https://phil65.github.io/ghost-prompt/models.json`](https://phil65.github.io/ghost-prompt/models.json) (updated via a weekly smoke-tested GitHub Actions workflow) and falls back cleanly to bundled `MODEL_PRESETS` when offline.
- **Experimental HF browse:** `discoverHuggingFaceModels({ maxDownloadMb: 750 })` queries the public CORS-enabled Hugging Face API for ungated, text-only, `q4f16`/`q4` ONNX models within your download budget (used by the **Browse HF…** button in the live demo).

---

## Key Engineering Details

1. **Word-boundary token healing with step-down fallback:** `computeHealPlan` backs up to the word boundary (fixing trailing spaces like `"commit and "` and multi-token fragments like `"prevent memo"` → `[" mem", "o"]`) via a top-512 logit scan (`< 2 ms`), stepping down to single-token healing for compound words (`"Rückm"` → `"eldung!"`).
2. **Static turn-boundary CPU-snapshot cache:** `splitPromptContext` ends the static prefix cleanly at `"User:"` (no trailing space so BPE merges stay aligned). The worker prefills once into ~3.6 MB of plain CPU `TypedArray`s (zero persistent GPU buffers), clones per keystroke, and explicitly `.dispose()`s in `finally` — verified flat GPU RSS across 60 rapid cancel cycles.
3. **Adaptive debounce + post-accept chaining + zero-flicker typeahead:** `70 ms` after trailing whitespace vs. `180 ms` mid-word, `0 ms` follow-up pre-fetch after non-terminal `Tab`/`Alt+→` accepts, and `0 ms` client-side slicing while typing along an active suggestion.
4. **Honest WebGPU detection:** `checkWebGpuSupport()` awaits `navigator.gpu.requestAdapter()`, guards mobile devices against tab OOMs, and chooses `q4f16` when `shader-f16` is present (`q4` otherwise).

## License

Apache-2.0

# ghost-prompt

Zero-dependency core for in-browser **WebGPU** and **local-LLM** ghost-text prompt & prose autocompletion.

Designed for AI chat composers, agent UIs, and writing tools that want Gmail Smart Compose / Copilot-style inline ghost text with:
- **Zero server inference cost & zero network RTT** on WebGPU desktops (`LFM2-700M` / `LFM2-350M` via `@huggingface/transformers` v4 in a Web Worker)
- **Zero WebGPU VRAM leaks** verified across rapid keystroke cancel cycles
- **Instant (`0 ms`) local prompt-history fallback** when WebGPU isn't available (mobile, headless, or Linux browsers without Vulkan)
- **Pluggable HTTP backend** (`ghost-prompt/openai`) for local `llama-server`, Ollama, `vLLM`, or `SGLang` (including `/infill` FIM)
- **Framework-agnostic core** + React 18/19 hook (`ghost-prompt/react`) and vanilla DOM enhancer (`ghost-prompt/dom`)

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
| `ghost-prompt` | Core engine (`PromptCompleter`, `GhostPromptStore`, `PromptHistory`, `checkWebGpuSupport`, `computeHealPlan`, `MODEL_PRESETS`) | None |
| `ghost-prompt/webgpu` | `WebGpuWorkerProvider` (manages Web Worker lifecycle, progress, streaming, Cache Storage) | None |
| `ghost-prompt/webgpu/worker` | Web Worker runtime (`LogitsProcessor` word-boundary token healing, exact logprobs, streaming, cooperative cancel) | `@huggingface/transformers >= 4` |
| `ghost-prompt/openai` | `OpenAICompatibleProvider` (`/v1/completions` and `llama-server` `/infill` with logprob gating) | None |
| `ghost-prompt/react` | `useGhostPrompt()` hook (`useSyncExternalStore`, StrictMode-safe) + `<GhostTextarea />` | `react >= 18` |
| `ghost-prompt/dom` | `attachGhostPrompt(textarea, opts)` vanilla DOM mirror-overlay enhancer | None |

---

## Quickstart

### 1. React (`useGhostPrompt` + `<GhostTextarea />`)

```tsx
import { useMemo, useState } from "react";
import { GhostTextarea, useGhostPrompt } from "ghost-prompt/react";
import { WebGpuWorkerProvider } from "ghost-prompt/webgpu";

export function ChatComposer({ messages }: { messages: Array<{ role: "user" | "assistant"; text: string }> }) {
  const [value, setValue] = useState("");

  const provider = useMemo(
    () =>
      new WebGpuWorkerProvider({
        model: "quality", // LFM2-700M (~496 MB) or "fast" (LFM2-350M, ~255 MB)
        createWorker: () =>
          new Worker(new URL("ghost-prompt/webgpu/worker", import.meta.url), { type: "module" }),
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
        placeholder="Type a follow-up prompt…"
      />
    </div>
  );
}
```

Keyboard shortcuts:
- `Tab`: accept full ghost suggestion
- `Alt+ArrowRight` or `Ctrl+ArrowRight`: accept next word
- `Escape`: dismiss suggestion

### 2. Vanilla DOM (`attachGhostPrompt`)

```ts
import { attachGhostPrompt } from "ghost-prompt/dom";
import { OpenAICompatibleProvider } from "ghost-prompt/openai";

const attached = attachGhostPrompt(document.querySelector("textarea")!, {
  provider: new OpenAICompatibleProvider({
    baseUrl: "http://127.0.0.1:8080", // local llama-server
    model: "lfm2-700m",
  }),
  getConversationTail: () => currentMessages.slice(-2),
});

await attached.loadModel();
```

### 3. Local Demo

```bash
bun run demo
# Open http://localhost:4173 in a WebGPU-enabled desktop browser
```

---

## Benchmarked WebGPU Model Presets

All presets point to verified ungated (`gated=False`) Hugging Face `onnx-community` repos:

| Preset | Model | Download (`q4f16`) | Languages | Chrome WebGPU (Radeon 780M iGPU) |
| :--- | :--- | ---: | :--- | :--- |
| `"quality"` *(default)* | `onnx-community/LFM2-700M-ONNX` | ~496 MB | EN, DE, multilingual | ~428 ms / 8 tok · 291 MB GPU RSS · 3.95 s warm reload |
| `"fast"` | `onnx-community/LFM2-350M-ONNX` | ~255 MB | EN, DE, multilingual | ~335 ms / 8 tok · 267 MB GPU RSS |
| `"english"` | `onnx-community/SmolLM2-360M-Instruct-ONNX` | ~272 MB | EN | Strong English prompt/prose |
| `"coder-fim"` | `onnx-community/Qwen2.5-Coder-0.5B-ONNX` | ~478 MB | Code, EN | Native FIM (`~2×` RAM of LFM2) |

---

## Why It Works (Key Engineering Details)

1. **Word-boundary token healing with step-down fallback:** BPE tokenizers break badly on trailing spaces (`"commit and "`) and multi-token partial words (`"prevent memo"` → `[" mem", "o"]`). `computeHealPlan` backs up to the word boundary and constrains step 0 via a fast top-512 logit scan (`< 2 ms`), stepping down to single-token healing for compound words (`"Rückm"` → `[" Rück", "m"]` → `"eldung!"`).
2. **Two-tier confidence gating:** On Turn 2+ (with conversation context), completions use `Assistant: ...\n\nUser: <draft>` framing (without special chat-template tokens) and normal thresholds (`p0 >= 0.30`, `geoMeanP >= 0.35`). On Turn 1 (empty chat), local prompt history runs first at `0 ms`, and the model requires stricter confidence (`p0 >= 0.55`, `geoMeanP >= 0.50`, `maxTokens = 5`) to suppress generic boilerplate.
3. **Zero-flicker prefix typeahead:** Typing characters that match the active suggestion slices the ghost text in `0 ms` without cancelling or re-invoking the model.
4. **Honest WebGPU detection:** `checkWebGpuSupport()` actually awaits `navigator.gpu.requestAdapter()` (avoiding false positives on Linux Chrome without Vulkan), guards mobile devices against tab OOMs, and selects `q4f16` when `shader-f16` is present (`q4` otherwise).

## License

Apache-2.0

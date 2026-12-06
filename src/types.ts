export interface ConversationTurn {
  role: "user" | "assistant";
  text: string;
}

export interface LoadProgress {
  status: "initiate" | "progress" | "done" | "ready";
  file?: string;
  loaded?: number;
  total?: number;
  progress?: number;
}

export interface SupportStatus {
  supported: boolean;
  reason?: string;
  details?: {
    gpuAvailable?: boolean;
    shaderF16?: boolean;
    mobile?: boolean;
    recommendedDtype?: "q4f16" | "q4";
    adapterVendor?: string;
    adapterArchitecture?: string;
  };
}

export interface CompletionPartial {
  text: string;
  p0: number;
  geoMeanP: number;
  tokensGenerated: number;
}

export interface CompletionCandidate {
  text: string;
  p0: number;
  geoMeanP: number;
  source: "history" | "model";
}

export interface CompletionRequest {
  /** Text typed so far (before the cursor), or full framed prompt when sent to a provider. */
  prefix: string;
  /**
   * Optional static leading slice of `prefix` ending on a clean token boundary (no trailing space),
   * e.g. `"Context: ...\n\nAssistant: ...\n\nUser:"`. Providers that support prefix KV caching
   * (such as `WebGpuWorkerProvider`) can prefill this once per turn and reuse it across keystrokes.
   */
  staticPrefix?: string;
  /** Optional text after the cursor (used by FIM-capable providers). */
  suffix?: string;
  /** Recent conversation turns for Turn 2+ context-aware prompt completion. */
  conversationTail?: ConversationTurn[];
  /** Optional workspace/entity hints (e.g. active filenames, symbols, slash commands). */
  contextHints?: string[];
  /** Optional explicit recent user prompts (if not using built-in PromptHistory). */
  recentPrompts?: string[];
  /** Maximum new tokens to generate. */
  maxTokens?: number;
  /** Number of alternative completion candidates to produce (default `1`). */
  maxCandidates?: number;
  /** Minimum probability required for the first newly generated token (0..1). */
  minP0?: number;
  /** Minimum geometric-mean probability across kept tokens (0..1). */
  minGeoMeanP?: number;
  /** Stop at comma after at least this many words (0 disables comma stopping). */
  stopCommaAfterWords?: number;
  /** Progressive streaming callback fired as confident tokens arrive. */
  onPartial?: (partial: CompletionPartial) => void;
  /** Cooperative abort signal. */
  signal?: AbortSignal;
}

export interface CompletionResult {
  /** Primary ghost text suggestion to render after the cursor, or "" when suppressed. */
  text: string;
  /** Ranked completion candidates when available (element 0 matches `text`). */
  candidates?: CompletionCandidate[];
  /** Probability (0..1) of the first newly emitted token (excluding replayed prefix tokens). */
  p0: number;
  /** Geometric mean probability (0..1) across kept completion tokens. */
  geoMeanP: number;
  /** Where the completion came from. */
  source: "history" | "model" | "none";
  /** End-to-end latency in milliseconds. */
  latencyMs: number;
  /** True if the request was aborted/interrupted before finishing. */
  aborted?: boolean;
}

export interface CompletionProvider {
  readonly id: string;
  isSupported(): Promise<SupportStatus>;
  load?(onProgress?: (progress: LoadProgress) => void): Promise<void>;
  /** Optional proactive prefill of a static turn-boundary prefix (e.g. when assistant finishes replying). */
  prewarm?(staticPrefix: string): Promise<void>;
  complete(request: CompletionRequest): Promise<CompletionResult>;
  clearCache?(): Promise<void>;
  dispose(): Promise<void>;
}

export type ModelPresetId = "quality" | "fast" | "english" | "coder-fim";

export interface ModelPreset {
  id: ModelPresetId;
  label: string;
  modelId: string;
  /** Approximate download size in megabytes (`q4f16`). */
  downloadMb: number;
  languages: string;
  supportsFim: boolean;
  notes: string;
}

/**
 * Empirically benchmarked ungated Hugging Face ONNX models for WebGPU browser completion.
 * All presets are verified `gated=False` on `onnx-community`.
 */
export const MODEL_PRESETS: Record<ModelPresetId, ModelPreset> = {
  quality: {
    id: "quality",
    label: "Quality (LFM2-700M, ~496 MB)",
    modelId: "onnx-community/LFM2-700M-ONNX",
    downloadMb: 496,
    languages: "EN, DE, multilingual",
    supportsFim: false,
    notes: "Best EN + DE follow-up prompt & prose quality with ~820 MB RSS and ~428 ms / 8 tok on WebGPU.",
  },
  fast: {
    id: "fast",
    label: "Fast (LFM2-350M, ~255 MB)",
    modelId: "onnx-community/LFM2-350M-ONNX",
    downloadMb: 255,
    languages: "EN, DE, multilingual",
    supportsFim: false,
    notes: "Half the download size, ~540 MB RSS, ~335 ms / 8 tok on WebGPU.",
  },
  english: {
    id: "english",
    label: "English (SmolLM2-360M-Instruct, ~272 MB)",
    modelId: "onnx-community/SmolLM2-360M-Instruct-ONNX",
    downloadMb: 272,
    languages: "EN",
    supportsFim: false,
    notes: "Strong English prompt & prose completions; not recommended for German.",
  },
  "coder-fim": {
    id: "coder-fim",
    label: "Coder FIM (Qwen2.5-Coder-0.5B, ~478 MB)",
    modelId: "onnx-community/Qwen2.5-Coder-0.5B-ONNX",
    downloadMb: 478,
    languages: "Code, EN, multilingual",
    supportsFim: true,
    notes: "Native Fill-in-the-Middle tokens for mid-document editing (~2x RAM of LFM2-700M).",
  },
};

export type Turn1Mode = "strict" | "history-only" | "normal";

export interface Thresholds {
  maxTokens: number;
  minP0: number;
  minGeoMeanP: number;
}

export interface CompleterOptions {
  /** Optional model provider (WebGPU worker or OpenAI-compatible HTTP endpoint). */
  provider?: CompletionProvider | null;
  /** Built-in prompt history instance or `false` to disable. */
  history?: boolean | { maxItems?: number; storageKey?: string | null; minPrefixLength?: number };
  /** Behavior when `conversationTail` is empty (default `"strict"`). */
  turn1Mode?: Turn1Mode;
  /** Minimum input characters before requesting a model completion (default `4`). */
  minInputLength?: number;
  /** Maximum characters of conversation tail to include in model context (default `1400`). */
  maxContextChars?: number;
  /** Decoding & confidence thresholds for Turn 2+ (with conversation context). */
  turn2Thresholds?: Partial<Thresholds>;
  /** Decoding & confidence thresholds for Turn 1 (cold start, when `turn1Mode === "strict"`). */
  turn1Thresholds?: Partial<Thresholds>;
  /** Stop at comma after N words to keep ghost text crisp (default `3`, `0` disables). */
  stopCommaAfterWords?: number;
  /** Maximum completion candidates to generate per request (default `1`; set `2` or `3` for `Alt+]` cycling & multi-branch typeahead). */
  maxCandidates?: number;
}

export type ProviderState = "idle" | "checking" | "unsupported" | "loading" | "ready" | "error";

export interface GhostPromptSnapshot {
  /** Current inline ghost text suggestion ("" when none). */
  suggestion: string;
  /** Ranked active candidates (`suggestion === candidates[activeIndex]?.text ?? ""`). */
  candidates: CompletionCandidate[];
  /** Index into `candidates` currently displayed as `suggestion`. */
  activeIndex: number;
  /** Source of the current suggestion. */
  source: "history" | "model" | "none";
  /** Whether a completion request is currently in flight. */
  isGenerating: boolean;
  /** Lifecycle state of the attached model provider. */
  providerState: ProviderState;
  /** Support check result once evaluated. */
  support: SupportStatus | null;
  /** Latest download/load progress when `providerState === "loading"`. */
  loadProgress: LoadProgress | null;
  /** Last provider error message, if any. */
  error: string | null;
  /** Last completion latency in ms. */
  lastLatencyMs: number | null;
}

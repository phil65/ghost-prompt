import { PromptCompleter } from "./completer.js";
import { extractNextWord, selectTypeaheadCandidates } from "./text.js";
import type {
  CompleterOptions,
  CompletionCandidate,
  CompletionProvider,
  ConversationTurn,
  GhostPromptSnapshot,
} from "./types.js";

export interface GhostPromptStoreOptions extends CompleterOptions {
  /** Debounce delay in ms while typing mid-word (default `180`). */
  debounceMs?: number;
  /** Faster debounce delay in ms right after whitespace/word boundary (default `min(70, debounceMs)`). */
  wordBoundaryDebounceMs?: number;
  /** Immediately pre-fetch the next completion after accepting via `accept()` / `acceptWord()` (default `true`). */
  chainOnAccept?: boolean;
  /** Whether autocomplete is initially enabled (default `true`). */
  enabled?: boolean;
  /** Automatically call `provider.load()` on first input when supported (default `false`; opt-in recommended). */
  autoLoadModel?: boolean;
}

export interface UpdateInputOptions {
  cursorAtEnd?: boolean;
  conversationTail?: ConversationTurn[];
  contextHints?: string[];
}

/**
 * Framework-agnostic reactive store for ghost-text prompt autocompletion.
 *
 * Implements `subscribe` / `getSnapshot` (directly compatible with React's
 * `useSyncExternalStore`) and handles adaptive debouncing, cooperative abort,
 * multi-candidate zero-flicker typeahead, `Alt+]` / `Alt+[` cycling, instant
 * post-accept chaining, full/word-by-word acceptance, and provider lifecycle.
 */
export class GhostPromptStore {
  readonly completer: PromptCompleter;
  private readonly debounceMs: number;
  private readonly wordBoundaryDebounceMs: number;
  private readonly chainOnAccept: boolean;
  private readonly autoLoadModel: boolean;
  private enabled: boolean;
  private listeners = new Set<() => void>();
  private debounceTimer: ReturnType<typeof setTimeout> | null = null;
  private activeAbort: AbortController | null = null;
  private requestSeq = 0;
  private lastValue = "";
  private lastConversationTail?: ConversationTurn[];
  private lastContextHints?: string[];
  private echoValue: string | null = null;
  private disposed = false;

  private snapshot: GhostPromptSnapshot = {
    suggestion: "",
    candidates: [],
    activeIndex: 0,
    source: "none",
    isGenerating: false,
    providerState: "idle",
    support: null,
    loadProgress: null,
    error: null,
    lastLatencyMs: null,
  };

  constructor(options: GhostPromptStoreOptions = {}) {
    this.completer = new PromptCompleter(options);
    this.debounceMs = options.debounceMs ?? 180;
    this.wordBoundaryDebounceMs = options.wordBoundaryDebounceMs ?? Math.min(70, this.debounceMs);
    this.chainOnAccept = options.chainOnAccept ?? true;
    this.enabled = options.enabled ?? true;
    this.autoLoadModel = options.autoLoadModel ?? false;
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  getSnapshot = (): GhostPromptSnapshot => this.snapshot;

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (!enabled) {
      this.cancelPending();
      this.update({
        suggestion: "",
        candidates: [],
        activeIndex: 0,
        source: "none",
        isGenerating: false,
      });
    }
  }

  setMaxCandidates(maxCandidates: number): void {
    this.completer.setMaxCandidates(maxCandidates);
  }

  setProvider(provider: CompletionProvider | null): void {
    this.cancelPending();
    this.completer.setProvider(provider);
    this.update({
      providerState: "idle",
      support: null,
      loadProgress: null,
      error: null,
      suggestion: "",
      candidates: [],
      activeIndex: 0,
      source: "none",
      isGenerating: false,
    });
  }

  /**
   * Check whether the configured provider is supported on this device/browser.
   * Leaves `providerState` alone while the model is loading or ready.
   */
  async checkSupport(): Promise<boolean> {
    if (this.disposed) return false;
    const provider = this.completer.getProvider();
    const before = this.snapshot.providerState;
    if (before !== "loading" && before !== "ready") {
      this.update({ providerState: "checking", error: null });
    }
    const support = await this.completer.isModelSupported();
    if (this.disposed || this.completer.getProvider() !== provider) return false;
    // No longer "checking" if a load was already running or has started meanwhile
    let { providerState } = this.snapshot;
    if (providerState === "checking") providerState = support.supported ? "idle" : "unsupported";
    this.update({ support, providerState });
    return support.supported;
  }

  /**
   * Explicitly opt in and load/download the configured model provider.
   * Resolves to `false` if `setProvider()` replaces it meanwhile.
   */
  async loadModel(): Promise<boolean> {
    if (this.disposed) return false;
    const provider = this.completer.getProvider();
    const isCurrent = () => !this.disposed && this.completer.getProvider() === provider;
    const support = this.snapshot.support ?? (await this.completer.isModelSupported());
    if (!isCurrent()) return false;
    if (!support.supported) {
      this.update({ support, providerState: "unsupported" });
      return false;
    }

    this.update({ support, providerState: "loading", error: null, loadProgress: null });
    try {
      await this.completer.loadModel((loadProgress) => {
        if (isCurrent()) this.update({ loadProgress });
      });
      if (!isCurrent()) return false;
      this.update({
        providerState: "ready",
        loadProgress: { status: "ready", progress: 100 },
      });
      return true;
    } catch (err) {
      if (isCurrent()) {
        this.update({
          providerState: "error",
          error: err instanceof Error ? err.message : String(err),
        });
      }
      return false;
    }
  }

  /**
   * Call on every input change.
   *
   * - If the cursor is not at the end of the text, clears ghost text.
   * - If the user typed characters matching *any* active candidate, slices & switches to it in 0 ms.
   * - Otherwise uses adaptive debouncing (`wordBoundaryDebounceMs` after space, `debounceMs` mid-word).
   */
  updateInput(value: string, options: UpdateInputOptions = {}): void {
    if (this.disposed || !this.enabled) return;

    this.lastConversationTail = options.conversationTail;
    this.lastContextHints = options.contextHints;

    // Ignore redundant echo from DOM synthetic `input` or React `useEffect` right after accept()/acceptWord()
    if (this.echoValue !== null && value === this.echoValue) {
      this.echoValue = null;
      return;
    }
    this.echoValue = null;

    const prevValue = this.lastValue;
    this.lastValue = value;

    const cursorAtEnd = options.cursorAtEnd ?? true;
    if (!cursorAtEnd || !value.trim()) {
      this.cancelPending();
      if (this.snapshot.suggestion || this.snapshot.isGenerating) {
        this.update({
          suggestion: "",
          candidates: [],
          activeIndex: 0,
          source: "none",
          isGenerating: false,
        });
      }
      return;
    }

    // Zero-flicker multi-candidate typeahead: if user types along ANY active candidate,
    // immediately slice and switch to it in 0 ms without a new model call!
    const continued = selectTypeaheadCandidates(value, prevValue, this.snapshot.candidates, this.snapshot.activeIndex);
    if (continued) {
      const active = continued.candidates[continued.activeIndex];
      this.update({
        candidates: continued.candidates,
        activeIndex: continued.activeIndex,
        suggestion: active.text,
        source: active.source,
      });
      return;
    }

    this.cancelPending();

    // Instant history check before debounce so repeated prompts appear with 0 ms latency
    if (this.completer.history) {
      const hits = this.completer.history.matchMany(value, this.completer.getMaxCandidates());
      if (hits.length > 0) {
        const candidates: CompletionCandidate[] = hits.map((h) => ({
          text: h.completion,
          p0: 1,
          geoMeanP: 1,
          source: "history",
        }));
        this.update({
          suggestion: candidates[0].text,
          candidates,
          activeIndex: 0,
          source: "history",
          isGenerating: false,
          lastLatencyMs: 0,
        });
        return;
      }
    }

    if (this.snapshot.suggestion || this.snapshot.candidates.length > 0 || this.snapshot.isGenerating) {
      this.update({
        suggestion: "",
        candidates: [],
        activeIndex: 0,
        source: "none",
        isGenerating: false,
      });
    }

    if (!this.completer.getProvider()) return;
    if (this.snapshot.providerState !== "ready") {
      if (this.autoLoadModel && this.snapshot.providerState === "idle") {
        void this.loadModel();
      }
      return;
    }

    const delay = /\s$/.test(value) ? this.wordBoundaryDebounceMs : this.debounceMs;
    const seq = ++this.requestSeq;
    this.debounceTimer = setTimeout(() => {
      this.debounceTimer = null;
      void this.runModelCompletion(seq, value, options.conversationTail, options.contextHints);
    }, delay);
  }

  /** Cycles forward to the next candidate (`Alt+]`). Returns the newly active suggestion. */
  nextCandidate(): string {
    const list = this.snapshot.candidates;
    if (list.length <= 1) return this.snapshot.suggestion;
    const nextIdx = (this.snapshot.activeIndex + 1) % list.length;
    const next = list[nextIdx];
    this.update({
      activeIndex: nextIdx,
      suggestion: next.text,
      source: next.source,
    });
    return next.text;
  }

  /** Cycles backward to the previous candidate (`Alt+[`). Returns the newly active suggestion. */
  prevCandidate(): string {
    const list = this.snapshot.candidates;
    if (list.length <= 1) return this.snapshot.suggestion;
    const prevIdx = (this.snapshot.activeIndex - 1 + list.length) % list.length;
    const prev = list[prevIdx];
    this.update({
      activeIndex: prevIdx,
      suggestion: prev.text,
      source: prev.source,
    });
    return prev.text;
  }

  /** Accepts the full active suggestion, returns it, and optionally chains the next prediction immediately. */
  accept(): string {
    const accepted = this.snapshot.suggestion;
    if (!accepted) return "";
    this.cancelPending();
    this.lastValue += accepted;
    this.echoValue = this.lastValue;
    this.update({
      suggestion: "",
      candidates: [],
      activeIndex: 0,
      source: "none",
      isGenerating: false,
    });

    if (this.chainOnAccept && this.enabled && !this.disposed) {
      this.triggerImmediateChain();
    }
    return accepted;
  }

  /** Accepts only the next word (`Alt+Right` / `Ctrl+Right`), chaining when the last word is consumed. */
  acceptWord(): string {
    if (!this.snapshot.suggestion) return "";
    const active = this.snapshot.candidates[this.snapshot.activeIndex];
    const { accepted, remaining } = extractNextWord(this.snapshot.suggestion);
    if (!accepted) return "";
    this.lastValue += accepted;
    this.echoValue = this.lastValue;

    const nextCandidates: CompletionCandidate[] = remaining
      ? [
          {
            text: remaining,
            p0: active?.p0 ?? 1,
            geoMeanP: active?.geoMeanP ?? 1,
            source: active?.source ?? "model",
          },
        ]
      : [];

    this.update({
      suggestion: remaining,
      candidates: nextCandidates,
      activeIndex: 0,
      source: remaining ? this.snapshot.source : "none",
    });

    if (!remaining && this.chainOnAccept && this.enabled && !this.disposed) {
      this.triggerImmediateChain();
    }
    return accepted;
  }

  /** Dismisses the active suggestion and cancels any in-flight generation. */
  dismiss(): void {
    this.echoValue = null;
    this.cancelPending();
    if (this.snapshot.suggestion || this.snapshot.candidates.length > 0 || this.snapshot.isGenerating) {
      this.update({
        suggestion: "",
        candidates: [],
        activeIndex: 0,
        source: "none",
        isGenerating: false,
      });
    }
  }

  /** Records a submitted prompt into local `PromptHistory` and clears active ghost text. */
  recordPrompt(prompt: string): void {
    this.completer.recordPrompt(prompt);
    this.lastValue = "";
    this.dismiss();
  }

  /** Proactively prefill the static turn-boundary cache (call when the assistant finishes replying). */
  async prewarm(conversationTail?: ConversationTurn[], contextHints?: readonly string[]): Promise<void> {
    if (this.disposed || this.snapshot.providerState !== "ready") return;
    await this.completer.prewarm(conversationTail, contextHints);
  }

  async clearCache(): Promise<void> {
    await this.completer.clearModelCache();
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    this.echoValue = null;
    this.cancelPending();
    this.listeners.clear();
    await this.completer.dispose();
  }

  private triggerImmediateChain(): void {
    const value = this.lastValue;
    if (!value.trim()) return;
    // Do not chain right after terminal sentence punctuation
    if (/[.?!]\s*$/.test(value)) return;
    if (!this.completer.getProvider() || this.snapshot.providerState !== "ready") return;

    this.cancelPending();
    const seq = this.requestSeq;
    void this.runModelCompletion(seq, value, this.lastConversationTail, this.lastContextHints);
  }

  private async runModelCompletion(
    seq: number,
    value: string,
    conversationTail?: ConversationTurn[],
    contextHints?: string[],
  ): Promise<void> {
    if (this.disposed || seq !== this.requestSeq) return;

    this.activeAbort?.abort();
    const controller = new AbortController();
    this.activeAbort = controller;
    this.update({ isGenerating: true });

    try {
      const result = await this.completer.complete({
        prefix: value,
        conversationTail,
        contextHints,
        signal: controller.signal,
        onPartial: (partial) => {
          if (this.disposed || seq !== this.requestSeq || controller.signal.aborted) return;
          if (partial.text) {
            const { text, p0, geoMeanP } = partial;
            const candidates = this.continueTyping(value, [{ text, p0, geoMeanP, source: "model" }]);
            if (candidates.length === 0) return;
            this.update({
              suggestion: candidates[0].text,
              candidates,
              activeIndex: 0,
              source: "model",
            });
          }
        },
      });

      if (this.disposed || seq !== this.requestSeq || controller.signal.aborted) return;

      const candidates = this.continueTyping(
        value,
        result.candidates && result.candidates.length > 0
          ? result.candidates
          : result.text
            ? [
                {
                  text: result.text,
                  p0: result.p0,
                  geoMeanP: result.geoMeanP,
                  source: result.source === "history" ? ("history" as const) : ("model" as const),
                },
              ]
            : [],
      );

      this.update({
        suggestion: candidates[0]?.text ?? "",
        candidates,
        activeIndex: 0,
        source: candidates[0]?.source ?? "none",
        isGenerating: false,
        error: null,
        lastLatencyMs: result.latencyMs,
      });
    } catch (err) {
      if (this.disposed || seq !== this.requestSeq || controller.signal.aborted) return;
      this.update({
        isGenerating: false,
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      if (this.activeAbort === controller) {
        this.activeAbort = null;
      }
    }
  }

  /** The candidates for `value`, without what the user has typed or accepted since that request started. */
  private continueTyping(value: string, candidates: CompletionCandidate[]): CompletionCandidate[] {
    if (this.lastValue === value) return candidates;
    return selectTypeaheadCandidates(this.lastValue, value, candidates, 0)?.candidates ?? [];
  }

  private cancelPending(): void {
    this.requestSeq++;
    if (this.debounceTimer !== null) {
      clearTimeout(this.debounceTimer);
      this.debounceTimer = null;
    }
    if (this.activeAbort) {
      this.activeAbort.abort();
      this.activeAbort = null;
    }
  }

  private update(patch: Partial<GhostPromptSnapshot>): void {
    this.snapshot = { ...this.snapshot, ...patch };
    for (const listener of this.listeners) {
      listener();
    }
  }
}

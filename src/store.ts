import { PromptCompleter } from "./completer.js";
import { extractNextWord, sliceTypeahead } from "./text.js";
import type {
  CompleterOptions,
  CompletionProvider,
  ConversationTurn,
  GhostPromptSnapshot,
} from "./types.js";

export interface GhostPromptStoreOptions extends CompleterOptions {
  /** Debounce delay in milliseconds after typing pauses (default `150`). */
  debounceMs?: number;
  /** Whether autocomplete is initially enabled (default `true`). */
  enabled?: boolean;
  /** Automatically call `provider.load()` on first input when supported (default `false`; opt-in recommended). */
  autoLoadModel?: boolean;
}

/**
 * Framework-agnostic reactive store for ghost-text prompt autocompletion.
 *
 * Implements `subscribe` / `getSnapshot` (directly compatible with React's
 * `useSyncExternalStore`) and handles debouncing, cooperative abort, zero-flicker
 * prefix typeahead, full/word-by-word acceptance, and provider lifecycle.
 */
export class GhostPromptStore {
  readonly completer: PromptCompleter;
  private readonly debounceMs: number;
  private readonly autoLoadModel: boolean;
  private enabled: boolean;
  private listeners = new Set<() => void>();
  private debounceTimer: ReturnType<typeof setTimeout> | null = null;
  private activeAbort: AbortController | null = null;
  private requestSeq = 0;
  private lastValue = "";
  private disposed = false;

  private snapshot: GhostPromptSnapshot = {
    suggestion: "",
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
    this.debounceMs = options.debounceMs ?? 150;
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
      this.update({ suggestion: "", source: "none", isGenerating: false });
    }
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
      source: "none",
    });
  }

  /** Check whether the configured provider is supported on this device/browser. */
  async checkSupport(): Promise<boolean> {
    if (this.disposed) return false;
    this.update({ providerState: "checking", error: null });
    const support = await this.completer.isModelSupported();
    if (this.disposed) return false;
    this.update({
      support,
      providerState: support.supported ? "idle" : "unsupported",
    });
    return support.supported;
  }

  /** Explicitly opt in and load/download the configured model provider. */
  async loadModel(): Promise<boolean> {
    if (this.disposed) return false;
    const support = this.snapshot.support ?? (await this.completer.isModelSupported());
    if (this.disposed) return false;
    if (!support.supported) {
      this.update({ support, providerState: "unsupported" });
      return false;
    }

    this.update({ support, providerState: "loading", error: null, loadProgress: null });
    try {
      await this.completer.loadModel((loadProgress) => {
        if (!this.disposed) this.update({ loadProgress });
      });
      if (this.disposed) return false;
      this.update({
        providerState: "ready",
        loadProgress: { status: "ready", progress: 100 },
      });
      return true;
    } catch (err) {
      if (!this.disposed) {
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
   * - If the cursor is not at the end of the text, clears ghost text unless a FIM suffix is used.
   * - If the user typed characters matching the active ghost text, trims it in 0 ms (no flicker).
   * - Otherwise debounces and requests a fresh completion.
   */
  updateInput(
    value: string,
    options: { cursorAtEnd?: boolean; conversationTail?: ConversationTurn[] } = {},
  ): void {
    if (this.disposed || !this.enabled) return;

    const prevValue = this.lastValue;
    this.lastValue = value;

    const cursorAtEnd = options.cursorAtEnd ?? true;
    if (!cursorAtEnd || !value.trim()) {
      this.cancelPending();
      if (this.snapshot.suggestion || this.snapshot.isGenerating) {
        this.update({ suggestion: "", source: "none", isGenerating: false });
      }
      return;
    }

    // Zero-flicker prefix typeahead: user is typing along our current suggestion
    const continued = sliceTypeahead(value, prevValue, this.snapshot.suggestion);
    if (continued !== null) {
      if (continued.length > 0) {
        this.update({ suggestion: continued });
        return;
      }
      // User typed the entire suggestion; clear and let next debounce fetch continuation
      this.update({ suggestion: "", source: "none" });
    } else if (this.snapshot.suggestion) {
      this.update({ suggestion: "", source: "none" });
    }

    this.cancelPending();

    // Instant history check before debounce so repeated prompts appear with 0 ms latency
    if (this.completer.history) {
      const hit = this.completer.history.match(value);
      if (hit) {
        this.update({
          suggestion: hit.completion,
          source: "history",
          isGenerating: false,
          lastLatencyMs: 0,
        });
        return;
      }
    }

    if (!this.completer.getProvider()) return;
    if (this.snapshot.providerState !== "ready") {
      if (this.autoLoadModel && this.snapshot.providerState === "idle") {
        void this.loadModel();
      }
      return;
    }

    const seq = ++this.requestSeq;
    this.debounceTimer = setTimeout(() => {
      this.debounceTimer = null;
      void this.runModelCompletion(seq, value, options.conversationTail);
    }, this.debounceMs);
  }

  /** Accepts the full active suggestion and returns the accepted text. */
  accept(): string {
    const accepted = this.snapshot.suggestion;
    if (!accepted) return "";
    this.cancelPending();
    this.lastValue += accepted;
    this.update({ suggestion: "", source: "none", isGenerating: false });
    return accepted;
  }

  /** Accepts only the next word of the active suggestion (`Alt+Right` / `Ctrl+Right`). */
  acceptWord(): string {
    if (!this.snapshot.suggestion) return "";
    const { accepted, remaining } = extractNextWord(this.snapshot.suggestion);
    if (!accepted) return "";
    this.lastValue += accepted;
    this.update({
      suggestion: remaining,
      source: remaining ? this.snapshot.source : "none",
    });
    return accepted;
  }

  /** Dismisses the active suggestion and cancels any in-flight generation. */
  dismiss(): void {
    this.cancelPending();
    if (this.snapshot.suggestion || this.snapshot.isGenerating) {
      this.update({ suggestion: "", source: "none", isGenerating: false });
    }
  }

  /** Records a submitted prompt into local `PromptHistory` and clears active ghost text. */
  recordPrompt(prompt: string): void {
    this.completer.recordPrompt(prompt);
    this.lastValue = "";
    this.dismiss();
  }

  async clearCache(): Promise<void> {
    await this.completer.clearModelCache();
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    this.cancelPending();
    this.listeners.clear();
    await this.completer.dispose();
  }

  private async runModelCompletion(
    seq: number,
    value: string,
    conversationTail?: ConversationTurn[],
  ): Promise<void> {
    if (this.disposed || seq !== this.requestSeq) return;

    const controller = new AbortController();
    this.activeAbort = controller;
    this.update({ isGenerating: true });

    try {
      const result = await this.completer.complete({
        prefix: value,
        conversationTail,
        signal: controller.signal,
        onPartial: (partial) => {
          if (this.disposed || seq !== this.requestSeq || controller.signal.aborted) return;
          if (partial.text) {
            this.update({ suggestion: partial.text, source: "model" });
          }
        },
      });

      if (this.disposed || seq !== this.requestSeq || controller.signal.aborted) return;

      this.update({
        suggestion: result.text,
        source: result.source,
        isGenerating: false,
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

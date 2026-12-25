import { PromptHistory } from "./history.js";
import { splitPromptContext, trimCompletion } from "./text.js";
import type {
  CompleterOptions,
  CompletionCandidate,
  CompletionProvider,
  CompletionRequest,
  CompletionResult,
  ConversationTurn,
  LoadProgress,
  SupportStatus,
  Thresholds,
  Turn1Mode,
} from "./types.js";

const DEFAULT_TURN2_THRESHOLDS: Thresholds = {
  maxTokens: 8,
  minP0: 0.3,
  minGeoMeanP: 0.35,
};

const DEFAULT_TURN1_THRESHOLDS: Thresholds = {
  maxTokens: 5,
  minP0: 0.55,
  minGeoMeanP: 0.5,
};

/**
 * Coordinates local `PromptHistory` matching and an optional `CompletionProvider`
 * (WebGPU worker or OpenAI-compatible HTTP endpoint) with empirically tuned
 * two-tier confidence gating and context framing.
 */
export class PromptCompleter {
  readonly history: PromptHistory | null;
  private provider: CompletionProvider | null;
  private readonly turn1Mode: Turn1Mode;
  private readonly minInputLength: number;
  private readonly maxContextChars: number;
  private readonly turn2Thresholds: Thresholds;
  private readonly turn1Thresholds: Thresholds;
  private readonly stopCommaAfterWords: number;
  private maxCandidates: number;

  constructor(options: CompleterOptions = {}) {
    this.provider = options.provider ?? null;
    this.turn1Mode = options.turn1Mode ?? "strict";
    this.minInputLength = options.minInputLength ?? 4;
    this.maxContextChars = options.maxContextChars ?? 1400;
    this.stopCommaAfterWords = options.stopCommaAfterWords ?? 3;
    this.maxCandidates = Math.max(1, Math.min(5, options.maxCandidates ?? 1));
    this.turn2Thresholds = { ...DEFAULT_TURN2_THRESHOLDS, ...options.turn2Thresholds };
    this.turn1Thresholds = { ...DEFAULT_TURN1_THRESHOLDS, ...options.turn1Thresholds };

    if (options.history === false) {
      this.history = null;
    } else if (typeof options.history === "object" && options.history !== null) {
      this.history = new PromptHistory(options.history);
    } else {
      this.history = new PromptHistory();
    }
  }

  getProvider(): CompletionProvider | null {
    return this.provider;
  }

  setProvider(provider: CompletionProvider | null): void {
    this.provider = provider;
  }

  getMaxCandidates(): number {
    return this.maxCandidates;
  }

  setMaxCandidates(maxCandidates: number): void {
    this.maxCandidates = Math.max(1, Math.min(5, Math.floor(maxCandidates)));
  }

  recordPrompt(prompt: string): void {
    this.history?.record(prompt);
  }

  async isModelSupported(): Promise<SupportStatus> {
    if (!this.provider) {
      return { supported: false, reason: "No model provider configured." };
    }
    return this.provider.isSupported();
  }

  async loadModel(onProgress?: (progress: LoadProgress) => void): Promise<void> {
    if (!this.provider?.load) return;
    await this.provider.load(onProgress);
  }

  async clearModelCache(): Promise<void> {
    if (!this.provider?.clearCache) return;
    await this.provider.clearCache();
  }

  /** Proactively prefill the static conversation prefix (e.g. when an assistant message finishes). */
  async prewarm(conversationTail?: ConversationTurn[], contextHints?: readonly string[]): Promise<void> {
    if (!this.provider?.prewarm) return;
    const { staticPrefix } = splitPromptContext("", conversationTail, this.maxContextChars, contextHints);
    if (!staticPrefix) return;
    await this.provider.prewarm(staticPrefix);
  }

  async complete(request: CompletionRequest): Promise<CompletionResult> {
    const t0 = performance.now();
    const { prefix, conversationTail, contextHints, recentPrompts, signal } = request;

    if (signal?.aborted) {
      return { text: "", p0: 0, geoMeanP: 0, source: "none", latencyMs: 0, aborted: true };
    }

    const hasConversation = Boolean(conversationTail && conversationTail.some((t) => t.text.trim().length > 0));

    const requestedCandidates = Math.max(1, Math.min(5, request.maxCandidates ?? this.maxCandidates));

    // 1. Instant local prompt-history match (0 ms, works offline and without WebGPU)
    if (this.history) {
      const hits = this.history.matchMany(prefix, requestedCandidates, recentPrompts);
      if (hits.length > 0) {
        const candidates: CompletionCandidate[] = hits.map((h) => ({
          text: h.completion,
          p0: 1,
          geoMeanP: 1,
          source: "history",
        }));
        return {
          text: candidates[0].text,
          candidates,
          p0: 1,
          geoMeanP: 1,
          source: "history",
          latencyMs: Math.round(performance.now() - t0),
        };
      }
    }

    // 2. Model completion (if configured and allowed for this turn)
    if (!this.provider) {
      return { text: "", candidates: [], p0: 0, geoMeanP: 0, source: "none", latencyMs: 0 };
    }
    if (prefix.trimStart().length < this.minInputLength) {
      return { text: "", candidates: [], p0: 0, geoMeanP: 0, source: "none", latencyMs: 0 };
    }
    if (!hasConversation && this.turn1Mode === "history-only") {
      return { text: "", candidates: [], p0: 0, geoMeanP: 0, source: "none", latencyMs: 0 };
    }

    const tier = !hasConversation && this.turn1Mode === "strict" ? this.turn1Thresholds : this.turn2Thresholds;

    const maxTokens = request.maxTokens ?? tier.maxTokens;
    const minP0 = request.minP0 ?? tier.minP0;
    const minGeoMeanP = request.minGeoMeanP ?? tier.minGeoMeanP;
    const stopCommaAfterWords = request.stopCommaAfterWords ?? this.stopCommaAfterWords;

    const { staticPrefix, draft } = splitPromptContext(prefix, conversationTail, this.maxContextChars, contextHints);
    const framedPrefix = staticPrefix + draft;

    const clean = (raw: string) => {
      const text = trimCompletion(raw, { stopCommaAfterWords });
      // Models often encode a word together with the space before it, which is already there
      return /[ \t]$/.test(prefix) ? text.trimStart() : text;
    };

    const raw = await this.provider.complete({
      ...request,
      prefix: framedPrefix,
      staticPrefix: staticPrefix || undefined,
      maxTokens,
      maxCandidates: requestedCandidates,
      minP0,
      minGeoMeanP,
      stopCommaAfterWords,
      onPartial: request.onPartial
        ? (partial) => {
            if (signal?.aborted) return;
            const text = clean(partial.text);
            if (!text) return;
            if (partial.p0 >= minP0 && partial.geoMeanP >= minGeoMeanP * 0.9) {
              request.onPartial?.({ ...partial, text });
            }
          }
        : undefined,
    });

    if (raw.aborted || signal?.aborted) {
      return {
        text: "",
        candidates: [],
        p0: raw.p0,
        geoMeanP: raw.geoMeanP,
        source: "none",
        latencyMs: Math.round(performance.now() - t0),
        aborted: true,
      };
    }

    const rawCandidates: CompletionCandidate[] =
      raw.candidates && raw.candidates.length > 0
        ? raw.candidates
        : raw.text
          ? [
              {
                text: raw.text,
                p0: raw.p0,
                geoMeanP: raw.geoMeanP,
                source: raw.source === "history" ? "history" : "model",
              },
            ]
          : [];

    const seen = new Set<string>();
    const passed: CompletionCandidate[] = [];
    for (let i = 0; i < rawCandidates.length; i++) {
      const c = rawCandidates[i];
      const cleaned = clean(c.text);
      if (!cleaned || seen.has(cleaned)) continue;

      // Primary candidate uses full threshold; secondary branches use a softer p0 floor
      // because probability mass is split across competing first tokens
      const p0Floor = passed.length === 0 ? minP0 : Math.min(minP0, Math.max(0.1, minP0 * 0.4));
      const geoFloor = passed.length === 0 ? minGeoMeanP : minGeoMeanP * 0.85;
      if (c.p0 >= p0Floor && c.geoMeanP >= geoFloor) {
        seen.add(cleaned);
        passed.push({ ...c, text: cleaned });
        if (passed.length >= requestedCandidates) break;
      }
    }

    const primary = passed[0];
    return {
      text: primary?.text ?? "",
      candidates: passed,
      p0: primary?.p0 ?? raw.p0,
      geoMeanP: primary?.geoMeanP ?? raw.geoMeanP,
      source: primary ? primary.source : "none",
      latencyMs: raw.latencyMs || Math.round(performance.now() - t0),
    };
  }

  async dispose(): Promise<void> {
    if (this.provider) {
      await this.provider.dispose();
    }
  }
}

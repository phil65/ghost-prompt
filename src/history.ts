export interface PromptHistoryOptions {
  /** Maximum number of distinct prompts retained (default `100`). */
  maxItems?: number;
  /** `localStorage` key for persistence, or `null` for in-memory only (default `"ghost-prompt:history"`). */
  storageKey?: string | null;
  /** Minimum prefix length before returning a history completion (default `3`). */
  minPrefixLength?: number;
  /** Maximum character length of a single stored prompt (default `300`). */
  maxPromptLength?: number;
}

export interface HistoryEntry {
  text: string;
  count: number;
  lastUsed: number;
}

export interface HistoryMatch {
  /** Remaining completion text to append after `prefix`. */
  completion: string;
  /** Full matched historical prompt. */
  fullPrompt: string;
  /** Usage count of the matched prompt. */
  count: number;
}

/**
 * Lightweight frequency-and-recency ranked ring buffer of past user prompts.
 *
 * Provides instant (`0 ms`, zero download) Turn-1 and repeated-command completion
 * (e.g., `"commit and push"`, `"run pytest and check CI"`) and acts as the default
 * fallback when WebGPU is unavailable.
 */
export class PromptHistory {
  private readonly maxItems: number;
  private readonly storageKey: string | null;
  private readonly minPrefixLength: number;
  private readonly maxPromptLength: number;
  private items: HistoryEntry[] = [];
  /** Whether the last save failed, so that only `items` has the latest prompts. */
  private unsaved = false;

  constructor(options: PromptHistoryOptions = {}) {
    this.maxItems = options.maxItems ?? 100;
    this.storageKey = options.storageKey === undefined ? "ghost-prompt:history" : options.storageKey;
    this.minPrefixLength = options.minPrefixLength ?? 3;
    this.maxPromptLength = options.maxPromptLength ?? 300;
    this.hydrate();
  }

  /** Record a submitted prompt (increments usage count and moves to most-recent). */
  record(prompt: string): void {
    const cleaned = prompt.trim();
    if (cleaned.length < this.minPrefixLength + 2) return;
    if (cleaned.length > this.maxPromptLength) return;
    // Skip multi-line pastes (usually logs/code blocks, not reusable prompts)
    if (cleaned.includes("\n")) return;

    // Another tab may have recorded or cleared prompts since
    if (!this.unsaved) this.hydrate();
    const lower = cleaned.toLowerCase();
    const existing = this.items.find((item) => item.text.toLowerCase() === lower);
    const updated: HistoryEntry = {
      text: cleaned,
      count: (existing?.count ?? 0) + 1,
      lastUsed: Date.now(),
    };

    this.items = [updated, ...this.items.filter((item) => item.text.toLowerCase() !== lower)].slice(0, this.maxItems);
    this.persist();
  }

  /**
   * Returns the highest-scoring historical prompt starting with `prefix` (case-insensitive),
   * ranked by `frequency × recency`, or `null` if no match meets `minPrefixLength`.
   */
  match(prefix: string, extraPrompts?: readonly string[]): HistoryMatch | null {
    return this.matchMany(prefix, 1, extraPrompts)[0] ?? null;
  }

  /**
   * Returns up to `limit` distinct historical prompts starting with `prefix` (case-insensitive),
   * ranked descending by `frequency × recency`.
   */
  matchMany(prefix: string, limit = 3, extraPrompts?: readonly string[]): HistoryMatch[] {
    if (limit <= 0 || prefix.length < this.minPrefixLength) return [];
    const trimmedStart = prefix.trimStart();
    if (trimmedStart.length < this.minPrefixLength) return [];

    const needle = trimmedStart.toLowerCase();
    const pool: HistoryEntry[] = extraPrompts?.length
      ? [...extraPrompts.map((text) => ({ text, count: 1, lastUsed: Date.now() })), ...this.items]
      : this.items;

    const scored: Array<{ score: number; match: HistoryMatch }> = [];
    const seen = new Set<string>();

    for (let rank = 0; rank < pool.length; rank++) {
      const entry = pool[rank];
      const candClean = entry.text.trim();
      if (candClean.length <= trimmedStart.length) continue;
      const lower = candClean.toLowerCase();
      if (seen.has(lower) || !lower.startsWith(needle)) continue;
      seen.add(lower);

      const freqWeight = 1 + Math.log1p(entry.count);
      const recencyWeight = 1 / (1 + rank * 0.15);
      scored.push({
        score: freqWeight * recencyWeight,
        match: {
          completion: candClean.slice(trimmedStart.length),
          fullPrompt: candClean,
          count: entry.count,
        },
      });
    }

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, limit).map((s) => s.match);
  }

  /** Returns stored prompt strings (most recent first). */
  list(): string[] {
    return this.items.map((item) => item.text);
  }

  /** Returns stored prompt entries with usage counts and timestamps (most recent first). */
  entries(): HistoryEntry[] {
    return this.items.map((item) => ({ ...item }));
  }

  /** Clears all stored prompts from memory and `localStorage`. */
  clear(): void {
    this.items = [];
    this.persist();
  }

  private hydrate(): void {
    if (!this.storageKey || typeof localStorage === "undefined") return;
    try {
      const raw = localStorage.getItem(this.storageKey);
      if (!raw) {
        this.items = [];
        return;
      }
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return;

      const hydrated: HistoryEntry[] = [];
      for (const item of parsed) {
        if (typeof item === "string" && item.length > 0) {
          // Backwards-compatible migration from v0.1.0 string[] format
          hydrated.push({ text: item, count: 1, lastUsed: 0 });
        } else if (item && typeof item === "object" && typeof item.text === "string" && item.text.length > 0) {
          hydrated.push({
            text: item.text,
            count: typeof item.count === "number" && item.count > 0 ? item.count : 1,
            lastUsed: typeof item.lastUsed === "number" ? item.lastUsed : 0,
          });
        }
        if (hydrated.length >= this.maxItems) break;
      }
      this.items = hydrated;
    } catch {
      // Ignore storage access or parse errors (e.g. private browsing)
    }
  }

  private persist(): void {
    if (!this.storageKey || typeof localStorage === "undefined") return;
    try {
      localStorage.setItem(this.storageKey, JSON.stringify(this.items));
      this.unsaved = false;
    } catch {
      // Ignore storage quota errors
      this.unsaved = true;
    }
  }
}

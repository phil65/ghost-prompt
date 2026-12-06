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

export interface HistoryMatch {
  /** Remaining completion text to append after `prefix`. */
  completion: string;
  /** Full matched historical prompt. */
  fullPrompt: string;
}

/**
 * Lightweight recency-ordered ring buffer of past user prompts.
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
  private items: string[] = [];

  constructor(options: PromptHistoryOptions = {}) {
    this.maxItems = options.maxItems ?? 100;
    this.storageKey = options.storageKey === undefined ? "ghost-prompt:history" : options.storageKey;
    this.minPrefixLength = options.minPrefixLength ?? 3;
    this.maxPromptLength = options.maxPromptLength ?? 300;
    this.hydrate();
  }

  /** Record a submitted prompt (deduplicated and moved to most-recent). */
  record(prompt: string): void {
    const cleaned = prompt.trim();
    if (cleaned.length < this.minPrefixLength + 2) return;
    if (cleaned.length > this.maxPromptLength) return;
    // Skip multi-line pastes (usually logs/code blocks, not reusable prompts)
    if (cleaned.includes("\n")) return;

    const lower = cleaned.toLowerCase();
    this.items = [cleaned, ...this.items.filter((item) => item.toLowerCase() !== lower)].slice(
      0,
      this.maxItems,
    );
    this.persist();
  }

  /**
   * Returns the most recent historical prompt starting with `prefix` (case-insensitive),
   * or `null` if no match meets `minPrefixLength` or adds new characters.
   */
  match(prefix: string, extraPrompts?: readonly string[]): HistoryMatch | null {
    if (prefix.length < this.minPrefixLength) return null;
    const trimmedStart = prefix.trimStart();
    if (trimmedStart.length < this.minPrefixLength) return null;

    const needle = trimmedStart.toLowerCase();
    const pool = extraPrompts?.length ? [...extraPrompts, ...this.items] : this.items;

    for (const candidate of pool) {
      const candClean = candidate.trim();
      if (candClean.length <= trimmedStart.length) continue;
      if (candClean.toLowerCase().startsWith(needle)) {
        return {
          completion: candClean.slice(trimmedStart.length),
          fullPrompt: candClean,
        };
      }
    }
    return null;
  }

  /** Returns a shallow copy of stored prompts (most recent first). */
  list(): string[] {
    return [...this.items];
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
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        this.items = parsed
          .filter((x): x is string => typeof x === "string" && x.length > 0)
          .slice(0, this.maxItems);
      }
    } catch {
      // Ignore storage access or parse errors (e.g. private browsing)
    }
  }

  private persist(): void {
    if (!this.storageKey || typeof localStorage === "undefined") return;
    try {
      localStorage.setItem(this.storageKey, JSON.stringify(this.items));
    } catch {
      // Ignore storage quota errors
    }
  }
}

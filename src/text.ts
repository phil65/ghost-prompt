import type { CompletionCandidate, ConversationTurn } from "./types.js";

export interface SplitPromptContext {
  /** Static cacheable turn prefix ending cleanly at `"User:"` (no trailing space), or `""` on Turn 1. */
  staticPrefix: string;
  /** Dynamic user draft (prefixed with `" "` when `staticPrefix` is non-empty). */
  draft: string;
}

/**
 * Splits optional workspace hints + conversation context + current user draft into a static
 * cacheable prefix (`"Context: ...\n\nAssistant: ...\n\nUser:"`, with no trailing space so BPE
 * word merges stay aligned across keystrokes) and the dynamic user draft (`" " + prefix`).
 */
export function splitPromptContext(
  prefix: string,
  conversationTail?: ConversationTurn[],
  maxContextChars = 1400,
  contextHints?: readonly string[],
): SplitPromptContext {
  const cleanHints = (contextHints ?? [])
    .map((h) => h.trim())
    .filter((h) => h.length > 0)
    .slice(0, 12);

  const hintHeader = cleanHints.length > 0 ? `Context: ${cleanHints.join(", ").slice(0, 240)}` : "";
  const turnBudget = Math.max(120, maxContextChars - (hintHeader ? hintHeader.length + 2 : 0));

  // Keep the most recent turns that fit within turnBudget
  const formattedTurns: string[] = [];
  let usedChars = 0;

  if (conversationTail && conversationTail.length > 0) {
    for (let i = conversationTail.length - 1; i >= 0; i--) {
      const turn = conversationTail[i];
      const text = turn.text.trim();
      if (!text) continue;

      const label = turn.role === "assistant" ? "Assistant" : "User";
      const remaining = turnBudget - usedChars;
      if (remaining <= 40) break;

      let body = text;
      if (body.length > remaining) {
        // Keep the tail of the turn (most relevant to the follow-up prompt)
        body = `…${body.slice(-(remaining - 1)).trimStart()}`;
      }
      const block = `${label}: ${body}`;
      formattedTurns.unshift(block);
      usedChars += block.length + 2;
    }
  }

  const sections: string[] = [];
  if (hintHeader) sections.push(hintHeader);
  if (formattedTurns.length > 0) sections.push(...formattedTurns);

  if (sections.length === 0) {
    return { staticPrefix: "", draft: prefix };
  }

  return {
    staticPrefix: `${sections.join("\n\n")}\n\nUser:`,
    draft: ` ${prefix}`,
  };
}

/**
 * Formats optional workspace hints + conversation context + current user draft into plain
 * `Context: ...\n\nAssistant: ...\n\nUser: <draft>` framing without chat-template special tokens.
 *
 * Empirically, omitting `<|im_start|>`/`<|im_end|>` keeps SFT models (such as LFM2 and
 * SmolLM2-Instruct) in pure text-continuation mode while leveraging their familiarity with
 * natural human follow-up prompts.
 */
export function formatPromptContext(
  prefix: string,
  conversationTail?: ConversationTurn[],
  maxContextChars = 1400,
  contextHints?: readonly string[],
): string {
  const { staticPrefix, draft } = splitPromptContext(
    prefix,
    conversationTail,
    maxContextChars,
    contextHints,
  );
  return staticPrefix + draft;
}

export interface TrimCompletionOptions {
  /** Stop at comma after at least this many words (0 disables). Default `3`. */
  stopCommaAfterWords?: number;
}

const HARD_STOPS = ["\n", "Assistant:", "User:", "###"];

/**
 * Trims a raw model continuation cleanly at line breaks, turn markers, sentence endings,
 * or (optionally) a trailing comma after enough words so ghost text stays crisp.
 */
export function trimCompletion(rawText: string, options: TrimCompletionOptions = {}): string {
  if (!rawText) return "";

  let cut = rawText.length;
  for (const stop of HARD_STOPS) {
    const idx = rawText.indexOf(stop);
    if (idx >= 0 && idx < cut) cut = idx;
  }

  const bounded = rawText.slice(0, cut);

  // Stop after sentence-ending punctuation followed by whitespace or end-of-string
  const punctIdx = bounded.search(/[.?!](?:\s|$)/);
  if (punctIdx >= 0) {
    cut = punctIdx + 1;
  }

  let result = rawText.slice(0, cut);

  const commaWords = options.stopCommaAfterWords ?? 3;
  if (commaWords > 0) {
    const commaIdx = result.indexOf(",");
    if (commaIdx > 0) {
      const beforeComma = result.slice(0, commaIdx).trim();
      const wordCount = beforeComma ? beforeComma.split(/\s+/).length : 0;
      if (wordCount >= commaWords) {
        result = result.slice(0, commaIdx);
      }
    }
  }

  return result;
}

/**
 * Extracts the next word chunk (including any leading whitespace) from a ghost suggestion
 * for word-by-word acceptance (`Alt+ArrowRight` / `Ctrl+ArrowRight`).
 */
export function extractNextWord(suggestion: string): { accepted: string; remaining: string } {
  if (!suggestion) return { accepted: "", remaining: "" };
  const match = suggestion.match(/^(\s*\S+|\s+)/);
  if (!match) return { accepted: suggestion, remaining: "" };
  const accepted = match[0];
  return { accepted, remaining: suggestion.slice(accepted.length) };
}

/**
 * Zero-flicker typeahead: if the user appended characters that match the start of the active
 * ghost suggestion, returns the sliced remaining suggestion; otherwise returns `null`.
 */
export function sliceTypeahead(
  currentValue: string,
  previousValue: string,
  activeSuggestion: string,
): string | null {
  if (!activeSuggestion) return null;
  if (currentValue.length <= previousValue.length) return null;
  if (!currentValue.startsWith(previousValue)) return null;
  const typed = currentValue.slice(previousValue.length);
  if (!activeSuggestion.startsWith(typed)) return null;
  return activeSuggestion.slice(typed.length);
}

/**
 * Multi-candidate zero-flicker typeahead: when the user appends characters matching *any*
 * active candidate, slices all matching candidates and automatically switches to the matching
 * branch in 0 ms without a new model call. Returns `null` when no candidate matches.
 */
export function selectTypeaheadCandidates(
  currentValue: string,
  previousValue: string,
  candidates: readonly CompletionCandidate[],
  activeIndex: number,
): { candidates: CompletionCandidate[]; activeIndex: number } | null {
  if (candidates.length === 0) return null;
  if (currentValue.length <= previousValue.length) return null;
  if (!currentValue.startsWith(previousValue)) return null;

  const typed = currentValue.slice(previousValue.length);
  const next: CompletionCandidate[] = [];
  let nextActiveIndex = 0;

  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (!c.text.startsWith(typed)) continue;
    const remaining = c.text.slice(typed.length);
    if (remaining.length === 0) {
      // Exact consumption of a candidate — only return empty if nothing else extends it
      continue;
    }
    if (i === activeIndex) {
      nextActiveIndex = next.length;
    }
    next.push({ ...c, text: remaining });
  }

  if (next.length === 0) return null;
  return { candidates: next, activeIndex: nextActiveIndex };
}

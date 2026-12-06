export interface HealPlan {
  /** Number of trailing tokens popped from the tokenized prompt. */
  poppedCount: number;
  /** Combined text of the popped tokens (e.g. `" "`, `" memo"`, `" Rückm"`). */
  tail: string;
  /** The popped token IDs in original order (used if multi-token step-down is needed). */
  fallbackIds: number[];
  /** Prompt token IDs with the trailing `poppedCount` tokens removed. */
  trimmedIds: number[];
}

export type DecodeTokenFn = (ids: number[]) => string;

/**
 * Computes a Guidance-style word-boundary token healing plan.
 *
 * Why this matters:
 * 1. Trailing spaces (`"commit and "`) split into an orphan space token in BPE tokenizers,
 *    causing severe continuation degradation unless popped and healed onto the next word.
 * 2. Multi-token partial words (e.g., `"prevent memo"` -> `[" mem", "o"]`) lock out single-token
 *    completions (`" memory"`) if only 1 token is popped. Walking back up to `maxPop` tokens to
 *    the leading whitespace/delimiter allows healing the whole word, while retaining `fallbackIds`
 *    so compound words (`" Rückm"` -> `[" Rück", "m"]`) can step down to healing the final token
 *    (`"m"` -> `"meldung"`) when no single vocab token starts with `" Rückm"`.
 */
export function computeHealPlan(
  fullIds: readonly number[],
  decode: DecodeTokenFn,
  maxPop = 3,
): HealPlan | null {
  if (fullIds.length < 2) return null;

  const limit = Math.min(maxPop, fullIds.length - 1);
  const lastId = fullIds[fullIds.length - 1];
  const lastTail = decode([lastId]);
  if (!lastTail) return null;

  // If the last token is a mid-word continuation (doesn't start with whitespace/slash and ends
  // with a word character), walk back to the start of the partial word.
  if (!/^[\s/\n\t]/.test(lastTail) && /[A-Za-z0-9\u00C0-\u024F_-]$/.test(lastTail)) {
    for (let k = limit; k >= 2; k--) {
      const slice = fullIds.slice(-k);
      const candTail = decode(slice);
      if (/^[\s/][A-Za-z0-9\u00C0-\u024F_-]+$/.test(candTail)) {
        return {
          poppedCount: k,
          tail: candTail,
          fallbackIds: [...slice],
          trimmedIds: fullIds.slice(0, -k),
        };
      }
    }
  }

  return {
    poppedCount: 1,
    tail: lastTail,
    fallbackIds: [lastId],
    trimmedIds: fullIds.slice(0, -1),
  };
}

/** Fast O(V log K) min-heap scan returning top-K `[logit, tokenId]` pairs sorted descending. */
export function topKIndices(logits: ArrayLike<number>, k: number): Array<[number, number]> {
  const heap: Array<[number, number]> = [];
  const limit = Math.min(k, logits.length);
  if (limit <= 0) return heap;

  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (heap.length < limit) {
      heap.push([v, i]);
      let idx = heap.length - 1;
      while (idx > 0) {
        const parent = (idx - 1) >> 1;
        if (heap[parent][0] <= heap[idx][0]) break;
        [heap[parent], heap[idx]] = [heap[idx], heap[parent]];
        idx = parent;
      }
    } else if (v > heap[0][0]) {
      heap[0] = [v, i];
      let idx = 0;
      const n = heap.length;
      while (true) {
        let smallest = idx;
        const left = 2 * idx + 1;
        const right = 2 * idx + 2;
        if (left < n && heap[left][0] < heap[smallest][0]) smallest = left;
        if (right < n && heap[right][0] < heap[smallest][0]) smallest = right;
        if (smallest === idx) break;
        [heap[idx], heap[smallest]] = [heap[smallest], heap[idx]];
        idx = smallest;
      }
    }
  }

  heap.sort((a, b) => b[0] - a[0]);
  return heap;
}

/** Numerically stable log-softmax probability for a specific `tokenId` over `logits`. */
export function logSoftmaxAt(
  logits: ArrayLike<number>,
  tokenId: number,
): { logProb: number; prob: number } {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (v > maxVal) maxVal = v;
  }
  if (!Number.isFinite(maxVal)) return { logProb: -Infinity, prob: 0 };

  let sumExp = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (v > -Infinity) sumExp += Math.exp(v - maxVal);
  }
  if (sumExp <= 0) return { logProb: -Infinity, prob: 0 };

  const logProb = logits[tokenId] - maxVal - Math.log(sumExp);
  return { logProb, prob: Math.exp(logProb) };
}

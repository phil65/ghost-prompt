import {
  AutoModelForCausalLM,
  AutoTokenizer,
  DynamicCache,
  InterruptableStoppingCriteria,
  LogitsProcessor,
  LogitsProcessorList,
  Tensor,
  env,
} from "@huggingface/transformers";
import { computeHealPlan, logSoftmaxAt, topKIndices, type HealPlan } from "./healing.js";
import type { CompletionCandidate, CompletionResult, LoadProgress } from "./types.js";
import type { WorkerInboundMessage, WorkerOutboundMessage } from "./webgpu.js";

interface WorkerScope {
  crossOriginIsolated?: boolean;
  onmessage: ((event: MessageEvent<WorkerInboundMessage>) => void) | null;
  postMessage(message: WorkerOutboundMessage): void;
}

interface TokenizerLike {
  eos_token_id?: number | null;
  (text: string): { input_ids: { data: BigInt64Array | number[]; dims: number[] }; attention_mask: unknown };
  decode(ids: number[], opts?: { skip_special_tokens?: boolean }): string;
}

interface ModelLike {
  generate(options: Record<string, unknown>): Promise<{ data: BigInt64Array | number[] }>;
  dispose(): Promise<void>;
}

const workerSelf = globalThis as unknown as WorkerScope;

env.allowLocalModels = false;
env.useBrowserCache = true;
if (!workerSelf.crossOriginIsolated) {
  const wasm = env.backends.onnx.wasm;
  if (wasm) wasm.numThreads = 1;
}

let tokenizer: TokenizerLike | null = null;
let model: ModelLike | null = null;
let activeStop: InterruptableStoppingCriteria | null = null;

interface SnapshotEntry {
  key: string;
  type: Tensor["type"];
  dims: number[];
  data:
    | Uint8Array
    | Uint16Array
    | Uint32Array
    | Int8Array
    | Int16Array
    | Int32Array
    | Float32Array
    | Float64Array
    | BigInt64Array
    | BigUint64Array;
}

interface StaticPrefixSnapshot {
  prefixKey: string;
  tokenIds: number[];
  entries: SnapshotEntry[];
}

/**
 * Static turn-boundary KV/conv cache snapshot stored as plain CPU TypedArrays (~3.6 MB for
 * 300 tokens on LFM2-700M). Zero persistent GPU buffers are held between calls; working caches
 * are cloned per completion and explicitly disposed in `finally` (verified flat GPU RSS across
 * 60 rapid cancel cycles).
 */
let staticSnapshot: StaticPrefixSnapshot | null = null;

interface RecordedStep {
  tokenId: number;
  prob: number;
  logProb: number;
  /** True when this step only replayed an already-typed prefix token during multi-token fallback. */
  isReplay: boolean;
}

class GhostLogitsProcessor extends LogitsProcessor {
  private readonly tokenizer: TokenizerLike;
  private readonly heal: HealPlan | null;
  private readonly onNewToken?: (steps: RecordedStep[]) => void;
  private step = 0;
  private healedFullWord = false;
  readonly steps: RecordedStep[] = [];

  constructor(tok: TokenizerLike, heal: HealPlan | null, onNewToken?: (steps: RecordedStep[]) => void) {
    super();
    this.tokenizer = tok;
    this.heal = heal;
    this.onNewToken = onNewToken;
  }

  _call(_inputIds: bigint[][], logits: Tensor): Tensor {
    const data = logits.data as Float32Array;
    const stepIdx = this.step++;

    // Step 0: attempt word-boundary token healing (e.g. " " -> " push", " memo" -> " memory")
    if (stepIdx === 0 && this.heal) {
      const matched = this.applyPrefixMask(data, this.heal.tail);
      if (matched) {
        this.healedFullWord = true;
        this.steps.push({ ...matched, isReplay: false });
        this.onNewToken?.(this.steps);
        return logits;
      }

      // Multi-token compound fallback (e.g. " Rückm" -> [" Rück", "m"]):
      // replay token 0 and step down to heal the final popped token on its step.
      const forced = this.heal.fallbackIds[0];
      const { prob, logProb } = logSoftmaxAt(data, forced);
      for (let i = 0; i < data.length; i++) {
        if (i !== forced) data[i] = -Infinity;
      }
      this.steps.push({ tokenId: forced, prob, logProb, isReplay: true });
      return logits;
    }

    // Replay remaining popped tokens in multi-token fallback, healing the last one
    if (this.heal && !this.healedFullWord && stepIdx < this.heal.fallbackIds.length) {
      const isLastFallback = stepIdx === this.heal.fallbackIds.length - 1;
      if (isLastFallback) {
        const lastTail = this.tokenizer.decode([this.heal.fallbackIds[stepIdx]], {
          skip_special_tokens: false,
        });
        const matched = this.applyPrefixMask(data, lastTail);
        if (matched) {
          this.healedFullWord = true;
          this.steps.push({ ...matched, isReplay: false });
          this.onNewToken?.(this.steps);
          return logits;
        }
      }

      const forced = this.heal.fallbackIds[stepIdx];
      const { prob, logProb } = logSoftmaxAt(data, forced);
      for (let i = 0; i < data.length; i++) {
        if (i !== forced) data[i] = -Infinity;
      }
      this.steps.push({ tokenId: forced, prob, logProb, isReplay: true });
      return logits;
    }

    // Standard greedy step
    let bestId = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] > bestVal) {
        bestVal = data[i];
        bestId = i;
      }
    }
    const { prob, logProb } = logSoftmaxAt(data, bestId);
    this.steps.push({ tokenId: bestId, prob, logProb, isReplay: false });
    this.onNewToken?.(this.steps);
    return logits;
  }

  private applyPrefixMask(
    data: Float32Array,
    prefix: string,
  ): { tokenId: number; prob: number; logProb: number } | null {
    const top = topKIndices(data, 512);
    const allowed = new Set<number>();
    for (const [, id] of top) {
      const dec = this.tokenizer.decode([id], { skip_special_tokens: false });
      if (dec.startsWith(prefix)) {
        allowed.add(id);
      }
    }
    if (allowed.size === 0) return null;

    let bestId = -1;
    let bestVal = -Infinity;
    for (const id of allowed) {
      if (data[id] > bestVal) {
        bestVal = data[id];
        bestId = id;
      }
    }
    for (let i = 0; i < data.length; i++) {
      if (!allowed.has(i)) data[i] = -Infinity;
    }
    const { prob, logProb } = logSoftmaxAt(data, bestId);
    return { tokenId: bestId, prob, logProb };
  }
}

function summarizeSteps(
  tok: TokenizerLike,
  steps: RecordedStep[],
  healTail: string | null,
): { text: string; p0: number; geoMeanP: number; newTokenCount: number } {
  const eos = tok.eos_token_id;
  const ids: number[] = [];
  const emitted: RecordedStep[] = [];

  for (const s of steps) {
    if (eos !== undefined && eos !== null && s.tokenId === eos) break;
    ids.push(s.tokenId);
    if (!s.isReplay) emitted.push(s);
  }

  let decoded = tok.decode(ids, { skip_special_tokens: true });
  if (healTail && decoded.startsWith(healTail)) {
    decoded = decoded.slice(healTail.length);
  }
  // A character of several tokens that is not complete yet
  decoded = decoded.replace(/\uFFFD+$/, "");

  // Skip an initial healed token if it only reproduced `healTail` without adding any new characters
  let scoringSteps = emitted;
  if (healTail && emitted.length > 1) {
    const firstDec = tok.decode([emitted[0].tokenId], { skip_special_tokens: true });
    if (firstDec === healTail) {
      scoringSteps = emitted.slice(1);
    }
  }
  const p0 = scoringSteps.length > 0 ? scoringSteps[0].prob : 0;
  const geoMeanP =
    scoringSteps.length > 0 ? Math.exp(scoringSteps.reduce((sum, s) => sum + s.logProb, 0) / scoringSteps.length) : 0;

  return {
    text: decoded,
    p0: Number(p0.toFixed(4)),
    geoMeanP: Number(geoMeanP.toFixed(4)),
    newTokenCount: emitted.length,
  };
}

async function handleInit(
  reqId: number,
  payload: { modelId: string; dtype: "q4f16" | "q4"; wasmPaths?: string },
): Promise<{ modelId: string; dtype: string; loadMs: number; warmupMs: number }> {
  if (payload.wasmPaths && env.backends.onnx.wasm) {
    env.backends.onnx.wasm.wasmPaths = payload.wasmPaths;
  }

  if (model) {
    staticSnapshot = null;
    const prev = model;
    model = null;
    tokenizer = null;
    await prev.dispose();
  }

  const t0 = performance.now();
  const nextTokenizer = (await AutoTokenizer.from_pretrained(payload.modelId)) as unknown as TokenizerLike;
  const nextModel = (await AutoModelForCausalLM.from_pretrained(payload.modelId, {
    device: "webgpu",
    dtype: payload.dtype,
    progress_callback: (info: Record<string, unknown>) => {
      const status = info.status;
      if (status === "initiate" || status === "progress" || status === "done") {
        const progress: LoadProgress = {
          status,
          file: typeof info.file === "string" ? info.file : undefined,
          loaded: typeof info.loaded === "number" ? info.loaded : undefined,
          total: typeof info.total === "number" ? info.total : undefined,
          progress: typeof info.progress === "number" ? info.progress : undefined,
        };
        workerSelf.postMessage({ id: reqId, event: "progress", progress });
      }
    },
  })) as unknown as ModelLike;

  // 2-token warmup to compile WebGPU shaders ahead of first keystroke
  const tWarm = performance.now();
  try {
    const warmInp = nextTokenizer("Hello");
    await nextModel.generate({ ...warmInp, max_new_tokens: 2, do_sample: false });
  } catch (err) {
    await nextModel.dispose().catch(() => {});
    throw err;
  }
  const warmupMs = Math.round(performance.now() - tWarm);

  tokenizer = nextTokenizer;
  model = nextModel;

  return {
    modelId: payload.modelId,
    dtype: payload.dtype,
    loadMs: Math.round(performance.now() - t0),
    warmupMs,
  };
}

async function ensureStaticSnapshot(staticPrefix: string): Promise<StaticPrefixSnapshot | null> {
  if (!model || !tokenizer || !staticPrefix) return null;
  if (staticSnapshot && staticSnapshot.prefixKey === staticPrefix) {
    return staticSnapshot;
  }

  const inp = tokenizer(staticPrefix);
  const tokenIds = Array.from(inp.input_ids.data as Iterable<number | bigint>, Number);
  if (tokenIds.length < 12) return null;

  const tempCache = new DynamicCache();
  try {
    await model.generate({
      ...inp,
      max_new_tokens: 1,
      do_sample: false,
      past_key_values: tempCache,
    });

    const entries: SnapshotEntry[] = [];
    for (const key of Object.keys(tempCache)) {
      const tensor = tempCache[key] as Tensor & {
        ort_tensor?: { getData(): Promise<SnapshotEntry["data"]> };
      };
      const raw = tensor.ort_tensor?.getData
        ? await tensor.ort_tensor.getData()
        : (tensor.data as SnapshotEntry["data"]);
      entries.push({
        key,
        type: tensor.type,
        dims: [...tensor.dims],
        data: raw.slice() as SnapshotEntry["data"],
      });
    }

    staticSnapshot = { prefixKey: staticPrefix, tokenIds, entries };
    return staticSnapshot;
  } finally {
    await tempCache.dispose();
  }
}

function cloneSnapshotToDynamicCache(snapshot: StaticPrefixSnapshot): DynamicCache {
  const entriesObj: Record<string, Tensor> = Object.create(null);
  for (const entry of snapshot.entries) {
    entriesObj[entry.key] = new Tensor(entry.type, entry.data.slice(), entry.dims);
  }
  return new DynamicCache(entriesObj);
}

function isTokenPrefixAligned(fullIds: readonly number[], prefixIds: readonly number[]): boolean {
  if (fullIds.length <= prefixIds.length) return false;
  for (let i = 0; i < prefixIds.length; i++) {
    if (fullIds[i] !== prefixIds[i]) return false;
  }
  return true;
}

interface BranchSeed {
  tokenId: number;
  prob: number;
  logProb: number;
  decoded: string;
}

/**
 * Captures top-K distinct word-boundary-healed first tokens during the step-0 prefill pass
 * for batched multi-candidate decoding.
 */
class BranchCaptureProcessor extends LogitsProcessor {
  private readonly tokenizer: TokenizerLike;
  private readonly heal: HealPlan | null;
  private readonly maxBranches: number;
  private readonly minBranchProb: number;
  private readonly captureStop: InterruptableStoppingCriteria;
  private step = 0;
  private healedFullWord = false;
  readonly branches: BranchSeed[] = [];
  readonly replayedPrefixIds: number[] = [];

  constructor(
    tok: TokenizerLike,
    heal: HealPlan | null,
    maxBranches: number,
    captureStop: InterruptableStoppingCriteria,
    minBranchProb = 0.1,
  ) {
    super();
    this.tokenizer = tok;
    this.heal = heal;
    this.maxBranches = maxBranches;
    this.captureStop = captureStop;
    this.minBranchProb = minBranchProb;
  }

  _call(_inputIds: bigint[][], logits: Tensor): Tensor {
    const data = logits.data as Float32Array;
    const stepIdx = this.step++;

    if (stepIdx === 0 && this.heal) {
      const outcome = this.captureTopMatching(data, this.heal.tail);
      if (outcome === "captured") {
        this.healedFullWord = true;
        this.captureStop.interrupt();
        return logits;
      }
      if (outcome === "replay_exact") {
        // Complete word (e.g. "can" with no trailing space): replay exact tail token
        // and branch on the following word at step 1.
        this.healedFullWord = true;
        return logits;
      }
      // Compound multi-token fallback: replay first popped token
      const forced = this.heal.fallbackIds[0];
      this.replayedPrefixIds.push(forced);
      for (let i = 0; i < data.length; i++) {
        if (i !== forced) data[i] = -Infinity;
      }
      return logits;
    }

    if (this.heal && !this.healedFullWord && stepIdx < this.heal.fallbackIds.length) {
      const isLast = stepIdx === this.heal.fallbackIds.length - 1;
      if (isLast) {
        const lastTail = this.tokenizer.decode([this.heal.fallbackIds[stepIdx]], {
          skip_special_tokens: false,
        });
        const outcome = this.captureTopMatching(data, lastTail);
        if (outcome === "captured") {
          this.healedFullWord = true;
          this.captureStop.interrupt();
          return logits;
        }
        if (outcome === "replay_exact") {
          this.healedFullWord = true;
          return logits;
        }
      }
      const forced = this.heal.fallbackIds[stepIdx];
      this.replayedPrefixIds.push(forced);
      for (let i = 0; i < data.length; i++) {
        if (i !== forced) data[i] = -Infinity;
      }
      return logits;
    }

    // Unhealed or post-exact-word step: capture top-K distinct tokens directly and stop Pass 1
    this.captureTopMatching(data, "");
    this.captureStop.interrupt();
    return logits;
  }

  private captureTopMatching(data: Float32Array, prefix: string): "captured" | "replay_exact" | "none" {
    const top = topKIndices(data, 512);
    const matching: number[] = [];
    for (const [, id] of top) {
      const dec = this.tokenizer.decode([id], { skip_special_tokens: false });
      if (!prefix || dec.startsWith(prefix)) {
        matching.push(id);
      }
    }
    if (matching.length === 0) return "none";

    // Mask non-matching logits so logSoftmax reflects conditional branch probability
    const allowed = new Set(matching);
    for (let i = 0; i < data.length; i++) {
      if (!allowed.has(i)) data[i] = -Infinity;
    }

    const seenKeys = new Set<string>();
    const eos = this.tokenizer.eos_token_id;
    const prefixHasWord = prefix.trim().length > 0;
    for (const id of matching) {
      if (eos !== undefined && eos !== null && id === eos) continue;
      const { prob, logProb } = logSoftmaxAt(data, id);
      if (this.branches.length > 0 && prob < this.minBranchProb) break;
      const dec = this.tokenizer.decode([id], { skip_special_tokens: true });
      const rest = prefix && dec.startsWith(prefix) ? dec.slice(prefix.length) : dec;
      const isExactWord = prefixHasWord && dec === prefix;
      if (!rest.trim() && !isExactWord) continue;
      // Encourage genuinely distinct alternatives (avoid whitespace/case duplicates of the same word)
      const dedupKey = isExactWord ? "\0EXACT" : rest.trim().toLowerCase();
      if (seenKeys.has(dedupKey)) continue;
      seenKeys.add(dedupKey);
      this.branches.push({ tokenId: id, prob, logProb, decoded: dec });
      if (this.branches.length >= this.maxBranches) break;
    }

    if (this.branches.length === 0) return "none";

    // If the user typed a finished word without a trailing space (e.g. "can") and only the
    // exact word token passed the probability bar, replay it so we branch on the next word.
    if (prefixHasWord && this.branches.length === 1 && this.branches[0].decoded === prefix) {
      const exactId = this.branches[0].tokenId;
      this.branches.length = 0;
      this.replayedPrefixIds.push(exactId);
      for (let i = 0; i < data.length; i++) {
        if (i !== exactId) data[i] = -Infinity;
      }
      return "replay_exact";
    }

    return "captured";
  }
}

/** Records exact per-branch greedy token probabilities across a `batch_size = K` decode pass. */
class BatchLogprobProcessor extends LogitsProcessor {
  readonly branchSteps: RecordedStep[][];
  private readonly batchSize: number;
  private readonly onBranch0Step?: (steps: RecordedStep[]) => void;

  constructor(batchSize: number, onBranch0Step?: (steps: RecordedStep[]) => void) {
    super();
    this.batchSize = batchSize;
    this.branchSteps = Array.from({ length: batchSize }, () => []);
    this.onBranch0Step = onBranch0Step;
  }

  _call(_inputIds: bigint[][], logits: Tensor): Tensor {
    const data = logits.data as Float32Array;
    const vocabSize = Math.floor(data.length / this.batchSize);

    for (let b = 0; b < this.batchSize; b++) {
      const row = data.subarray(b * vocabSize, (b + 1) * vocabSize);
      let bestId = 0;
      let bestVal = -Infinity;
      for (let i = 0; i < vocabSize; i++) {
        if (row[i] > bestVal) {
          bestVal = row[i];
          bestId = i;
        }
      }
      const { prob, logProb } = logSoftmaxAt(row, bestId);
      this.branchSteps[b].push({ tokenId: bestId, prob, logProb, isReplay: false });
    }

    this.onBranch0Step?.(this.branchSteps[0]);
    return logits;
  }
}

async function tileCacheForBatch(cache: DynamicCache, batchSize: number): Promise<DynamicCache> {
  const entriesObj: Record<string, Tensor> = Object.create(null);
  for (const key of Object.keys(cache)) {
    const tensor = cache[key] as Tensor & {
      ort_tensor?: { getData(): Promise<SnapshotEntry["data"]> };
    };
    const src = tensor.ort_tensor?.getData ? await tensor.ort_tensor.getData() : (tensor.data as SnapshotEntry["data"]);
    const Ctor = src.constructor as new (len: number) => SnapshotEntry["data"];
    const tiled = new Ctor(src.length * batchSize);
    for (let b = 0; b < batchSize; b++) {
      (tiled as unknown as { set(arr: ArrayLike<number | bigint>, offset: number): void }).set(
        src as unknown as ArrayLike<number | bigint>,
        b * src.length,
      );
    }
    const dims = [...tensor.dims];
    dims[0] = batchSize;
    entriesObj[key] = new Tensor(tensor.type, tiled, dims);
  }
  return new DynamicCache(entriesObj);
}

async function handleCompleteMulti(
  reqId: number,
  payload: {
    prompt: string;
    staticPrefix?: string;
    maxTokens: number;
    maxCandidates: number;
    streamPartials: boolean;
  },
): Promise<CompletionResult> {
  const tok = tokenizer!;
  const m = model!;
  if (activeStop) activeStop.interrupt();
  const stop = new InterruptableStoppingCriteria();
  activeStop = stop;

  const rawInputs = tok(payload.prompt);
  const fullIds = Array.from(rawInputs.input_ids.data as Iterable<number | bigint>, Number);
  const heal = computeHealPlan(fullIds, (ids) => tok.decode(ids, { skip_special_tokens: false }));
  const trimmedIds = heal ? heal.trimmedIds : fullIds;

  let workingCache: DynamicCache | null = null;
  if (payload.staticPrefix) {
    const snap = await ensureStaticSnapshot(payload.staticPrefix);
    if (snap && isTokenPrefixAligned(trimmedIds, snap.tokenIds)) {
      workingCache = cloneSnapshotToDynamicCache(snap);
    }
  }
  const branchBaseCache = workingCache ?? new DynamicCache();

  const t0 = performance.now();
  let batchCache: DynamicCache | null = null;
  let baseCacheDisposed = false;
  try {
    // Pass 1: prefill up to the word boundary & capture top-K distinct first tokens
    const captureStop = new InterruptableStoppingCriteria();
    const capture = new BranchCaptureProcessor(tok, heal, payload.maxCandidates, captureStop);
    const captureList = new LogitsProcessorList();
    captureList.push(capture);

    const step1NewTokens = heal ? heal.poppedCount + 1 : 1;
    await m.generate({
      input_ids: new Tensor("int64", BigInt64Array.from(trimmedIds.map(BigInt)), [1, trimmedIds.length]),
      attention_mask: new Tensor("int64", BigInt64Array.from(Array(trimmedIds.length).fill(1n)), [
        1,
        trimmedIds.length,
      ]),
      past_key_values: branchBaseCache,
      max_new_tokens: step1NewTokens,
      do_sample: false,
      logits_processor: captureList,
      stopping_criteria: [stop, captureStop],
    });

    if (stop.interrupted || capture.branches.length === 0) {
      return {
        text: "",
        candidates: [],
        p0: 0,
        geoMeanP: 0,
        source: "none",
        latencyMs: Math.round(performance.now() - t0),
        aborted: stop.interrupted,
      };
    }

    const branches = capture.branches;
    const K = branches.length;
    const baseSeqLen = branchBaseCache.get_seq_length();

    // Expand the base cache from batch=1 to batch=K, then immediately free the batch=1 GPU buffers
    batchCache = await tileCacheForBatch(branchBaseCache, K);
    await branchBaseCache.dispose();
    baseCacheDisposed = true;

    const remainingTokens = Math.max(1, payload.maxTokens - 1);
    const batchProc = new BatchLogprobProcessor(
      K,
      payload.streamPartials
        ? (b0Steps) => {
            if (stop.interrupted) return;
            const steps: RecordedStep[] = [
              ...capture.replayedPrefixIds.map((id) => ({
                tokenId: id,
                prob: 1,
                logProb: 0,
                isReplay: true,
              })),
              {
                tokenId: branches[0].tokenId,
                prob: branches[0].prob,
                logProb: branches[0].logProb,
                isReplay: false,
              },
              ...b0Steps,
            ];
            const summary = summarizeSteps(tok, steps, heal?.tail ?? null);
            if (summary.newTokenCount >= 2 && summary.text.length > 0) {
              workerSelf.postMessage({
                id: reqId,
                event: "partial",
                partial: {
                  text: summary.text,
                  p0: summary.p0,
                  geoMeanP: summary.geoMeanP,
                  tokensGenerated: summary.newTokenCount,
                },
              });
            }
          }
        : undefined,
    );
    const batchLpList = new LogitsProcessorList();
    batchLpList.push(batchProc);

    // Pass 2: decode all K branches in parallel in a single batched pass
    const bInputIds = new Tensor("int64", BigInt64Array.from(branches.map((b) => BigInt(b.tokenId))), [K, 1]);
    const bMask = new Tensor("int64", BigInt64Array.from(Array(K * (baseSeqLen + 1)).fill(1n)), [K, baseSeqLen + 1]);

    await m.generate({
      input_ids: bInputIds,
      attention_mask: bMask,
      past_key_values: batchCache,
      max_new_tokens: remainingTokens,
      do_sample: false,
      logits_processor: batchLpList,
      stopping_criteria: [stop],
    });

    const latencyMs = Math.round(performance.now() - t0);
    if (stop.interrupted) {
      return {
        text: "",
        candidates: [],
        p0: 0,
        geoMeanP: 0,
        source: "none",
        latencyMs,
        aborted: true,
      };
    }

    const candidates: CompletionCandidate[] = [];
    for (let b = 0; b < K; b++) {
      const steps: RecordedStep[] = [
        ...capture.replayedPrefixIds.map((id) => ({
          tokenId: id,
          prob: 1,
          logProb: 0,
          isReplay: true,
        })),
        {
          tokenId: branches[b].tokenId,
          prob: branches[b].prob,
          logProb: branches[b].logProb,
          isReplay: false,
        },
        ...batchProc.branchSteps[b],
      ];
      const summary = summarizeSteps(tok, steps, heal?.tail ?? null);
      if (summary.text) {
        candidates.push({
          text: summary.text,
          p0: summary.p0,
          geoMeanP: summary.geoMeanP,
          source: "model",
        });
      }
    }

    const primary = candidates[0];
    return {
      text: primary?.text ?? "",
      candidates,
      p0: primary?.p0 ?? 0,
      geoMeanP: primary?.geoMeanP ?? 0,
      source: primary ? "model" : "none",
      latencyMs,
      aborted: false,
    };
  } finally {
    if (!baseCacheDisposed) await branchBaseCache.dispose();
    if (batchCache) await batchCache.dispose();
    if (activeStop === stop) activeStop = null;
  }
}

async function handleComplete(
  reqId: number,
  payload: {
    prompt: string;
    staticPrefix?: string;
    maxTokens: number;
    maxCandidates?: number;
    streamPartials: boolean;
  },
): Promise<CompletionResult> {
  if (!model || !tokenizer) {
    throw new Error("Worker model is not initialized.");
  }

  if ((payload.maxCandidates ?? 1) > 1) {
    return handleCompleteMulti(reqId, {
      ...payload,
      maxCandidates: Math.min(5, payload.maxCandidates ?? 1),
    });
  }

  if (activeStop) activeStop.interrupt();
  const stop = new InterruptableStoppingCriteria();
  activeStop = stop;

  const tok = tokenizer;
  const rawInputs = tok(payload.prompt);
  const fullIds = Array.from(rawInputs.input_ids.data as Iterable<number | bigint>, Number);
  const heal = computeHealPlan(fullIds, (ids) => tok.decode(ids, { skip_special_tokens: false }));

  const trimmedIds = heal ? heal.trimmedIds : fullIds;
  const extraTokens = heal ? heal.poppedCount : 0;

  let workingCache: DynamicCache | null = null;
  if (payload.staticPrefix) {
    const snap = await ensureStaticSnapshot(payload.staticPrefix);
    if (snap && isTokenPrefixAligned(trimmedIds, snap.tokenIds)) {
      workingCache = cloneSnapshotToDynamicCache(snap);
    }
  }

  const inputs: Record<string, unknown> = {
    input_ids: new Tensor("int64", BigInt64Array.from(trimmedIds.map(BigInt)), [1, trimmedIds.length]),
    attention_mask: new Tensor("int64", BigInt64Array.from(Array(trimmedIds.length).fill(1n)), [1, trimmedIds.length]),
  };

  const proc = new GhostLogitsProcessor(
    tok,
    heal,
    payload.streamPartials
      ? (steps) => {
          if (stop.interrupted) return;
          const summary = summarizeSteps(tok, steps, heal?.tail ?? null);
          if (summary.newTokenCount >= 2 && summary.text.length > 0) {
            workerSelf.postMessage({
              id: reqId,
              event: "partial",
              partial: {
                text: summary.text,
                p0: summary.p0,
                geoMeanP: summary.geoMeanP,
                tokensGenerated: summary.newTokenCount,
              },
            });
          }
        }
      : undefined,
  );

  const lpList = new LogitsProcessorList();
  lpList.push(proc);

  const t0 = performance.now();
  try {
    const genOpts: Record<string, unknown> = {
      ...inputs,
      max_new_tokens: payload.maxTokens + extraTokens,
      do_sample: false,
      logits_processor: lpList,
      stopping_criteria: [stop],
    };
    if (workingCache) {
      genOpts.past_key_values = workingCache;
    }
    await model.generate(genOpts);
  } finally {
    // Explicit disposal is mandatory whenever `past_key_values` is passed to generate()
    if (workingCache) {
      await workingCache.dispose();
    }
    if (activeStop === stop) activeStop = null;
  }
  const latencyMs = Math.round(performance.now() - t0);

  const summary = summarizeSteps(tok, proc.steps, heal?.tail ?? null);
  return {
    text: stop.interrupted ? "" : summary.text,
    p0: summary.p0,
    geoMeanP: summary.geoMeanP,
    source: stop.interrupted ? "none" : "model",
    latencyMs,
    aborted: stop.interrupted,
  };
}

let queue: Promise<void> = Promise.resolve();
/** The completion that waits for its turn in `queue`; `null` after a cancel. A newer one replaces it. */
let waitingId: number | null = null;
/** The completion that runs. */
let runningId: number | null = null;

workerSelf.onmessage = (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === "cancel") {
    if (msg.targetId !== undefined && msg.targetId === waitingId) waitingId = null;
    if (msg.targetId === undefined || msg.targetId === runningId) activeStop?.interrupt();
    workerSelf.postMessage({ id: msg.id, ok: true, result: { cancelled: true } });
    return;
  }

  if (msg.type === "complete") {
    activeStop?.interrupt();
    waitingId = msg.id;
  } else if (msg.type === "dispose") {
    activeStop?.interrupt();
    waitingId = null;
  }

  queue = queue.then(async () => {
    try {
      let result: unknown;
      if (msg.type === "init") {
        result = await handleInit(msg.id, msg.payload);
      } else if (msg.type === "prewarm") {
        const snap = await ensureStaticSnapshot(msg.payload.staticPrefix);
        result = { prewarmed: Boolean(snap), tokens: snap?.tokenIds.length ?? 0 };
      } else if (msg.type === "complete") {
        if (waitingId === msg.id) {
          waitingId = null;
          runningId = msg.id;
          try {
            result = await handleComplete(msg.id, msg.payload);
          } finally {
            runningId = null;
          }
        } else {
          result = { text: "", p0: 0, geoMeanP: 0, source: "none", latencyMs: 0, aborted: true };
        }
      } else if (msg.type === "clearCache") {
        if (typeof caches !== "undefined") {
          const cache = await caches.open("transformers-cache");
          const keys = await cache.keys();
          await Promise.all(
            keys.filter((req) => req.url.includes(msg.payload.modelId)).map((req) => cache.delete(req)),
          );
        }
        result = { cleared: true };
      } else if (msg.type === "dispose") {
        if (activeStop) activeStop.interrupt();
        staticSnapshot = null;
        if (model) {
          await model.dispose();
          model = null;
        }
        tokenizer = null;
        result = { disposed: true };
      }
      workerSelf.postMessage({ id: msg.id, ok: true, result });
    } catch (err) {
      workerSelf.postMessage({
        id: msg.id,
        ok: false,
        error: err instanceof Error ? err.stack || err.message : String(err),
      });
    }
  });
};

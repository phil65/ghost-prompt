import {
  AutoModelForCausalLM,
  AutoTokenizer,
  InterruptableStoppingCriteria,
  LogitsProcessor,
  LogitsProcessorList,
  Tensor,
  env,
} from "@huggingface/transformers";
import { computeHealPlan, logSoftmaxAt, topKIndices, type HealPlan } from "./healing.js";
import type { CompletionResult, LoadProgress } from "./types.js";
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
let loadedModelId: string | null = null;
let loadedDtype: string | null = null;
let activeStop: InterruptableStoppingCriteria | null = null;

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

  constructor(
    tok: TokenizerLike,
    heal: HealPlan | null,
    onNewToken?: (steps: RecordedStep[]) => void,
  ) {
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
    scoringSteps.length > 0
      ? Math.exp(scoringSteps.reduce((sum, s) => sum + s.logProb, 0) / scoringSteps.length)
      : 0;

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

  if (model && (loadedModelId !== payload.modelId || loadedDtype !== payload.dtype)) {
    await model.dispose();
    model = null;
  }

  const t0 = performance.now();
  tokenizer = (await AutoTokenizer.from_pretrained(payload.modelId)) as unknown as TokenizerLike;
  model = (await AutoModelForCausalLM.from_pretrained(payload.modelId, {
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

  loadedModelId = payload.modelId;
  loadedDtype = payload.dtype;

  // 2-token warmup to compile WebGPU shaders ahead of first keystroke
  const tWarm = performance.now();
  const warmInp = tokenizer("Hello");
  await model.generate({ ...warmInp, max_new_tokens: 2, do_sample: false });
  const warmupMs = Math.round(performance.now() - tWarm);

  return {
    modelId: payload.modelId,
    dtype: payload.dtype,
    loadMs: Math.round(performance.now() - t0),
    warmupMs,
  };
}

async function handleComplete(
  reqId: number,
  payload: { prompt: string; maxTokens: number; streamPartials: boolean },
): Promise<CompletionResult> {
  if (!model || !tokenizer) {
    throw new Error("Worker model is not initialized.");
  }

  if (activeStop) activeStop.interrupt();
  const stop = new InterruptableStoppingCriteria();
  activeStop = stop;

  const tok = tokenizer;
  const rawInputs = tok(payload.prompt);
  const fullIds = Array.from(rawInputs.input_ids.data as Iterable<number | bigint>, Number);
  const heal = computeHealPlan(fullIds, (ids) => tok.decode(ids, { skip_special_tokens: false }));

  let inputs: Record<string, unknown> = rawInputs as Record<string, unknown>;
  let extraTokens = 0;
  if (heal) {
    const trimmed = heal.trimmedIds.map(BigInt);
    inputs = {
      input_ids: new Tensor("int64", BigInt64Array.from(trimmed), [1, trimmed.length]),
      attention_mask: new Tensor(
        "int64",
        BigInt64Array.from(Array(trimmed.length).fill(1n)),
        [1, trimmed.length],
      ),
    };
    extraTokens = heal.poppedCount;
  }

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
  // Do NOT pass `past_key_values` or `return_dict_in_generate: true` so transformers.js v4
  // automatically disposes all intermediate GPU KV/conv tensors (verified zero VRAM leak).
  await model.generate({
    ...inputs,
    max_new_tokens: payload.maxTokens + extraTokens,
    do_sample: false,
    logits_processor: lpList,
    stopping_criteria: [stop],
  });
  const latencyMs = Math.round(performance.now() - t0);

  if (activeStop === stop) activeStop = null;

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

workerSelf.onmessage = (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === "cancel") {
    if (activeStop) activeStop.interrupt();
    workerSelf.postMessage({ id: msg.id, ok: true, result: { cancelled: true } });
    return;
  }

  if (msg.type === "complete" && activeStop) {
    activeStop.interrupt();
  }

  queue = queue.then(async () => {
    try {
      let result: unknown;
      if (msg.type === "init") {
        result = await handleInit(msg.id, msg.payload);
      } else if (msg.type === "complete") {
        result = await handleComplete(msg.id, msg.payload);
      } else if (msg.type === "clearCache") {
        if (typeof caches !== "undefined") {
          const cache = await caches.open("transformers-cache");
          const keys = await cache.keys();
          await Promise.all(
            keys
              .filter((req) => req.url.includes(msg.payload.modelId))
              .map((req) => cache.delete(req)),
          );
        }
        result = { cleared: true };
      } else if (msg.type === "dispose") {
        if (activeStop) activeStop.interrupt();
        if (model) {
          await model.dispose();
          model = null;
        }
        loadedModelId = null;
        loadedDtype = null;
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

import { checkWebGpuSupport } from "./capabilities.js";
import {
  MODEL_PRESETS,
  type CompletionPartial,
  type CompletionProvider,
  type CompletionRequest,
  type CompletionResult,
  type LoadProgress,
  type ModelPresetId,
  type SupportStatus,
} from "./types.js";

export interface WebGpuWorkerOptions {
  /** Model preset (`"quality"` = LFM2-700M, `"fast"` = LFM2-350M) or explicit HF ONNX repo ID. Default `"quality"`. */
  model?: ModelPresetId | (string & {});
  /** Override quantization dtype (`"q4f16"` when `shader-f16` is present, else `"q4"`). */
  dtype?: "auto" | "q4f16" | "q4";
  /** Allow WebGPU model loading on mobile devices (default `false`). */
  allowMobile?: boolean;
  /** Custom URL or path for `onnxruntime-web` WASM glue files (optional). */
  wasmPaths?: string;
  /**
   * Factory returning a module Web Worker running `ghost-prompt/webgpu/worker`.
   *
   * Most bundlers (Vite, Webpack 5, Bun, Next.js) require a static `new Worker(new URL(...), { type: "module" })`
   * call site in consumer code or a pre-bundled worker URL. If omitted, falls back to
   * `new Worker(new URL("./webgpu-worker.js", import.meta.url), { type: "module" })`.
   */
  createWorker?: () => Worker;
}

export type WorkerInboundMessage =
  | {
      id: number;
      type: "init";
      payload: {
        modelId: string;
        dtype: "q4f16" | "q4";
        wasmPaths?: string;
      };
    }
  | {
      id: number;
      type: "prewarm";
      payload: {
        staticPrefix: string;
      };
    }
  | {
      id: number;
      type: "complete";
      payload: {
        prompt: string;
        staticPrefix?: string;
        maxTokens: number;
        maxCandidates: number;
        streamPartials: boolean;
      };
    }
  /** Cancels the completion with the id `targetId`, or without it the running one. */
  | { id: number; type: "cancel"; targetId?: number }
  | { id: number; type: "clearCache"; payload: { modelId: string } }
  | { id: number; type: "dispose" };

export type WorkerOutboundMessage =
  | { id: number; event: "progress"; progress: LoadProgress }
  | { id: number; event: "partial"; partial: CompletionPartial }
  | { id: number; ok: true; result: unknown }
  | { id: number; ok: false; error: string };

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: (progress: LoadProgress) => void;
  onPartial?: (partial: CompletionPartial) => void;
}

export function resolveModelId(model: ModelPresetId | string = "quality"): string {
  if (model in MODEL_PRESETS) {
    return MODEL_PRESETS[model as ModelPresetId].modelId;
  }
  return model;
}

/**
 * In-browser WebGPU `CompletionProvider` backed by a dedicated Web Worker running
 * `@huggingface/transformers` v4 (`LFM2-700M-ONNX` or `LFM2-350M-ONNX`).
 *
 * - Requires a real WebGPU adapter (`await navigator.gpu.requestAdapter()`).
 * - Uses `q4f16` when `shader-f16` is supported, otherwise `q4`.
 * - Cooperative single-flight cancellation + automatic GPU buffer disposal (zero VRAM leak).
 */
export class WebGpuWorkerProvider implements CompletionProvider {
  readonly id: string;
  readonly modelId: string;
  private readonly options: WebGpuWorkerOptions;
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingCall>();
  private supportCache: SupportStatus | null = null;
  private loaded = false;
  /** The running load, which parallel `load()` calls share. */
  private loading: Promise<void> | null = null;
  private progressListeners: Array<(progress: LoadProgress) => void> = [];
  /** Counts `dispose()` calls, so that a load notices one. */
  private generation = 0;

  constructor(options: WebGpuWorkerOptions = {}) {
    this.options = options;
    this.modelId = resolveModelId(options.model ?? "quality");
    this.id = `webgpu:${this.modelId}`;
  }

  async isSupported(): Promise<SupportStatus> {
    if (!this.supportCache) {
      this.supportCache = await checkWebGpuSupport({ allowMobile: this.options.allowMobile });
    }
    return this.supportCache;
  }

  async load(onProgress?: (progress: LoadProgress) => void): Promise<void> {
    if (this.loaded) return;
    if (!this.loading) {
      this.progressListeners = [];
      const loading = this.startLoad().finally(() => {
        if (this.loading === loading) this.loading = null;
      });
      this.loading = loading;
    }
    if (onProgress) this.progressListeners.push(onProgress);
    await this.loading;
  }

  private async startLoad(): Promise<void> {
    const generation = this.generation;
    const checkDisposed = () => {
      if (this.generation !== generation) throw new Error("WebGpuWorkerProvider disposed.");
    };

    const support = await this.isSupported();
    checkDisposed();
    if (!support.supported) {
      throw new Error(support.reason || "WebGPU is not supported in this browser.");
    }

    const dtype: "q4f16" | "q4" =
      this.options.dtype && this.options.dtype !== "auto"
        ? this.options.dtype
        : (support.details?.recommendedDtype ?? "q4");

    this.ensureWorker();
    await this.call(
      "init",
      {
        modelId: this.modelId,
        dtype,
        wasmPaths: this.options.wasmPaths,
      },
      {
        onProgress: (progress) => {
          for (const listener of this.progressListeners) listener(progress);
        },
      },
    );
    checkDisposed();
    this.loaded = true;
  }

  async prewarm(staticPrefix: string): Promise<void> {
    if (!this.loaded || !staticPrefix) return;
    await this.call("prewarm", { staticPrefix });
  }

  async complete(request: CompletionRequest): Promise<CompletionResult> {
    if (request.signal?.aborted) {
      return { text: "", p0: 0, geoMeanP: 0, source: "none", latencyMs: 0, aborted: true };
    }
    if (!this.loaded) {
      throw new Error("WebGpuWorkerProvider is not loaded. Call load() first.");
    }

    const id = this.nextId++;
    const worker = this.worker;
    const onAbort = () => {
      if (worker && this.worker === worker) {
        const msg: WorkerInboundMessage = { id: this.nextId++, type: "cancel", targetId: id };
        worker.postMessage(msg);
      }
    };
    request.signal?.addEventListener("abort", onAbort, { once: true });

    try {
      const staticPrefix =
        request.staticPrefix && request.prefix.startsWith(request.staticPrefix) ? request.staticPrefix : undefined;
      const result = (await this.call(
        "complete",
        {
          prompt: request.prefix,
          staticPrefix,
          maxTokens: request.maxTokens ?? 8,
          maxCandidates: Math.max(1, Math.min(5, request.maxCandidates ?? 1)),
          streamPartials: Boolean(request.onPartial),
        },
        { onPartial: request.onPartial },
        id,
      )) as CompletionResult;

      if (request.signal?.aborted) {
        return { ...result, text: "", source: "none", aborted: true };
      }
      return result;
    } finally {
      request.signal?.removeEventListener("abort", onAbort);
    }
  }

  async clearCache(): Promise<void> {
    if (this.worker) {
      await this.call("clearCache", { modelId: this.modelId });
      return;
    }
    if (typeof caches !== "undefined") {
      const cache = await caches.open("transformers-cache");
      const keys = await cache.keys();
      await Promise.all(keys.filter((req) => req.url.includes(this.modelId)).map((req) => cache.delete(req)));
    }
  }

  async dispose(): Promise<void> {
    const { worker, loading } = this;
    this.generation++;
    this.loaded = false;
    this.loading = null;
    if (!worker) return;
    this.worker = null;
    this.rejectPending(new Error("WebGpuWorkerProvider disposed."));
    // During a load the worker would answer only after the whole download
    if (!loading) {
      await new Promise<void>((resolve) => {
        const id = this.nextId++;
        worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
          const msg = event.data;
          if (msg && typeof msg === "object" && msg.id === id && "ok" in msg) {
            resolve();
          }
        };
        worker.onerror = () => resolve();
        try {
          worker.postMessage({ id, type: "dispose" } satisfies WorkerInboundMessage);
        } catch {
          resolve();
        }
      });
    }
    worker.terminate();
  }

  private closeWorker(worker: Worker, reason: Error): void {
    if (this.worker !== worker) return;
    worker.terminate();
    this.worker = null;
    this.loaded = false;
    this.rejectPending(reason);
  }

  private rejectPending(reason: Error): void {
    for (const [, entry] of this.pending) {
      entry.reject(reason);
    }
    this.pending.clear();
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = this.options.createWorker
      ? this.options.createWorker()
      : new Worker(new URL("./webgpu-worker.js", import.meta.url), { type: "module" });

    worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
      if (this.worker !== worker) return;
      const msg = event.data;
      if (!msg || typeof msg !== "object") return;
      const entry = this.pending.get(msg.id);
      if (!entry) return;

      if ("event" in msg) {
        if (msg.event === "progress") entry.onProgress?.(msg.progress);
        else if (msg.event === "partial") entry.onPartial?.(msg.partial);
        return;
      }

      this.pending.delete(msg.id);
      if (msg.ok) entry.resolve(msg.result);
      else entry.reject(new Error(msg.error));
    };

    worker.onerror = (err: ErrorEvent) => {
      if (this.worker !== worker) return;
      const reason = new Error(`WebGPU worker error: ${err.message || "unknown worker failure"}`);
      if (this.loaded) {
        // An uncaught error does not end a worker: it keeps its model and answers the next call
        this.rejectPending(reason);
      } else {
        // A worker whose script failed never answers: the next load() has to start a new one
        this.closeWorker(worker, reason);
      }
    };

    this.worker = worker;
    return worker;
  }

  private call(
    type: WorkerInboundMessage["type"],
    payload: unknown,
    callbacks: {
      onProgress?: (progress: LoadProgress) => void;
      onPartial?: (partial: CompletionPartial) => void;
    } = {},
    id = this.nextId++,
  ): Promise<unknown> {
    const worker = this.ensureWorker();
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, ...callbacks });
      worker.postMessage(payload === undefined ? { id, type } : { id, type, payload });
    });
  }
}

import type {
  CompletionCandidate,
  CompletionProvider,
  CompletionRequest,
  CompletionResult,
  SupportStatus,
} from "./types.js";

export interface OpenAICompatibleOptions {
  /** Base URL of the server, e.g. `"http://127.0.0.1:8080"` (`llama-server`) or `"http://127.0.0.1:8000/v1"` (`vLLM`). */
  baseUrl: string;
  /** Model identifier sent in `/v1/completions` requests. */
  model: string;
  /** Optional Bearer API key. */
  apiKey?: string;
  /** Additional HTTP headers. */
  headers?: Record<string, string>;
  /**
   * Endpoint mode:
   * - `"completions"`: OpenAI-compatible `POST {baseUrl}/v1/completions` (default; works with `llama-server`, `vLLM`, `SGLang`, `Ollama`)
   * - `"infill"`: `llama-server` native FIM `POST {baseUrl}/infill` (uses `prefix` + `suffix`)
   */
  mode?: "completions" | "infill";
  /** Use SSE `stream: true` when `request.onPartial` is supplied (default `true`). */
  stream?: boolean;
  /** Stop sequences passed to the server. */
  stop?: string[];
  /** Custom `fetch` implementation (useful for tests or proxying). */
  fetch?: typeof fetch;
}

interface OpenAICompletionChoice {
  index?: number;
  text?: string;
  logprobs?: {
    /** Original completions API (`vLLM`, `SGLang`). */
    token_logprobs?: Array<number | null>;
    /** Chat API format, which `llama-server` and `Ollama` also use here. */
    content?: Array<{ logprob?: number }> | null;
  } | null;
}

interface OpenAICompletionResponse {
  choices?: OpenAICompletionChoice[];
}

/** Sent instead of a chunk when the server fails after the stream has started. */
interface SseError {
  error?: { message?: string } | string | null;
}

interface LlamaInfillResponse {
  content?: string;
  stop?: boolean;
  completion_probabilities?: Array<{
    logprob?: number;
    probs?: Array<{ logprob?: number }>;
  }>;
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.replace(/\/+$/, "");
}

function summarizeLogprobs(logprobs: number[]): { p0: number; geoMeanP: number } {
  const finite = logprobs.filter((lp) => Number.isFinite(lp));
  if (finite.length === 0) {
    // Server did not return logprobs: pass neutral high confidence so caller still gets text
    return { p0: 1, geoMeanP: 1 };
  }
  const p0 = Math.exp(finite[0]);
  const geoMeanP = Math.exp(finite.reduce((a, b) => a + b, 0) / finite.length);
  return {
    p0: Number(p0.toFixed(4)),
    geoMeanP: Number(geoMeanP.toFixed(4)),
  };
}

function extractCompletionLogprobs({ logprobs }: OpenAICompletionChoice): number[] {
  return (logprobs?.token_logprobs ?? logprobs?.content?.map((item) => item.logprob) ?? []).filter(
    (v): v is number => typeof v === "number",
  );
}

function extractInfillLogprobs(data: LlamaInfillResponse): number[] {
  return (data.completion_probabilities ?? [])
    .map((item) => item.logprob ?? item.probs?.[0]?.logprob)
    .filter((v): v is number => typeof v === "number");
}

async function consumeSseStream(
  body: ReadableStream<Uint8Array>,
  mode: "completions" | "infill",
  request: CompletionRequest,
): Promise<{
  branches: Array<{ text: string; logprobs: number[] }>;
  aborted: boolean;
}> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const branches = new Map<number, { text: string; logprobs: number[]; tokens: number }>();

  const getBranch = (idx: number) => {
    let b = branches.get(idx);
    if (!b) {
      b = { text: "", logprobs: [], tokens: 0 };
      branches.set(idx, b);
    }
    return b;
  };

  const onAbort = () => {
    void reader.cancel().catch(() => {});
  };
  request.signal?.addEventListener("abort", onAbort, { once: true });

  const processLine = (
    rawLine: string,
  ): { branches: Array<{ text: string; logprobs: number[] }>; aborted: boolean } | null => {
    const line = rawLine.trim();
    if (!line || !line.startsWith("data:")) return null;
    const payload = line.slice(5).trim();
    if (!payload || payload === "[DONE]") return null;

    let parsed: OpenAICompletionResponse & LlamaInfillResponse & SseError;
    try {
      parsed = JSON.parse(payload);
    } catch {
      return null;
    }

    if (parsed.error) {
      void reader.cancel().catch(() => {});
      const message = typeof parsed.error === "string" ? parsed.error : parsed.error.message;
      throw new Error(message || "The server reported an error during the stream.");
    }

    if (mode === "infill") {
      const b = getBranch(0);
      const delta = parsed.content ?? "";
      const chunkLps = extractInfillLogprobs(parsed);
      if (chunkLps.length > 0) b.logprobs.push(...chunkLps);
      if (delta) {
        b.text += delta;
        b.tokens += Math.max(1, chunkLps.length);
        const { p0, geoMeanP } = summarizeLogprobs(b.logprobs);
        request.onPartial?.({ text: b.text, p0, geoMeanP, tokensGenerated: b.tokens });
      }
      if (parsed.stop) {
        return {
          branches: [{ text: b.text, logprobs: b.logprobs }],
          aborted: false,
        };
      }
      return null;
    }

    for (const choice of parsed.choices ?? []) {
      const idx = choice.index ?? 0;
      const b = getBranch(idx);
      const delta = choice.text ?? "";
      const chunkLps = extractCompletionLogprobs(choice);
      if (chunkLps.length > 0) b.logprobs.push(...chunkLps);
      if (delta) {
        b.text += delta;
        b.tokens += Math.max(1, chunkLps.length);
        if (idx === 0) {
          const { p0, geoMeanP } = summarizeLogprobs(b.logprobs);
          request.onPartial?.({ text: b.text, p0, geoMeanP, tokensGenerated: b.tokens });
        }
      }
    }
    return null;
  };

  try {
    while (true) {
      if (request.signal?.aborted) {
        return { branches: [], aborted: true };
      }
      const { value, done } = await reader.read();
      if (done) {
        if (request.signal?.aborted) {
          return { branches: [], aborted: true };
        }
        buffer += decoder.decode();
        if (buffer) {
          for (const rawLine of buffer.split(/\r?\n/)) {
            const early = processLine(rawLine);
            if (early) return early;
          }
        }
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? "";

      for (const rawLine of lines) {
        const early = processLine(rawLine);
        if (early) return early;
      }
    }

    const ordered = [...branches.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([, b]) => ({ text: b.text, logprobs: b.logprobs }));

    return {
      branches: request.signal?.aborted ? [] : ordered,
      aborted: Boolean(request.signal?.aborted),
    };
  } finally {
    request.signal?.removeEventListener("abort", onAbort);
    reader.releaseLock();
  }
}

/**
 * Zero-dependency HTTP `CompletionProvider` for local `llama-server`, `Ollama`, `vLLM`,
 * `SGLang`, or any OpenAI `/v1/completions`-compatible backend.
 *
 * Supports SSE `stream: true` progressive partial delivery (for both `/v1/completions` and
 * `llama-server` `/infill`) with incremental logprob confidence scoring and cooperative abort.
 */
export class OpenAICompatibleProvider implements CompletionProvider {
  readonly id: string;
  private readonly baseUrl: string;
  private readonly model: string;
  private readonly apiKey?: string;
  private readonly headers: Record<string, string>;
  private readonly mode: "completions" | "infill";
  private readonly enableStream: boolean;
  private readonly stop: string[];
  private readonly fetchImpl: typeof fetch;

  constructor(options: OpenAICompatibleOptions) {
    this.baseUrl = normalizeBaseUrl(options.baseUrl);
    this.model = options.model;
    this.apiKey = options.apiKey;
    this.headers = options.headers ?? {};
    this.mode = options.mode ?? "completions";
    this.enableStream = options.stream ?? true;
    this.stop = options.stop ?? ["\n", "Assistant:", "User:"];
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
    this.id = `openai:${this.model}`;
  }

  async isSupported(): Promise<SupportStatus> {
    if (typeof this.fetchImpl !== "function") {
      return { supported: false, reason: "Global fetch is not available in this runtime." };
    }
    return { supported: true };
  }

  async complete(request: CompletionRequest): Promise<CompletionResult> {
    if (request.signal?.aborted) {
      return { text: "", p0: 0, geoMeanP: 0, source: "none", latencyMs: 0, aborted: true };
    }

    const t0 = performance.now();
    const useStream = this.enableStream && Boolean(request.onPartial);
    const headers: Record<string, string> = {
      "content-type": "application/json",
      ...this.headers,
    };
    if (this.apiKey) {
      headers.authorization = `Bearer ${this.apiKey}`;
    }

    const url =
      this.mode === "infill"
        ? `${this.baseUrl}/infill`
        : this.baseUrl.endsWith("/v1")
          ? `${this.baseUrl}/completions`
          : `${this.baseUrl}/v1/completions`;

    const n = Math.max(1, Math.min(5, request.maxCandidates ?? 1));
    const payload =
      this.mode === "infill"
        ? {
            input_prefix: request.prefix,
            input_suffix: request.suffix ?? "",
            n_predict: request.maxTokens ?? 10,
            temperature: 0,
            stop: this.stop,
            n_probs: 1,
            stream: useStream,
          }
        : {
            model: this.model,
            prompt: request.prefix,
            max_tokens: request.maxTokens ?? 10,
            n,
            temperature: n > 1 ? 0.35 : 0,
            stop: this.stop,
            logprobs: 1,
            stream: useStream,
          };

    try {
      const resp = await this.fetchImpl(url, {
        method: "POST",
        headers,
        signal: request.signal,
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} from ${url}`);
      }

      const contentType = resp.headers.get("content-type") ?? "";
      if (useStream && resp.body && contentType.includes("text/event-stream")) {
        const streamed = await consumeSseStream(resp.body, this.mode, request);
        const candidates: CompletionCandidate[] = streamed.branches
          .filter((b) => b.text.length > 0)
          .map((b) => {
            const { p0, geoMeanP } = summarizeLogprobs(b.logprobs);
            return { text: b.text, p0, geoMeanP, source: "model" };
          });
        const primary = candidates[0];
        return {
          text: primary?.text ?? "",
          candidates,
          p0: primary?.p0 ?? 0,
          geoMeanP: primary?.geoMeanP ?? 0,
          source: !streamed.aborted && primary ? "model" : "none",
          latencyMs: Math.round(performance.now() - t0),
          aborted: streamed.aborted || undefined,
        };
      }

      if (this.mode === "infill") {
        const data = (await resp.json()) as LlamaInfillResponse;
        const text = data.content ?? "";
        const { p0, geoMeanP } = summarizeLogprobs(extractInfillLogprobs(data));
        const candidates: CompletionCandidate[] = text ? [{ text, p0, geoMeanP, source: "model" }] : [];
        return {
          text,
          candidates,
          p0,
          geoMeanP,
          source: text ? "model" : "none",
          latencyMs: Math.round(performance.now() - t0),
        };
      }

      const data = (await resp.json()) as OpenAICompletionResponse;
      const candidates: CompletionCandidate[] = [];
      for (const choice of data.choices ?? []) {
        const text = choice.text ?? "";
        if (!text) continue;
        const { p0, geoMeanP } = summarizeLogprobs(extractCompletionLogprobs(choice));
        candidates.push({ text, p0, geoMeanP, source: "model" });
      }
      const primary = candidates[0];

      return {
        text: primary?.text ?? "",
        candidates,
        p0: primary?.p0 ?? 0,
        geoMeanP: primary?.geoMeanP ?? 0,
        source: primary ? "model" : "none",
        latencyMs: Math.round(performance.now() - t0),
      };
    } catch (err) {
      if (request.signal?.aborted || (err instanceof Error && err.name === "AbortError")) {
        return {
          text: "",
          p0: 0,
          geoMeanP: 0,
          source: "none",
          latencyMs: Math.round(performance.now() - t0),
          aborted: true,
        };
      }
      throw err;
    }
  }

  async dispose(): Promise<void> {
    // Stateless HTTP client
  }
}

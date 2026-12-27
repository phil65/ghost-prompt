import { afterAll, beforeAll, expect, mock, test } from "bun:test";
import type { WorkerInboundMessage, WorkerOutboundMessage } from "../src/webgpu.js";

type Message = WorkerInboundMessage extends infer M ? (M extends { id: number } ? Omit<M, "id"> : never) : never;
type Answer = Extract<WorkerOutboundMessage, { ok: boolean }>;

/**
 * Runs `src/webgpu-worker.ts` in this thread on a stub of transformers.js, whose generate() calls the test ends,
 * optionally with bytes to generate: the tokens of the stub are the bytes of the text.
 */
async function startWorker() {
  const generations: Array<{ prompt: string; finish: (output?: Uint8Array) => void; interrupted: () => boolean }> = [];
  let modelInstances = 0;
  let disposedCount = 0;
  let failNextWarmup = false;

  class Tensor {
    constructor(
      readonly type: string,
      readonly data: BigInt64Array,
      readonly dims: number[],
    ) {}
  }
  const encode = (text: string) => BigInt64Array.from([...text].map((c) => BigInt(c.charCodeAt(0))));
  const tokenizer = Object.assign(
    (text: string) => ({ input_ids: new Tensor("int64", encode(text), [1, text.length]) }),
    { decode: (ids: number[]) => new TextDecoder().decode(Uint8Array.from(ids)) },
  );
  const createModel = () => {
    modelInstances++;
    return {
      async dispose() {
        disposedCount++;
      },
      async generate(options: {
        input_ids: Tensor;
        past_key_values?: unknown;
        logits_processor?: { list: Processor[] };
        stopping_criteria?: Array<{ interrupted: boolean }>;
      }) {
        if (!options.logits_processor && !options.past_key_values) {
          if (failNextWarmup) {
            failNextWarmup = false;
            throw new Error("warmup shader compile failed");
          }
          return; // the warmup of "init"
        }
        const prompt = String.fromCharCode(...Array.from(options.input_ids.data, Number));
        const output = await new Promise<Uint8Array | undefined>((finish) =>
          generations.push({
            prompt,
            finish,
            interrupted: () => options.stopping_criteria?.some((s) => s.interrupted) ?? false,
          }),
        );
        // The first step repeats the last token of the prompt, which the worker removes for the token healing
        for (const token of ["x".charCodeAt(0), ...(output ?? [])]) {
          const logits = new Float32Array(256);
          logits[token] = 20;
          for (const processor of options.logits_processor?.list ?? []) processor._call([], { data: logits });
        }
      },
    };
  };
  interface Processor {
    _call(ids: unknown[], logits: { data: Float32Array }): unknown;
  }
  void mock.module("@huggingface/transformers", () => ({
    env: { backends: { onnx: { wasm: {} } } },
    AutoTokenizer: { from_pretrained: async () => tokenizer },
    AutoModelForCausalLM: { from_pretrained: async () => createModel() },
    DynamicCache: class {
      async dispose() {}
    },
    InterruptableStoppingCriteria: class {
      interrupted = false;
      interrupt() {
        this.interrupted = true;
      }
    },
    LogitsProcessor: class {},
    LogitsProcessorList: class {
      list: Processor[] = [];
      push(processor: Processor) {
        this.list.push(processor);
      }
    },
    Tensor,
  }));

  const scope = globalThis as unknown as {
    onmessage: ((event: { data: WorkerInboundMessage }) => void) | null;
    postMessage: (message: WorkerOutboundMessage) => void;
  };
  const original = { onmessage: scope.onmessage, postMessage: scope.postMessage };
  const answers = new Map<number, (answer: Answer) => void>();
  const partials: string[] = [];
  scope.postMessage = (message) => {
    if ("ok" in message) answers.get(message.id)?.(message);
    else if (message.event === "partial") partials.push(message.partial.text);
  };
  await import("../src/webgpu-worker.js");

  let nextId = 0;
  const send = (message: Message) => {
    const id = ++nextId;
    const answer = new Promise<unknown>((resolve) =>
      answers.set(id, (a) => resolve(a.ok ? a.result : new Error(a.error))),
    );
    scope.onmessage?.({ data: { ...message, id } as WorkerInboundMessage });
    return { id, answer };
  };
  const complete = (prompt: string) =>
    send({ type: "complete", payload: { prompt, maxTokens: 8, maxCandidates: 1, streamPartials: true } });
  /** Waits for the next generate() call. */
  const generation = async () => {
    while (generations.length === 0) await new Promise((r) => setTimeout(r, 0));
    return generations.shift()!;
  };
  return {
    send,
    complete,
    generation,
    generations,
    partials,
    getModelStats: () => ({ modelInstances, disposedCount }),
    setFailNextWarmup: (fail: boolean) => {
      failNextWarmup = fail;
    },
    stop: () => Object.assign(scope, original),
  };
}

let worker: Awaited<ReturnType<typeof startWorker>>;
beforeAll(async () => {
  worker = await startWorker();
  await worker.send({ type: "init", payload: { modelId: "m", dtype: "q4" } }).answer;
});
afterAll(() => worker.stop());

test("a cancel only affects its own completion, also while that one is waiting", async () => {
  const { send, complete, generation, generations } = worker;
  const prewarm = send({ type: "prewarm", payload: { staticPrefix: "Assistant: Fixed auth.\n\nUser:" } });
  const prewarming = await generation();

  // Waiting behind the prewarm: cancelled, replaced by a newer one, and wanted
  const cancelled = complete("one");
  await send({ type: "cancel", targetId: cancelled.id }).answer;
  const replaced = complete("two");
  const wanted = complete("three");
  await send({ type: "cancel", targetId: replaced.id }).answer;
  prewarming.finish();
  await prewarm.answer;
  expect(await cancelled.answer).toMatchObject({ text: "", aborted: true });
  expect(await replaced.answer).toMatchObject({ text: "", aborted: true });
  const running = await generation();
  expect("three".startsWith(running.prompt)).toBe(true);

  // A late cancel of an earlier one does not stop the running one
  await send({ type: "cancel", targetId: replaced.id }).answer;
  running.finish();
  expect(await wanted.answer).toMatchObject({ aborted: false, source: "model" });

  // The running one can be cancelled, also by a client that sends no targetId
  for (const withTarget of [true, false]) {
    const next = complete("four");
    const active = await generation();
    await send(withTarget ? { type: "cancel", targetId: next.id } : { type: "cancel" }).answer;
    active.finish();
    expect(await next.answer).toMatchObject({ text: "", aborted: true });
  }
  expect(generations).toHaveLength(0);
});

test("a suggestion does not end within a character that takes several tokens", async () => {
  const { complete, generation, partials } = worker;
  const output = new TextEncoder().encode("設定する👍");
  for (const [bytes, text] of [
    [output, "設定する👍"],
    [output.slice(0, -1), "設定する"],
    [output.slice(0, 2), ""],
  ] as const) {
    partials.length = 0;
    const completion = complete("one");
    (await generation()).finish(bytes);
    expect(await completion.answer).toMatchObject({ text });
    expect(partials.join("")).not.toContain("\uFFFD");
    expect(partials.at(-1) ?? "").toBe(text);
  }
});

test("dispose interrupts a running completion and drops waiting completions immediately", async () => {
  const { send, complete, generation, generations } = worker;
  const running = complete("running");
  const active = await generation();
  const waiting = complete("waiting");

  const disposing = send({ type: "dispose" });
  expect(active.interrupted()).toBe(true);
  active.finish();

  expect(await running.answer).toMatchObject({ text: "", aborted: true });
  expect(await waiting.answer).toMatchObject({ text: "", aborted: true });
  expect(await disposing.answer).toEqual({ disposed: true });
  expect(generations).toHaveLength(0);

  // Re-init for subsequent tests
  await send({ type: "init", payload: { modelId: "m", dtype: "q4" } }).answer;
});

test("handleInit disposes the loaded model if warmup throws and init is retried with the same modelId/dtype", async () => {
  const { send, getModelStats, setFailNextWarmup } = worker;
  const before = getModelStats();

  // First re-init disposes existing model, loads a new one, then fails during warmup and disposes it too
  setFailNextWarmup(true);
  const failed = await send({ type: "init", payload: { modelId: "m", dtype: "q4" } }).answer;
  expect(failed).toBeInstanceOf(Error);
  expect((failed as Error).message).toContain("warmup shader compile failed");

  const afterFail = getModelStats();
  expect(afterFail.modelInstances).toBe(before.modelInstances + 1);
  expect(afterFail.disposedCount).toBe(before.disposedCount + 2);

  // Retry with the same modelId and dtype succeeds with zero leaked models
  const retried = await send({ type: "init", payload: { modelId: "m", dtype: "q4" } }).answer;
  expect(retried).toMatchObject({ modelId: "m", dtype: "q4" });
  const afterRetry = getModelStats();
  expect(afterRetry.modelInstances).toBe(before.modelInstances + 2);
  expect(afterRetry.disposedCount).toBe(before.disposedCount + 2);
});

import { describe, expect, test } from "bun:test";
import {
  GhostPromptStore,
  MODEL_PRESETS,
  PromptCompleter,
  PromptHistory,
  checkWebGpuSupport,
  computeHealPlan,
  discoverHuggingFaceModels,
  extractNextWord,
  fetchModelCatalog,
  formatPromptContext,
  logSoftmaxAt,
  selectTypeaheadCandidates,
  sliceTypeahead,
  splitPromptContext,
  topKIndices,
  trimCompletion,
  type CompletionProvider,
  type CompletionRequest,
  type CompletionResult,
  type LoadProgress,
} from "../src/index.js";
import { OpenAICompatibleProvider } from "../src/openai.js";
import { WebGpuWorkerProvider, resolveModelId, type WorkerOutboundMessage } from "../src/webgpu.js";

describe("text utilities", () => {
  test("formatPromptContext returns raw prefix when no conversation tail", () => {
    expect(formatPromptContext("hello world")).toBe("hello world");
    expect(formatPromptContext("hello world", [])).toBe("hello world");
  });

  test("formatPromptContext builds plain Assistant/User framing and truncates long tails", () => {
    const framed = formatPromptContext("can you add a ", [
      { role: "assistant", text: "Fixed the auth bug in src/auth.ts." },
    ]);
    expect(framed).toBe("Assistant: Fixed the auth bug in src/auth.ts.\n\nUser: can you add a ");

    const longText = "a".repeat(2000);
    const truncated = formatPromptContext("fix ", [{ role: "assistant", text: longText }], 120);
    expect(truncated.length).toBeLessThan(160);
    expect(truncated).toContain("Assistant: …");
    expect(truncated.endsWith("\n\nUser: fix ")).toBe(true);

    const withHints = formatPromptContext("open ", [{ role: "assistant", text: "Done." }], 1400, [
      "src/auth.ts",
      "src/worker.ts",
    ]);
    expect(withHints).toBe("Context: src/auth.ts, src/worker.ts\n\nAssistant: Done.\n\nUser: open ");

    const turn1Hints = formatPromptContext("check ", [], 1400, ["src/cache.ts"]);
    expect(turn1Hints).toBe("Context: src/cache.ts\n\nUser: check ");

    // splitPromptContext ends cleanly on "User:" (no trailing space) for exact BPE KV-cache alignment
    const split = splitPromptContext("add tests", [{ role: "assistant", text: "Done." }], 1400, ["src/auth.ts"]);
    expect(split.staticPrefix).toBe("Context: src/auth.ts\n\nAssistant: Done.\n\nUser:");
    expect(split.staticPrefix.endsWith(" ")).toBe(false);
    expect(split.draft).toBe(" add tests");
    expect(split.staticPrefix + split.draft).toBe(
      formatPromptContext("add tests", [{ role: "assistant", text: "Done." }], 1400, ["src/auth.ts"]),
    );
  });

  test("trimCompletion stops at newlines, turn markers, sentence endings, and late commas", () => {
    expect(trimCompletion("test for this?\nAssistant: Sure!")).toBe("test for this?");
    expect(trimCompletion("push to main. Then deploy.")).toBe("push to main.");
    expect(trimCompletion("zusammen, wie das geht", { stopCommaAfterWords: 3 })).toBe("zusammen, wie das geht");
    expect(trimCompletion("fix the memory leak, and then run tests", { stopCommaAfterWords: 3 })).toBe(
      "fix the memory leak",
    );
    expect(trimCompletion("fix the memory leak, and then run tests", { stopCommaAfterWords: 0 })).toBe(
      "fix the memory leak, and then run tests",
    );
    expect(trimCompletion("hello User: ignored")).toBe("hello ");
  });

  test("extractNextWord peels word-by-word including leading whitespace", () => {
    expect(extractNextWord("test for this?")).toEqual({ accepted: "test", remaining: " for this?" });
    expect(extractNextWord(" for this?")).toEqual({ accepted: " for", remaining: " this?" });
    expect(extractNextWord(" this?")).toEqual({ accepted: " this?", remaining: "" });
    expect(extractNextWord("")).toEqual({ accepted: "", remaining: "" });
  });

  test("sliceTypeahead smoothly trims active suggestion when user types matching prefix", () => {
    expect(sliceTypeahead("commit and p", "commit and ", "push to main")).toBe("ush to main");
    expect(sliceTypeahead("commit and push", "commit and ", "push")).toBe("");
    expect(sliceTypeahead("commit and m", "commit and ", "push to main")).toBeNull();
    expect(sliceTypeahead("commit an", "commit and ", "push")).toBeNull();
  });
});

describe("word-boundary token healing & logit math", () => {
  test("computeHealPlan handles trailing space, multi-token English words, and German compounds", () => {
    // Trailing space
    const spaceVocab = ["<bos>", "commit", " and", " "];
    const spacePlan = computeHealPlan([0, 1, 2, 3], (ids) => ids.map((i) => spaceVocab[i]).join(""));
    expect(spacePlan).toEqual({
      poppedCount: 1,
      tail: " ",
      fallbackIds: [3],
      trimmedIds: [0, 1, 2],
    });

    // Multi-token partial word: "how do we prevent memo" -> [" mem", "o"]
    const enVocab = ["<bos>", "how", " prevent", " mem", "o"];
    const enPlan = computeHealPlan([0, 1, 2, 3, 4], (ids) => ids.map((i) => enVocab[i]).join(""));
    expect(enPlan).toEqual({
      poppedCount: 2,
      tail: " memo",
      fallbackIds: [3, 4],
      trimmedIds: [0, 1, 2],
    });

    // German compound: "Vielen Dank für deine Rückm" -> [" Rück", "m"]
    const deVocab = ["<bos>", "deine", " Rück", "m"];
    const dePlan = computeHealPlan([0, 1, 2, 3], (ids) => ids.map((i) => deVocab[i]).join(""));
    expect(dePlan).toEqual({
      poppedCount: 2,
      tail: " Rückm",
      fallbackIds: [2, 3],
      trimmedIds: [0, 1],
    });

    // Too short -> null
    expect(computeHealPlan([0], () => "<bos>")).toBeNull();
  });

  test("topKIndices and logSoftmaxAt are accurate and numerically stable", () => {
    const logits = new Float32Array([1000, 1002, 999, -Infinity, 1001]);
    const top2 = topKIndices(logits, 2);
    expect(top2.map(([, idx]) => idx)).toEqual([1, 4]);

    const { prob, logProb } = logSoftmaxAt(logits, 1);
    expect(prob).toBeGreaterThan(0.6);
    expect(prob).toBeLessThan(0.7);
    expect(Math.exp(logProb)).toBeCloseTo(prob, 6);
  });
});

describe("PromptHistory", () => {
  test("records deduplicated prompts in recency order and matches prefixes", () => {
    const hist = new PromptHistory({ storageKey: null, maxItems: 3 });
    hist.record("commit and push to main");
    hist.record("run pytest and check ci");
    hist.record("commit and push to main"); // bumped to most recent
    expect(hist.list()).toEqual(["commit and push to main", "run pytest and check ci"]);

    expect(hist.match("Commit And ")).toEqual({
      completion: "push to main",
      fullPrompt: "commit and push to main",
      count: 2,
    });
    expect(hist.match("co")).toBeNull(); // below minPrefixLength
    expect(hist.match("commit and push to main")).toBeNull(); // nothing left to complete

    // Frequency × recency: repeated habitual prompt beats a one-off more-recent prompt
    hist.record("commit and push to main"); // count = 3
    hist.record("commit and tag release"); // count = 1, rank 0 (most recent)
    const ranked = hist.match("commit and ");
    expect(ranked?.fullPrompt).toBe("commit and push to main");
    expect(ranked?.count).toBe(3);

    // Ignores multi-line pastes
    hist.record("line1\nline2");
    expect(hist.list()).toHaveLength(3);

    hist.clear();
    expect(hist.list()).toEqual([]);
  });

  test("prompts of the session stay when localStorage is full", () => {
    let stored = JSON.stringify(["old stored prompt"]);
    let full = true;
    const storage = {
      getItem: () => stored,
      setItem: (_key: string, value: string) => {
        if (full) throw new Error("QuotaExceededError");
        stored = value;
      },
    };
    Object.defineProperty(globalThis, "localStorage", { configurable: true, value: storage });
    try {
      const history = new PromptHistory();
      history.record("run the tests");
      history.record("commit and push");
      expect(history.list()).toEqual(["commit and push", "run the tests", "old stored prompt"]);

      // They are saved as soon as there is room again
      full = false;
      history.record("open a pull request");
      expect(new PromptHistory().list()).toEqual([
        "open a pull request",
        "commit and push",
        "run the tests",
        "old stored prompt",
      ]);
    } finally {
      Reflect.deleteProperty(globalThis, "localStorage");
    }
  });

  test("record() keeps what other tabs have stored and does not restore what they have cleared", () => {
    const data = new Map<string, string>();
    const storage = {
      getItem: (key: string) => data.get(key) ?? null,
      setItem: (key: string, value: string) => void data.set(key, value),
    };
    Object.defineProperty(globalThis, "localStorage", { configurable: true, value: storage });
    try {
      const [tab1, tab2] = [new PromptHistory(), new PromptHistory()];
      tab1.record("prompt from tab one");
      tab2.record("prompt from tab two");
      expect(new PromptHistory().list()).toEqual(["prompt from tab two", "prompt from tab one"]);

      tab1.clear();
      tab2.record("something else");
      expect(new PromptHistory().list()).toEqual(["something else"]);
      expect(tab2.list()).toEqual(["something else"]);

      // Removing the key directly (localStorage.removeItem / localStorage.clear) must not resurrect old prompts
      data.delete("ghost-prompt:history");
      tab2.record("fresh prompt after clear");
      expect(tab2.list()).toEqual(["fresh prompt after clear"]);
      expect(new PromptHistory().list()).toEqual(["fresh prompt after clear"]);
    } finally {
      Reflect.deleteProperty(globalThis, "localStorage");
    }
  });
});

function createMockProvider(fn: (req: CompletionRequest) => Promise<CompletionResult>): CompletionProvider {
  return {
    id: "mock",
    async isSupported() {
      return { supported: true };
    },
    async load() {},
    complete: fn,
    async dispose() {},
  };
}

describe("PromptCompleter", () => {
  test("prefers instant history match over model provider", async () => {
    let modelCalled = false;
    const completer = new PromptCompleter({
      history: { storageKey: null },
      provider: createMockProvider(async () => {
        modelCalled = true;
        return { text: "from model", p0: 0.9, geoMeanP: 0.9, source: "model", latencyMs: 10 };
      }),
    });
    completer.recordPrompt("commit and push");

    const res = await completer.complete({ prefix: "commit " });
    expect(res.source).toBe("history");
    expect(res.text).toBe("and push");
    expect(modelCalled).toBe(false);
  });

  test("applies stricter Turn-1 gating vs Turn-2 gating", async () => {
    const provider = createMockProvider(async () => ({
      text: "test for this?",
      p0: 0.42,
      geoMeanP: 0.42,
      source: "model",
      latencyMs: 50,
    }));
    const completer = new PromptCompleter({ history: false, provider, turn1Mode: "strict" });

    // Turn 1: p0=0.42 < 0.55 -> suppressed
    const t1 = await completer.complete({ prefix: "can you add a " });
    expect(t1.text).toBe("");
    expect(t1.source).toBe("none");

    // Turn 2: p0=0.42 >= 0.30 and geo=0.42 >= 0.35 -> shown
    const t2 = await completer.complete({
      prefix: "can you add a ",
      conversationTail: [{ role: "assistant", text: "Fixed auth bug." }],
    });
    expect(t2.text).toBe("test for this?");
    expect(t2.source).toBe("model");
  });

  test("does not repeat the space at the end of the prefix", async () => {
    const candidate = (text: string) => ({ text, p0: 0.9, geoMeanP: 0.9, source: "model" as const });
    const provider = createMockProvider(async (req) => {
      for (const text of [" ", " add a"]) req.onPartial?.({ text, p0: 0.9, geoMeanP: 0.9, tokensGenerated: 2 });
      const candidates = [" add a test", "add a test", " explain it"].map(candidate);
      return { ...candidates[0], candidates, latencyMs: 5 };
    });
    const completer = new PromptCompleter({ history: false, provider, turn1Mode: "normal", maxCandidates: 3 });
    const run = async (prefix: string) => {
      const partials: string[] = [];
      const r = await completer.complete({ prefix, onPartial: (p) => partials.push(p.text) });
      return { partials, text: r.text, candidates: r.candidates?.map((c) => c.text) };
    };
    expect(await run("can you ")).toEqual({
      partials: ["add a"],
      text: "add a test",
      candidates: ["add a test", "explain it"],
    });
    expect(await run("can you")).toEqual({
      partials: [" ", " add a"],
      text: " add a test",
      candidates: [" add a test", "add a test", " explain it"],
    });
  });
});

describe("GhostPromptStore", () => {
  test("debounces, streams partials, supports zero-flicker typeahead and word accept", async () => {
    let calls = 0;
    const provider = createMockProvider(async (req) => {
      calls++;
      req.onPartial?.({ text: "test for", p0: 0.9, geoMeanP: 0.85, tokensGenerated: 2 });
      return {
        text: "test for this?",
        p0: 0.9,
        geoMeanP: 0.8,
        source: "model",
        latencyMs: 25,
      };
    });

    const store = new GhostPromptStore({
      provider,
      history: { storageKey: null },
      debounceMs: 20,
      turn1Mode: "normal",
    });

    expect(await store.loadModel()).toBe(true);
    expect(store.getSnapshot().providerState).toBe("ready");

    store.updateInput("can you add a ");
    await new Promise((r) => setTimeout(r, 45));
    expect(store.getSnapshot().suggestion).toBe("test for this?");
    expect(calls).toBe(1);

    // Zero-flicker typeahead: typing "te" trims suggestion without calling provider again
    store.updateInput("can you add a te");
    expect(store.getSnapshot().suggestion).toBe("st for this?");
    expect(calls).toBe(1);

    // Word-by-word accept
    expect(store.acceptWord()).toBe("st");
    expect(store.getSnapshot().suggestion).toBe(" for this?");

    // Full accept (ends with "?" -> should NOT chain another completion)
    expect(store.accept()).toBe(" for this?");
    expect(store.getSnapshot().suggestion).toBe("");
    await new Promise((r) => setTimeout(r, 30));
    expect(calls).toBe(1);

    await store.dispose();
  });

  test("uses adaptive debounce (faster on word boundary) and chains immediately on non-terminal accept", async () => {
    const seenPrefixes: string[] = [];
    const provider = createMockProvider(async (req) => {
      seenPrefixes.push(req.prefix);
      if (req.prefix.endsWith("add a unit")) {
        return { text: " test for auth", p0: 0.9, geoMeanP: 0.85, source: "model", latencyMs: 5 };
      }
      return { text: "add a unit", p0: 0.9, geoMeanP: 0.85, source: "model", latencyMs: 5 };
    });

    const store = new GhostPromptStore({
      provider,
      history: false,
      debounceMs: 120,
      wordBoundaryDebounceMs: 25,
      turn1Mode: "normal",
    });
    await store.loadModel();

    // Mid-word: should NOT have fired at 55 ms
    store.updateInput("can you");
    await new Promise((r) => setTimeout(r, 55));
    expect(seenPrefixes).toHaveLength(0);

    // Trailing space (word boundary): fires quickly (~25 ms)
    store.updateInput("can you ", { contextHints: ["src/auth.ts"] });
    await new Promise((r) => setTimeout(r, 55));
    expect(seenPrefixes).toHaveLength(1);
    expect(seenPrefixes[0]).toContain("Context: src/auth.ts");
    expect(store.getSnapshot().suggestion).toBe("add a unit");

    // Accept non-terminal suggestion -> immediately chains next completion with 0 ms debounce
    expect(store.accept()).toBe("add a unit");
    // Simulate DOM/React echoing the accepted value right back into updateInput
    store.updateInput("can you add a unit", { contextHints: ["src/auth.ts"] });
    await new Promise((r) => setTimeout(r, 20));
    expect(seenPrefixes).toHaveLength(2);
    expect(store.getSnapshot().suggestion).toBe(" test for auth");

    await store.dispose();
  });

  test("a running stream continues after the text typed or accepted meanwhile", async () => {
    const run = async (act: (store: GhostPromptStore) => string, texts: string[]) => {
      let request!: CompletionRequest;
      let finish!: (result: CompletionResult) => void;
      const provider = createMockProvider((req) => {
        request = req;
        return new Promise((resolve) => (finish = resolve));
      });
      const store = new GhostPromptStore({
        provider,
        history: false,
        debounceMs: 0,
        turn1Mode: "normal",
        maxCandidates: 3,
      });
      await store.loadModel();
      store.updateInput("can you ");
      await new Promise((r) => setTimeout(r, 10));

      const shown: string[] = [];
      request.onPartial?.({ text: "add a", p0: 0.9, geoMeanP: 0.9, tokensGenerated: 2 });
      store.updateInput(`can you ${act(store)}`);
      request.onPartial?.({ text: `${texts[0]} unit`, p0: 0.9, geoMeanP: 0.9, tokensGenerated: 3 });
      shown.push(store.getSnapshot().suggestion);
      const candidates = texts.map((t) => ({
        text: `${t} unit test`,
        p0: 0.9,
        geoMeanP: 0.9,
        source: "model" as const,
      }));
      finish({ ...candidates[0], candidates, latencyMs: 5 });
      await new Promise((r) => setTimeout(r, 0));
      shown.push(...store.getSnapshot().candidates.map((c) => c.text));
      expect(store.getSnapshot().isGenerating).toBe(false);
      await store.dispose();
      return shown;
    };

    const typeA = () => "a";
    expect(await run(typeA, ["add a"])).toEqual(["dd a unit", "dd a unit test"]);
    expect(await run((store) => store.acceptWord(), ["add a"])).toEqual([" a unit", " a unit test"]);
    // Only candidates that go on from the typed text are left
    expect(await run(typeA, ["add a", "write a", "ask for a"])).toEqual([
      "dd a unit",
      "dd a unit test",
      "sk for a unit test",
    ]);
    expect(await run(typeA, ["write a"])).toEqual(["dd a"]);
  });

  test("checkSupport() leaves a running or finished load alone", async () => {
    const provider = createMockProvider(async () => ({
      text: "add a test",
      p0: 0.9,
      geoMeanP: 0.9,
      source: "model",
      latencyMs: 5,
    }));
    let finish!: () => void;
    provider.load = () => new Promise((resolve) => (finish = resolve));
    const store = new GhostPromptStore({ provider, history: false, debounceMs: 0, turn1Mode: "normal" });
    const states = new Set<string>();
    store.subscribe(() => states.add(store.getSnapshot().providerState));

    // The load starts while the check runs
    const checking = store.checkSupport();
    const loading = store.loadModel();
    expect(await checking).toBe(true);
    await new Promise((r) => setTimeout(r, 0));
    expect(store.getSnapshot().providerState).toBe("loading");
    states.clear();
    expect(await store.checkSupport()).toBe(true);
    expect([...states]).toEqual(["loading"]);
    finish();
    expect(await loading).toBe(true);

    states.clear();
    expect(await store.checkSupport()).toBe(true);
    expect([...states]).toEqual(["ready"]);
    store.updateInput("can you ");
    await new Promise((r) => setTimeout(r, 10));
    expect(store.getSnapshot().suggestion).toBe("add a test");
    await store.dispose();
  });

  test("a completion that succeeds clears the error of an earlier one", async () => {
    let fails = true;
    const provider = createMockProvider(async () => {
      if (fails) throw new Error("HTTP 503 from server");
      return { text: "add a test", p0: 0.9, geoMeanP: 0.9, source: "model", latencyMs: 5 };
    });
    const store = new GhostPromptStore({ provider, history: false, debounceMs: 0, turn1Mode: "normal" });
    await store.loadModel();
    store.updateInput("can you");
    await new Promise((r) => setTimeout(r, 10));
    expect(store.getSnapshot().error).toBe("HTTP 503 from server");

    fails = false;
    store.updateInput("can you ");
    await new Promise((r) => setTimeout(r, 10));
    expect(store.getSnapshot()).toMatchObject({ suggestion: "add a test", error: null });
    await store.dispose();
  });

  test("a load or check of a replaced provider does not change the state of the new one", async () => {
    const outcomes: Array<(onProgress?: (progress: LoadProgress) => void) => Promise<void>> = [
      async (onProgress) => onProgress?.({ status: "progress", progress: 50 }),
      async () => {
        throw new Error("download failed");
      },
    ];
    for (const outcome of outcomes) {
      let finish!: () => void;
      const finished = new Promise<void>((resolve) => (finish = resolve));
      const first = createMockProvider(async () => ({ text: "", p0: 0, geoMeanP: 0, source: "none", latencyMs: 0 }));
      first.load = async (onProgress) => {
        await finished;
        await outcome(onProgress);
      };
      const store = new GhostPromptStore({ provider: first, history: false });
      const loading = store.loadModel();
      await new Promise((r) => setTimeout(r, 0));
      expect(store.getSnapshot().providerState).toBe("loading");

      store.setProvider(createMockProvider(first.complete));
      const replaced = store.getSnapshot();
      finish();
      expect(await loading).toBe(false);
      expect(store.getSnapshot()).toBe(replaced);
      await store.dispose();
    }

    const store = new GhostPromptStore({ provider: createMockProvider(async () => Promise.reject()), history: false });
    const checking = store.checkSupport();
    store.setProvider(null);
    expect(await checking).toBe(false);
    expect(store.getSnapshot()).toMatchObject({ providerState: "idle", support: null });
    await store.dispose();
  });

  test("setProvider() and updateInput() clear isGenerating when cancelling an in-flight completion", async () => {
    let resolveComplete!: (result: CompletionResult) => void;
    const provider = createMockProvider(
      () =>
        new Promise((resolve) => {
          resolveComplete = resolve;
        }),
    );
    const store = new GhostPromptStore({
      provider,
      history: false,
      debounceMs: 60,
      wordBoundaryDebounceMs: 0,
      turn1Mode: "normal",
    });
    await store.loadModel();

    // Start in-flight completion
    store.updateInput("can you ");
    await new Promise((r) => setTimeout(r, 10));
    expect(store.getSnapshot().isGenerating).toBe(true);

    // Non-matching edit cancels the in-flight request -> isGenerating must clear during debounce
    store.updateInput("totally different");
    expect(store.getSnapshot().isGenerating).toBe(false);
    resolveComplete({ text: "add a test", p0: 0.9, geoMeanP: 0.9, source: "model", latencyMs: 1 });
    await new Promise((r) => setTimeout(r, 10));
    expect(store.getSnapshot().isGenerating).toBe(false);

    // Start another in-flight completion, then replace the provider
    store.updateInput("can you ");
    await new Promise((r) => setTimeout(r, 10));
    expect(store.getSnapshot().isGenerating).toBe(true);

    store.setProvider(createMockProvider(provider.complete));
    expect(store.getSnapshot().isGenerating).toBe(false);
    resolveComplete({ text: "add a test", p0: 0.9, geoMeanP: 0.9, source: "model", latencyMs: 1 });
    await new Promise((r) => setTimeout(r, 10));
    store.updateInput("hello world");
    expect(store.getSnapshot().isGenerating).toBe(false);
    await store.dispose();
  });

  test("acceptWord() aborts the in-flight request when chaining after the last word of a streaming partial", async () => {
    const signals: AbortSignal[] = [];
    const reqs: CompletionRequest[] = [];
    const provider = createMockProvider((req) => {
      reqs.push(req);
      if (req.signal) signals.push(req.signal);
      return new Promise(() => {});
    });
    const store = new GhostPromptStore({ provider, history: false, debounceMs: 0, turn1Mode: "normal" });
    await store.loadModel();

    store.updateInput("can you ");
    await new Promise((r) => setTimeout(r, 10));
    expect(reqs).toHaveLength(1);
    expect(signals[0].aborted).toBe(false);

    reqs[0].onPartial?.({ text: "add", p0: 0.9, geoMeanP: 0.9, tokensGenerated: 1 });
    expect(store.acceptWord()).toBe("add");
    expect(reqs).toHaveLength(2);
    expect(signals[0].aborted).toBe(true);
    expect(signals[1].aborted).toBe(false);

    await store.dispose();
    expect(signals[0].aborted).toBe(true);
    expect(signals[1].aborted).toBe(true);
  });
});

describe("OpenAICompatibleProvider", () => {
  test("handles /v1/completions with logprobs and /infill FIM mode", async () => {
    const requests: Array<{ url: string; body: Record<string, unknown> }> = [];
    const mockFetch = (async (url: string | URL | Request, init?: RequestInit) => {
      const u = String(url);
      const body = JSON.parse(String(init?.body ?? "{}"));
      requests.push({ url: u, body });

      if (u.endsWith("/infill")) {
        return new Response(
          JSON.stringify({
            content: "return a + b;",
            completion_probabilities: [{ logprob: Math.log(0.8) }, { logprob: Math.log(0.7) }],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          choices: [
            {
              text: "push to main",
              logprobs: { token_logprobs: [Math.log(0.9), Math.log(0.6)] },
            },
          ],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }) as typeof fetch;

    const comp = new OpenAICompatibleProvider({
      baseUrl: "http://127.0.0.1:8080/",
      model: "lfm2-700m",
      fetch: mockFetch,
    });
    const r1 = await comp.complete({ prefix: "commit and " });
    expect(requests[0].url).toBe("http://127.0.0.1:8080/v1/completions");
    expect(r1.text).toBe("push to main");
    expect(r1.p0).toBeCloseTo(0.9, 3);

    const infill = new OpenAICompatibleProvider({
      baseUrl: "http://127.0.0.1:8080",
      model: "qwen2.5-coder",
      mode: "infill",
      fetch: mockFetch,
    });
    const r2 = await infill.complete({ prefix: "function add(a, b) { ", suffix: " }" });
    expect(requests[1].url).toBe("http://127.0.0.1:8080/infill");
    expect(requests[1].body.input_suffix).toBe(" }");
    expect(r2.text).toBe("return a + b;");
    expect(r2.p0).toBeCloseTo(0.8, 3);
  });

  test("streams SSE chunks progressively for /v1/completions and /infill with abort support", async () => {
    const enc = new TextEncoder();
    const makeStream = (chunks: string[]) =>
      new ReadableStream<Uint8Array>({
        start(ctrl) {
          for (const c of chunks) ctrl.enqueue(enc.encode(c));
          ctrl.close();
        },
      });

    const mockFetch = (async (url: string | URL | Request) => {
      const u = String(url);
      if (u.endsWith("/infill")) {
        return new Response(
          makeStream([
            `data: {"content":"return ","completion_probabilities":[{"logprob":${Math.log(0.9)}}]}\n\n`,
            `data: {"content":"a + b;","stop":true,"completion_probabilities":[{"logprob":${Math.log(0.8)}}]}\n\n`,
          ]),
          { status: 200, headers: { "content-type": "text/event-stream" } },
        );
      }
      // Deliberately split an SSE line across two TCP chunks
      return new Response(
        makeStream([
          `data: {"choices":[{"text":"push ","logprobs":{"token_logprobs":[${Math.log(0.95)}]}}]}\n\ndata: {"cho`,
          `ices":[{"text":"to main","logprobs":{"token_logprobs":[${Math.log(0.85)}]}}]}\n\ndata: [DONE]\n\n`,
        ]),
        { status: 200, headers: { "content-type": "text/event-stream" } },
      );
    }) as typeof fetch;

    const partials: string[] = [];
    const comp = new OpenAICompatibleProvider({
      baseUrl: "http://127.0.0.1:8080",
      model: "lfm2-700m",
      fetch: mockFetch,
    });
    const r1 = await comp.complete({
      prefix: "commit and ",
      onPartial: (p) => partials.push(p.text),
    });
    expect(partials).toEqual(["push ", "push to main"]);
    expect(r1.text).toBe("push to main");
    expect(r1.p0).toBeCloseTo(0.95, 3);

    const infillPartials: string[] = [];
    const infill = new OpenAICompatibleProvider({
      baseUrl: "http://127.0.0.1:8080",
      model: "qwen2.5-coder",
      mode: "infill",
      fetch: mockFetch,
    });
    const r2 = await infill.complete({
      prefix: "function add(a, b) { ",
      suffix: " }",
      onPartial: (p) => infillPartials.push(p.text),
    });
    expect(infillPartials).toEqual(["return ", "return a + b;"]);
    expect(r2.text).toBe("return a + b;");
    expect(r2.p0).toBeCloseTo(0.9, 3);
  });

  test("reads the logprobs of llama-server and Ollama, so that the confidence filter works", async () => {
    // Two tokens of a guess with probability 0.01 each, as in llama.cpp's to_json_oaicompat()
    const choice = (tokens: string[]) => ({
      choices: [
        {
          index: 0,
          text: tokens.join(""),
          logprobs: { content: tokens.map((token, id) => ({ id, token, logprob: Math.log(0.01), top_logprobs: [] })) },
        },
      ],
    });
    const mockFetch = (async (_url: string | URL | Request, init?: RequestInit) => {
      if (!JSON.parse(String(init?.body)).stream) return Response.json(choice(["xq", "zv"]));
      const events = [["xq"], ["zv"]].map((tokens) => `data: ${JSON.stringify(choice(tokens))}\n\n`);
      return new Response(`${events.join("")}data: [DONE]\n\n`, { headers: { "content-type": "text/event-stream" } });
    }) as typeof fetch;

    for (const stream of [true, false]) {
      const provider = new OpenAICompatibleProvider({ baseUrl: "http://x", model: "m", stream, fetch: mockFetch });
      const raw = await provider.complete({ prefix: "can you add", onPartial() {} });
      expect(raw).toMatchObject({ text: "xqzv", p0: 0.01, geoMeanP: 0.01 });

      const partials: string[] = [];
      const completer = new PromptCompleter({ provider, history: false });
      const r = await completer.complete({ prefix: "can you add", onPartial: (p) => partials.push(p.text) });
      expect(r.text).toBe("");
      expect(partials).toEqual([]);
    }
  });

  test("an error event inside an SSE stream rejects the completion and closes the stream", async () => {
    const chunk = { choices: [{ text: "add a" }], content: "add a" };
    for (const mode of ["completions", "infill"] as const) {
      for (const [error, message] of [
        [{ code: 500, message: "Context size has been exceeded.", type: "server_error" }, /^Context size/],
        ["model runner has stopped", /^model runner/],
        [{ code: 500 }, /reported an error/],
      ] as const) {
        let cancelled = false;
        const body = new ReadableStream<Uint8Array>({
          start(ctrl) {
            for (const event of [chunk, { error }]) {
              ctrl.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
            }
          },
          cancel() {
            cancelled = true;
          },
        });
        const mockFetch = (async () =>
          new Response(body, { headers: { "content-type": "text/event-stream" } })) as unknown as typeof fetch;
        const provider = new OpenAICompatibleProvider({ baseUrl: "http://x", model: "m", mode, fetch: mockFetch });
        const partials: string[] = [];
        const result = provider.complete({ prefix: "can you ", onPartial: (p) => partials.push(p.text) });
        await expect(result).rejects.toThrow(message);
        expect(partials).toEqual(["add a"]);
        expect(cancelled).toBe(true);
      }
    }
  });

  test("processes a final SSE event even when the stream ends without a trailing newline", async () => {
    const enc = new TextEncoder();
    const streamOf = (chunk: string) =>
      new ReadableStream<Uint8Array>({
        start(ctrl) {
          ctrl.enqueue(enc.encode(chunk));
          ctrl.close();
        },
      });

    // Final error event with no trailing newline
    const errProvider = new OpenAICompatibleProvider({
      baseUrl: "http://x",
      model: "m",
      fetch: (async () =>
        new Response(streamOf(`data: {"error":{"message":"context exceeded"}}`), {
          headers: { "content-type": "text/event-stream" },
        })) as unknown as typeof fetch,
    });
    await expect(errProvider.complete({ prefix: "hello ", onPartial() {} })).rejects.toThrow("context exceeded");

    // Final text delta with no trailing newline (completions & infill)
    for (const [mode, line] of [
      ["completions", `data: {"choices":[{"text":"world","logprobs":{"token_logprobs":[-0.1]}}]}`],
      ["infill", `data: {"content":"world","completion_probabilities":[{"logprob":-0.1}]}`],
    ] as const) {
      const partials: string[] = [];
      const provider = new OpenAICompatibleProvider({
        baseUrl: "http://x",
        model: "m",
        mode,
        fetch: (async () =>
          new Response(streamOf(line), {
            headers: { "content-type": "text/event-stream" },
          })) as unknown as typeof fetch,
      });
      const res = await provider.complete({ prefix: "hello ", onPartial: (p) => partials.push(p.text) });
      expect(res.text).toBe("world");
      expect(partials).toEqual(["world"]);
    }
  });
});

describe("WebGpuWorkerProvider & presets", () => {
  test("resolves presets and checks support cleanly in non-browser runtimes", async () => {
    expect(resolveModelId("quality")).toBe(MODEL_PRESETS.quality.modelId);
    expect(resolveModelId("fast")).toBe(MODEL_PRESETS.fast.modelId);
    expect(resolveModelId("custom/repo")).toBe("custom/repo");

    const support = await checkWebGpuSupport();
    expect(support.supported).toBe(false);
  });

  test("bridges init progress, streaming partials, and cancel over worker protocol", async () => {
    const progressEvents: LoadProgress[] = [];
    const partialTexts: string[] = [];

    // Mock Worker + navigator.gpu for unit testing protocol flow
    const prevNav = globalThis.navigator;
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: {
        userAgent: "Mozilla/5.0 (X11; Linux x86_64)",
        gpu: {
          async requestAdapter() {
            return {
              features: { has: (f: string) => f === "shader-f16" },
              info: { vendor: "amd", architecture: "rdna-3" },
            };
          },
        },
      },
    });

    try {
      const seenMsgs: Array<{ type: string; payload?: Record<string, unknown> }> = [];
      const mockWorker = {
        onmessage: null as ((e: MessageEvent<WorkerOutboundMessage>) => void) | null,
        onerror: null as ((e: ErrorEvent) => void) | null,
        terminated: false,
        postMessage(msg: { id: number; type: string; payload?: Record<string, unknown> }) {
          seenMsgs.push({ type: msg.type, payload: msg.payload });
          queueMicrotask(() => {
            if (msg.type === "init") {
              this.onmessage?.({
                data: { id: msg.id, event: "progress", progress: { status: "progress", progress: 50 } },
              } as MessageEvent<WorkerOutboundMessage>);
              this.onmessage?.({
                data: { id: msg.id, ok: true, result: { loadMs: 100 } },
              } as MessageEvent<WorkerOutboundMessage>);
            } else if (msg.type === "complete") {
              this.onmessage?.({
                data: {
                  id: msg.id,
                  event: "partial",
                  partial: { text: "push", p0: 0.9, geoMeanP: 0.9, tokensGenerated: 2 },
                },
              } as MessageEvent<WorkerOutboundMessage>);
              this.onmessage?.({
                data: {
                  id: msg.id,
                  ok: true,
                  result: { text: "push to main", p0: 0.9, geoMeanP: 0.8, source: "model", latencyMs: 42 },
                },
              } as MessageEvent<WorkerOutboundMessage>);
            } else {
              this.onmessage?.({
                data: { id: msg.id, ok: true, result: {} },
              } as MessageEvent<WorkerOutboundMessage>);
            }
          });
        },
        terminate() {
          this.terminated = true;
        },
      };

      const provider = new WebGpuWorkerProvider({
        model: "fast",
        createWorker: () => mockWorker as unknown as Worker,
      });

      const sup = await provider.isSupported();
      expect(sup.supported).toBe(true);
      expect(sup.details?.recommendedDtype).toBe("q4f16");

      await provider.load((p) => progressEvents.push(p));
      expect(progressEvents).toHaveLength(1);

      await provider.prewarm("Assistant: Done.\n\nUser:");
      expect(
        seenMsgs.some((m) => m.type === "prewarm" && m.payload?.staticPrefix === "Assistant: Done.\n\nUser:"),
      ).toBe(true);

      const res = await provider.complete({
        prefix: "Assistant: Done.\n\nUser: commit and ",
        staticPrefix: "Assistant: Done.\n\nUser:",
        onPartial: (p) => partialTexts.push(p.text),
      });
      expect(partialTexts).toEqual(["push"]);
      expect(res.text).toBe("push to main");
      const completeMsg = seenMsgs.find((m) => m.type === "complete");
      expect(completeMsg?.payload?.staticPrefix).toBe("Assistant: Done.\n\nUser:");

      await provider.dispose();
      expect(mockWorker.terminated).toBe(true);
    } finally {
      Object.defineProperty(globalThis, "navigator", { configurable: true, value: prevNav });
    }
  });

  test("shares a running load, survives dispose() during a load and replaces a failed worker", async () => {
    // Answers "init" only when the test says so, and everything else at once
    class ManualWorker {
      onmessage: ((e: { data: WorkerOutboundMessage }) => void) | null = null;
      onerror: ((e: { message: string }) => void) | null = null;
      terminated = false;
      readonly inits: number[] = [];
      postMessage(msg: { id: number; type: string }) {
        if (msg.type === "init") this.inits.push(msg.id);
        else queueMicrotask(() => this.answer(msg.id));
      }
      answer(id: number) {
        if (!this.terminated) this.onmessage?.({ data: { id, ok: true, result: { text: "hi" } } });
      }
      progress(progress: number) {
        this.onmessage?.({
          data: { id: this.inits[0], event: "progress", progress: { status: "progress", progress } },
        });
      }
      terminate() {
        this.terminated = true;
      }
    }
    const workers: ManualWorker[] = [];
    const provider = new WebGpuWorkerProvider({
      createWorker: () => {
        workers.push(new ManualWorker());
        return workers.at(-1) as unknown as Worker;
      },
    });
    provider.isSupported = async () => ({ supported: true });
    const tick = () => new Promise((r) => setTimeout(r, 0));

    // A failed worker does not block the retry
    const failed = provider.load();
    await tick();
    workers[0].onerror?.({ message: "404" });
    await expect(failed).rejects.toThrow("404");
    expect(workers[0].terminated).toBe(true);

    // dispose() during a load ends it at once, before and after the worker is started
    for (const started of [true, false]) {
      const disposed = provider.load();
      if (started) await tick();
      const reason = disposed.catch((err: Error) => err.message);
      await provider.dispose();
      expect(await reason).toContain("disposed");
    }
    expect(workers.map((w) => w.terminated)).toEqual([true, true]);
    await expect(provider.complete({ prefix: "can you " })).rejects.toThrow("not loaded");

    // Parallel loads send one "init", and all of them see the progress
    const progress: string[] = [];
    const loads = ["a", "b"].map((name) => provider.load((p) => progress.push(`${name} ${p.progress}`)));
    await tick();
    expect(workers).toHaveLength(3);
    expect(workers[2].inits).toHaveLength(1);
    workers[2].progress(50);
    expect(progress).toEqual(["a 50", "b 50"]);
    workers[2].answer(workers[2].inits[0]);
    await Promise.all(loads);
    expect((await provider.complete({ prefix: "can you " })).text).toBe("hi");

    // An uncaught error in a worker with a loaded model ends only what was running
    const running = provider.complete({ prefix: "can you " });
    workers[2].onerror?.({ message: "uncaught" });
    await expect(running).rejects.toThrow("uncaught");
    expect((await provider.complete({ prefix: "can you " })).text).toBe("hi");
    expect(workers).toHaveLength(3);
    await provider.dispose();
    expect(workers[2].terminated).toBe(true);
  });

  test("load() called during an in-flight dispose() spawns a fresh worker and is not terminated by dispose()", async () => {
    class DelayedDisposeWorker {
      onmessage: ((e: { data: WorkerOutboundMessage }) => void) | null = null;
      onerror: ((e: { message: string }) => void) | null = null;
      terminated = false;
      pendingDispose: (() => void) | null = null;
      postMessage(msg: { id: number; type: string }) {
        if (msg.type === "init") {
          setTimeout(() => {
            if (!this.terminated) this.onmessage?.({ data: { id: msg.id, ok: true, result: { modelId: "m" } } });
          }, 15);
        } else if (msg.type === "dispose") {
          this.pendingDispose = () => {
            if (!this.terminated) this.onmessage?.({ data: { id: msg.id, ok: true, result: { disposed: true } } });
          };
        } else if (msg.type === "complete") {
          queueMicrotask(() => {
            if (!this.terminated) {
              this.onmessage?.({
                data: {
                  id: msg.id,
                  ok: true,
                  result: { text: "ok", p0: 1, geoMeanP: 1, source: "model", latencyMs: 1 },
                },
              });
            }
          });
        }
      }
      terminate() {
        this.terminated = true;
      }
    }

    const workers: DelayedDisposeWorker[] = [];
    const provider = new WebGpuWorkerProvider({
      createWorker: () => {
        const w = new DelayedDisposeWorker();
        workers.push(w);
        return w as unknown as Worker;
      },
    });
    provider.isSupported = async () => ({ supported: true });

    await provider.load();
    expect(workers).toHaveLength(1);

    const disposing = provider.dispose();
    const reloading = provider.load();
    await new Promise((r) => setTimeout(r, 5));
    expect(workers).toHaveLength(2);
    workers[0].pendingDispose?.();

    await disposing;
    await reloading;
    expect(workers[0].terminated).toBe(true);
    expect(workers[1].terminated).toBe(false);
    expect((await provider.complete({ prefix: "hello " })).text).toBe("ok");

    const finalDispose = provider.dispose();
    workers[1].pendingDispose?.();
    await finalDispose;
    expect(workers[1].terminated).toBe(true);
  });
});

describe("model catalog & HF discovery", () => {
  test("fetchModelCatalog loads remote catalog and falls back cleanly on network failure", async () => {
    const okFetch = (async () =>
      new Response(
        JSON.stringify({
          schemaVersion: 1,
          updatedAt: "2026-12-06",
          models: [
            {
              id: "quality",
              label: "Quality",
              modelId: "onnx-community/LFM2-700M-ONNX",
              downloadMb: 496,
              languages: "EN, DE",
              supportsFim: false,
              verified: true,
              notes: "ok",
            },
          ],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      )) as unknown as typeof fetch;

    const remote = await fetchModelCatalog({ fetch: okFetch });
    expect(remote.updatedAt).toBe("2026-12-06");
    expect(remote.models).toHaveLength(1);

    const failFetch = (async () => {
      throw new Error("offline");
    }) as unknown as typeof fetch;
    const fallback = await fetchModelCatalog({ fetch: failFetch });
    expect(fallback.updatedAt).toBe("bundled");
    expect(fallback.models.length).toBeGreaterThanOrEqual(4);
  });

  test("discoverHuggingFaceModels filters gated, multimodal, oversized, and blocklisted repos", async () => {
    const hfPayload = [
      {
        id: "onnx-community/LFM2-700M-ONNX",
        gated: false,
        downloads: 5000,
        siblings: [
          { rfilename: "onnx/model_q4f16.onnx", size: 200_000 },
          { rfilename: "onnx/model_q4f16.onnx_data", size: 496_000_000 },
        ],
      },
      {
        id: "onnx-community/gemma-3-270m-ONNX", // default blocklisted
        gated: false,
        downloads: 9000,
        siblings: [{ rfilename: "onnx/model_q4f16.onnx", size: 488_000_000 }],
      },
      {
        id: "onnx-community/Tiny-VL-500M-ONNX", // excluded vision-language
        gated: false,
        downloads: 3000,
        siblings: [{ rfilename: "onnx/model_q4f16.onnx", size: 300_000_000 }],
      },
      {
        id: "onnx-community/Gated-500M-ONNX", // gated
        gated: "auto",
        downloads: 2000,
        siblings: [{ rfilename: "onnx/model_q4f16.onnx", size: 300_000_000 }],
      },
      {
        id: "onnx-community/Huge-3B-ONNX", // > 750 MB
        gated: false,
        downloads: 8000,
        siblings: [{ rfilename: "onnx/model_q4f16.onnx", size: 1_800_000_000 }],
      },
      {
        id: "onnx-community/NewMini-400M-ONNX", // valid experimental candidate
        gated: false,
        downloads: 1200,
        siblings: [
          { rfilename: "onnx/model_q4f16.onnx", size: 100_000 },
          { rfilename: "onnx/model_q4f16.onnx_data", size: 310_000_000 },
        ],
      },
    ];

    const mockFetch = (async () =>
      new Response(JSON.stringify(hfPayload), {
        status: 200,
        headers: { "content-type": "application/json" },
      })) as unknown as typeof fetch;

    const found = await discoverHuggingFaceModels({ maxDownloadMb: 750, fetch: mockFetch });
    expect(found.map((m) => [m.modelId, m.downloadMb, m.verified])).toEqual([
      ["onnx-community/LFM2-700M-ONNX", 496, true],
      ["onnx-community/NewMini-400M-ONNX", 310, false],
    ]);
  });
});

describe("multi-candidate predictions (opt-in)", () => {
  test("PromptHistory.matchMany returns ranked distinct suffixes", () => {
    const history = new PromptHistory({ storageKey: null });
    history.record("commit and push to main");
    history.record("commit and push to main");
    history.record("commit and push to main");
    history.record("commit and tag v0.3.0");
    history.record("commit and open a PR");

    const matches = history.matchMany("commit and ", 3);
    expect(matches.map((m) => m.completion)).toEqual(["push to main", "open a PR", "tag v0.3.0"]);
    expect(history.match("commit and ")?.completion).toBe("push to main");
  });

  test("selectTypeaheadCandidates switches cleanly to matching secondary candidate", () => {
    const cands = [
      { text: "add a unit test", p0: 0.55, geoMeanP: 0.7, source: "model" as const },
      { text: "explain the fix", p0: 0.25, geoMeanP: 0.65, source: "model" as const },
      { text: "explain why it broke", p0: 0.15, geoMeanP: 0.6, source: "model" as const },
    ];

    // Typing "ex" while candidate 0 ("add a unit test") is active switches to candidates 1 & 2
    const next = selectTypeaheadCandidates("can you ex", "can you ", cands, 0);
    expect(next).not.toBeNull();
    expect(next!.candidates.map((c) => c.text)).toEqual(["plain the fix", "plain why it broke"]);
    expect(next!.activeIndex).toBe(0);

    // Non-matching typing returns null
    expect(selectTypeaheadCandidates("can you zz", "can you ", cands, 0)).toBeNull();
  });

  test("PromptCompleter deduplicates, trims, and confidence-gates multi-candidate output", async () => {
    let seenMaxCandidates: number | undefined;
    const provider: CompletionProvider = {
      id: "multi-mock",
      async isSupported() {
        return { supported: true };
      },
      async load() {},
      async complete(req) {
        seenMaxCandidates = req.maxCandidates;
        return {
          text: "add a unit test.\nUser: extra",
          p0: 0.55,
          geoMeanP: 0.72,
          source: "model",
          latencyMs: 30,
          candidates: [
            { text: "add a unit test.\nUser: extra", p0: 0.55, geoMeanP: 0.72, source: "model" },
            { text: "add a unit test.", p0: 0.4, geoMeanP: 0.7, source: "model" }, // duplicate after trim
            { text: "explain the fix?", p0: 0.22, geoMeanP: 0.64, source: "model" }, // passes secondary floor
            { text: "hallucinated low conf", p0: 0.04, geoMeanP: 0.2, source: "model" }, // gated out
          ],
        };
      },
      async dispose() {},
    };

    const completer = new PromptCompleter({
      provider,
      history: { storageKey: null },
      maxCandidates: 3,
    });
    const res = await completer.complete({
      prefix: "can you ",
      conversationTail: [{ role: "assistant", text: "Fixed auth." }],
    });

    expect(seenMaxCandidates).toBe(3);
    expect(res.text).toBe("add a unit test.");
    expect(res.candidates?.map((c) => c.text)).toEqual(["add a unit test.", "explain the fix?"]);
  });

  test("GhostPromptStore cycles candidates and performs 0 ms multi-candidate typeahead", async () => {
    let calls = 0;
    const provider: CompletionProvider = {
      id: "store-multi",
      async isSupported() {
        return { supported: true };
      },
      async load() {},
      async complete() {
        calls++;
        return {
          text: "add a unit test",
          p0: 0.6,
          geoMeanP: 0.75,
          source: "model",
          latencyMs: 12,
          candidates: [
            { text: "add a unit test", p0: 0.6, geoMeanP: 0.75, source: "model" },
            { text: "explain the fix", p0: 0.25, geoMeanP: 0.68, source: "model" },
            { text: "check edge cases", p0: 0.15, geoMeanP: 0.64, source: "model" },
          ],
        };
      },
      async dispose() {},
    };

    const store = new GhostPromptStore({
      provider,
      history: { storageKey: null },
      maxCandidates: 3,
      debounceMs: 10,
      wordBoundaryDebounceMs: 5,
    });
    await store.loadModel();

    store.updateInput("can you ", {
      conversationTail: [{ role: "assistant", text: "Fixed auth." }],
    });
    await new Promise((r) => setTimeout(r, 40));

    expect(calls).toBe(1);
    expect(store.getSnapshot().suggestion).toBe("add a unit test");
    expect(store.getSnapshot().candidates).toHaveLength(3);
    expect(store.getSnapshot().activeIndex).toBe(0);

    // Cycle forward and backward with wrap-around
    store.nextCandidate();
    expect(store.getSnapshot().suggestion).toBe("explain the fix");
    expect(store.getSnapshot().activeIndex).toBe(1);

    store.nextCandidate();
    expect(store.getSnapshot().suggestion).toBe("check edge cases");
    expect(store.getSnapshot().activeIndex).toBe(2);

    store.nextCandidate();
    expect(store.getSnapshot().suggestion).toBe("add a unit test");
    expect(store.getSnapshot().activeIndex).toBe(0);

    store.prevCandidate();
    expect(store.getSnapshot().suggestion).toBe("check edge cases");
    expect(store.getSnapshot().activeIndex).toBe(2);

    // Switch back to 0, then type "ex" -> switches to candidate #2 in 0 ms without a new provider call
    store.nextCandidate();
    store.updateInput("can you ex", {
      conversationTail: [{ role: "assistant", text: "Fixed auth." }],
    });
    expect(store.getSnapshot().suggestion).toBe("plain the fix");
    expect(store.getSnapshot().candidates).toHaveLength(1);
    await new Promise((r) => setTimeout(r, 30));
    expect(calls).toBe(1);

    await store.dispose();
  });

  test("OpenAICompatibleProvider handles n > 1 for both SSE streaming and JSON responses", async () => {
    const seenBodies: Array<Record<string, unknown>> = [];
    const ssePayload = [
      'data: {"choices":[{"index":0,"text":"add ","logprobs":{"token_logprobs":[-0.4]}}]}\n\n',
      'data: {"choices":[{"index":1,"text":"explain ","logprobs":{"token_logprobs":[-0.9]}}]}\n\n',
      'data: {"choices":[{"index":0,"text":"a test","logprobs":{"token_logprobs":[-0.2]}}]}\n\n',
      'data: {"choices":[{"index":1,"text":"the diff","logprobs":{"token_logprobs":[-0.3]}}]}\n\n',
      "data: [DONE]\n\n",
    ].join("");

    const sseFetch = (async (_url: string | URL | Request, init?: RequestInit) => {
      seenBodies.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
      return new Response(ssePayload, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      });
    }) as unknown as typeof fetch;

    const sseProvider = new OpenAICompatibleProvider({
      baseUrl: "http://127.0.0.1:8080",
      model: "lfm2",
      stream: true,
      fetch: sseFetch,
    });
    const partials: string[] = [];
    const sseRes = await sseProvider.complete({
      prefix: "can you ",
      maxCandidates: 2,
      onPartial: (p) => partials.push(p.text),
    });
    expect(seenBodies[0]?.n).toBe(2);
    expect(typeof seenBodies[0]?.temperature).toBe("number");
    expect(Number(seenBodies[0]?.temperature)).toBeGreaterThan(0);
    expect(partials).toContain("add a test");
    expect(sseRes.text).toBe("add a test");
    expect(sseRes.candidates?.map((c) => c.text)).toEqual(["add a test", "explain the diff"]);

    const jsonFetch = (async () =>
      new Response(
        JSON.stringify({
          choices: [
            { text: "add a test", logprobs: { token_logprobs: [-0.3, -0.2] } },
            { text: "explain the diff", logprobs: { token_logprobs: [-0.8, -0.4] } },
          ],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      )) as unknown as typeof fetch;

    const jsonProvider = new OpenAICompatibleProvider({
      baseUrl: "http://127.0.0.1:8080",
      model: "lfm2",
      stream: false,
      fetch: jsonFetch,
    });
    const jsonRes = await jsonProvider.complete({ prefix: "can you ", maxCandidates: 2 });
    expect(jsonRes.candidates?.map((c) => c.text)).toEqual(["add a test", "explain the diff"]);
  });
});

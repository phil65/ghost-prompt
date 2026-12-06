import { MODEL_PRESETS, type ModelPreset } from "./types.js";

export const DEFAULT_MODELS_CATALOG_URL = "https://phil65.github.io/ghost-prompt/models.json";

export interface CatalogModel extends Omit<ModelPreset, "id"> {
  id: string;
  recommendedDtype?: "q4f16" | "q4";
  verified: boolean;
}

export interface ModelCatalog {
  schemaVersion: number;
  updatedAt: string;
  models: CatalogModel[];
  blocklist?: Array<{ modelId: string; reason: string }>;
}

export interface FetchModelCatalogOptions {
  /** Remote `models.json` URL (default `DEFAULT_MODELS_CATALOG_URL`). */
  url?: string;
  /** Custom `fetch` implementation. */
  fetch?: typeof fetch;
  /** Optional abort signal. */
  signal?: AbortSignal;
}

export interface DiscoveredModel {
  modelId: string;
  label: string;
  downloadMb: number;
  dtype: "q4f16" | "q4";
  downloads: number;
  lastModified?: string;
  verified: boolean;
}

export interface DiscoverModelsOptions {
  /** Hugging Face organization/user to search (default `"onnx-community"`). */
  author?: string;
  /** Maximum quantized ONNX download size in MB (default `750`). */
  maxDownloadMb?: number;
  /** Maximum number of HF API results to inspect (default `50`). */
  limit?: number;
  /** Known verified model IDs to mark `verified: true` (defaults to `MODEL_PRESETS`). */
  verifiedModelIds?: ReadonlySet<string>;
  /** Model IDs to exclude (e.g. broken ONNX graphs). */
  blocklist?: ReadonlySet<string>;
  /** Custom `fetch` implementation. */
  fetch?: typeof fetch;
  /** Optional abort signal. */
  signal?: AbortSignal;
}

interface HfSibling {
  rfilename?: string;
  size?: number;
}

interface HfApiModel {
  id?: string;
  gated?: boolean | string;
  downloads?: number;
  lastModified?: string;
  tags?: string[];
  siblings?: HfSibling[];
}

const EXCLUDED_NAME_RE =
  /(?:^|[-_])(vl|vision|vlm|audio|whisper|tts|asr|speech|embed|embedding|rerank|ocr|caption|clip|siglip|colpali|omni)(?:$|[-_])/i;

// Skip obviously oversized >=2B models before fetching per-repo blob sizes
const LARGE_PARAM_RE = /(?:^|[-_])(?:[2-9]|[1-9]\d+)(?:\.\d+)?b(?:$|[-_])/i;

const EXCLUDED_TAGS = new Set([
  "image-text-to-text",
  "automatic-speech-recognition",
  "text-to-speech",
  "feature-extraction",
  "sentence-similarity",
  "audio-text-to-text",
  "video-text-to-text",
]);

/** Returns the built-in bundled `MODEL_PRESETS` formatted as a `ModelCatalog`. */
export function getBundledModelCatalog(): ModelCatalog {
  return {
    schemaVersion: 1,
    updatedAt: "bundled",
    models: Object.values(MODEL_PRESETS).map((p) => ({
      ...p,
      recommendedDtype: "q4f16",
      verified: true,
    })),
  };
}

/**
 * Fetches the verified remote `models.json` catalog (hosted on GitHub Pages by default),
 * falling back cleanly to the bundled `MODEL_PRESETS` if offline or unreachable.
 */
export async function fetchModelCatalog(
  options: FetchModelCatalogOptions = {},
): Promise<ModelCatalog> {
  const url = options.url ?? DEFAULT_MODELS_CATALOG_URL;
  const fetchImpl = options.fetch ?? globalThis.fetch?.bind(globalThis);
  if (typeof fetchImpl !== "function") {
    return getBundledModelCatalog();
  }

  try {
    const resp = await fetchImpl(url, { signal: options.signal });
    if (!resp.ok) return getBundledModelCatalog();
    const parsed = (await resp.json()) as Partial<ModelCatalog>;
    if (!parsed || !Array.isArray(parsed.models) || parsed.models.length === 0) {
      return getBundledModelCatalog();
    }
    const models = parsed.models.filter(
      (m): m is CatalogModel =>
        Boolean(m && typeof m.modelId === "string" && typeof m.label === "string"),
    );
    if (models.length === 0) return getBundledModelCatalog();
    return {
      schemaVersion: typeof parsed.schemaVersion === "number" ? parsed.schemaVersion : 1,
      updatedAt: typeof parsed.updatedAt === "string" ? parsed.updatedAt : "unknown",
      models,
      blocklist: Array.isArray(parsed.blocklist) ? parsed.blocklist : undefined,
    };
  } catch {
    return getBundledModelCatalog();
  }
}

function hasOnnxVariant(siblings: HfSibling[], baseName: string): boolean {
  return siblings.some((s) => s.rfilename === `onnx/${baseName}.onnx`);
}

function measureOnnxVariantBytes(siblings: HfSibling[], baseName: string): number | null {
  let foundGraph = false;
  let total = 0;
  for (const s of siblings) {
    const name = s.rfilename ?? "";
    if (name === `onnx/${baseName}.onnx`) {
      foundGraph = true;
      total += s.size ?? 0;
    } else if (
      name === `onnx/${baseName}.onnx_data` ||
      name.startsWith(`onnx/${baseName}.onnx_data_`)
    ) {
      total += s.size ?? 0;
    }
  }
  return foundGraph && total > 0 ? total : null;
}

/**
 * Queries the public CORS-enabled Hugging Face API for small, ungated, WebGPU-compatible
 * (`q4f16` / `q4`) ONNX text-generation models.
 *
 * Results not in `verifiedModelIds` are returned with `verified: false` so UIs can clearly
 * label them as experimental.
 */
export async function discoverHuggingFaceModels(
  options: DiscoverModelsOptions = {},
): Promise<DiscoveredModel[]> {
  const author = options.author ?? "onnx-community";
  const maxDownloadMb = options.maxDownloadMb ?? 750;
  const limit = options.limit ?? 50;
  const fetchImpl = options.fetch ?? globalThis.fetch?.bind(globalThis);
  if (typeof fetchImpl !== "function") {
    throw new Error("Global fetch is not available in this runtime.");
  }

  const verifiedIds =
    options.verifiedModelIds ?? new Set(Object.values(MODEL_PRESETS).map((p) => p.modelId));
  const blocklist = options.blocklist ?? new Set(["onnx-community/gemma-3-270m-ONNX"]);

  const url =
    `https://huggingface.co/api/models?author=${encodeURIComponent(author)}` +
    `&pipeline_tag=text-generation&sort=downloads&direction=-1` +
    `&limit=${limit}&full=true`;

  const resp = await fetchImpl(url, { signal: options.signal });
  if (!resp.ok) {
    throw new Error(`Hugging Face API returned HTTP ${resp.status}`);
  }

  const rawList = (await resp.json()) as HfApiModel[];
  if (!Array.isArray(rawList)) return [];

  // Stage 1: fast metadata filter from list response
  const shortlisted: Array<{ item: HfApiModel; modelId: string; dtype: "q4f16" | "q4" }> = [];
  for (const item of rawList) {
    const modelId = item.id;
    if (!modelId || item.gated || blocklist.has(modelId)) continue;

    const repoName = modelId.split("/").pop() ?? modelId;
    if (EXCLUDED_NAME_RE.test(repoName)) continue;
    if (maxDownloadMb < 1100 && LARGE_PARAM_RE.test(repoName)) continue;
    if (item.tags?.some((t) => EXCLUDED_TAGS.has(t))) continue;

    const siblings = item.siblings ?? [];
    if (hasOnnxVariant(siblings, "model_q4f16")) {
      shortlisted.push({ item, modelId, dtype: "q4f16" });
    } else if (hasOnnxVariant(siblings, "model_q4")) {
      shortlisted.push({ item, modelId, dtype: "q4" });
    }
  }

  // Stage 2: resolve exact blob sizes (the HF list endpoint omits `size`, while `?blobs=true` includes it)
  const results: DiscoveredModel[] = [];
  const batchSize = 5;
  for (let i = 0; i < shortlisted.length; i += batchSize) {
    const batch = shortlisted.slice(i, i + batchSize);
    const resolved = await Promise.all(
      batch.map(async ({ item, modelId, dtype }) => {
        const baseName = dtype === "q4f16" ? "model_q4f16" : "model_q4";
        let bytes = measureOnnxVariantBytes(item.siblings ?? [], baseName);

        if (bytes === null) {
          try {
            const detailResp = await fetchImpl(
              `https://huggingface.co/api/models/${modelId}?blobs=true`,
              { signal: options.signal },
            );
            if (!detailResp.ok) return null;
            const detail = (await detailResp.json()) as HfApiModel;
            if (detail.gated) return null;
            bytes = measureOnnxVariantBytes(detail.siblings ?? [], baseName);
          } catch {
            return null;
          }
        }

        if (bytes === null) return null;
        const downloadMb = Math.round(bytes / 1_000_000);
        if (downloadMb <= 0 || downloadMb > maxDownloadMb) return null;

        const repoName = modelId.split("/").pop() ?? modelId;
        const cleanName = repoName.replace(/-ONNX$/i, "");
        return {
          modelId,
          label: `${cleanName} (~${downloadMb} MB, ${dtype})`,
          downloadMb,
          dtype,
          downloads: item.downloads ?? 0,
          lastModified: item.lastModified,
          verified: verifiedIds.has(modelId),
        } satisfies DiscoveredModel;
      }),
    );

    for (const r of resolved) {
      if (r) results.push(r);
    }
  }

  return results;
}

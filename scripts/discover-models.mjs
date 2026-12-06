import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { discoverHuggingFaceModels } from "../dist/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, "..");
const catalogPath = join(rootDir, "models.json");

const args = process.argv.slice(2);
const DRY_RUN = args.includes("--dry-run");
const RUN_SMOKE = args.includes("--smoke");
const getArg = (name, fallback) => {
  const idx = args.indexOf(`--${name}`);
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : fallback;
};
const MAX_MB = Number(getArg("max-mb", "750"));
const MAX_NEW = Number(getArg("max-new", "3"));

const SUPPORTED_ARCHS = new Set([
  "lfm2",
  "llama",
  "qwen2",
  "qwen3",
  "gemma3_text",
  "mistral",
  "phi3",
]);

async function fetchJson(url) {
  const resp = await fetch(url);
  if (!resp.ok) return null;
  return resp.json();
}

function smokeCheckInSubprocess(modelId, dtype) {
  const script = `
    import { AutoModelForCausalLM, AutoTokenizer } from "@huggingface/transformers";
    const tok = await AutoTokenizer.from_pretrained(${JSON.stringify(modelId)});
    const model = await AutoModelForCausalLM.from_pretrained(${JSON.stringify(modelId)}, { dtype: ${JSON.stringify(dtype)} });
    const inp = tok("To install the package using npm, run the following");
    const out = await model.generate({ ...inp, max_new_tokens: 6, do_sample: false });
    const text = tok.decode(Array.from(out.data).map(Number), { skip_special_tokens: true });
    await model.dispose();
    if (!text || text.length < 10) process.exit(2);
    console.log("SMOKE_OK:", JSON.stringify(text.slice(-40)));
  `;
  try {
    const out = execFileSync("node", ["--input-type=module", "-e", script], {
      cwd: rootDir,
      encoding: "utf8",
      env: { ...process.env, OMP_NUM_THREADS: "4" },
      timeout: 180_000,
      stdio: ["ignore", "pipe", "pipe"],
    });
    return { ok: true, output: out.trim() };
  } catch (err) {
    return {
      ok: false,
      error: (err?.stderr || err?.message || String(err)).toString().slice(0, 300),
    };
  }
}

const catalog = JSON.parse(readFileSync(catalogPath, "utf8"));
const knownIds = new Set(catalog.models.map((m) => m.modelId));
const blocklist = new Set((catalog.blocklist ?? []).map((b) => b.modelId));

console.log(`Discovering ungated onnx-community text-generation models <= ${MAX_MB} MB...`);
const discovered = await discoverHuggingFaceModels({
  maxDownloadMb: MAX_MB,
  limit: 60,
  verifiedModelIds: knownIds,
  blocklist,
});

console.log(`Found ${discovered.length} candidate(s) matching size/format filters.`);
const newCandidates = discovered.filter((d) => !knownIds.has(d.modelId));
console.log(`${newCandidates.length} new candidate(s) not yet in models.json.`);

let added = 0;
for (const cand of newCandidates) {
  if (added >= MAX_NEW) break;

  const cfg = await fetchJson(`https://huggingface.co/${cand.modelId}/raw/main/config.json`);
  const arch = cfg?.model_type;
  if (!arch || !SUPPORTED_ARCHS.has(arch)) {
    console.log(`  skip ${cand.modelId}: unsupported arch=${arch ?? "unknown"}`);
    continue;
  }

  const tc = await fetchJson(`https://huggingface.co/${cand.modelId}/raw/main/tokenizer_config.json`);
  const supportsFim = JSON.stringify(tc?.added_tokens_decoder ?? "").includes("fim_prefix");

  console.log(
    `  candidate: ${cand.modelId} (${cand.downloadMb} MB, ${cand.dtype}, arch=${arch}, fim=${supportsFim}, downloads=${cand.downloads})`,
  );

  if (DRY_RUN) {
    added++;
    continue;
  }

  if (RUN_SMOKE) {
    console.log(`    running subprocess smoke check...`);
    const smoke = smokeCheckInSubprocess(cand.modelId, cand.dtype);
    if (!smoke.ok) {
      console.log(`    FAILED smoke check: ${smoke.error}`);
      continue;
    }
    console.log(`    ${smoke.output}`);
  }

  const shortId = (cand.modelId.split("/").pop() ?? cand.modelId)
    .replace(/-ONNX$/i, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-");

  catalog.models.push({
    id: shortId,
    label: `${(cand.modelId.split("/").pop() ?? cand.modelId).replace(/-ONNX$/i, "")} (~${cand.downloadMb} MB)`,
    modelId: cand.modelId,
    downloadMb: cand.downloadMb,
    languages: "multilingual",
    supportsFim,
    recommendedDtype: cand.dtype,
    verified: RUN_SMOKE,
    notes: `Auto-discovered ${arch} ONNX model (${cand.downloads.toLocaleString("en-US")} HF downloads).`,
  });
  added++;
}

if (!DRY_RUN && added > 0) {
  catalog.updatedAt = new Date().toISOString().slice(0, 10);
  writeFileSync(catalogPath, `${JSON.stringify(catalog, null, 2)}\n`);
  console.log(`Updated models.json with ${added} new model(s).`);
} else {
  console.log(DRY_RUN ? "Dry run complete (no files modified)." : "No new verified models added.");
}

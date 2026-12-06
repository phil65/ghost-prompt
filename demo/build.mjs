import { copyFileSync, mkdirSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const demoDir = join(root, "demo");
const outDir = join(root, "demo-dist");

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

const [appBuild, workerBuild] = await Promise.all([
  Bun.build({
    entrypoints: [join(demoDir, "app.ts")],
    outdir: outDir,
    naming: "app.bundle.mjs",
    target: "browser",
    format: "esm",
    minify: true,
  }),
  Bun.build({
    entrypoints: [join(root, "src/webgpu-worker.ts")],
    outdir: outDir,
    naming: "worker.bundle.mjs",
    target: "browser",
    format: "esm",
    minify: true,
  }),
]);

if (!appBuild.success || !workerBuild.success) {
  console.error("Demo build failed:", appBuild.logs, workerBuild.logs);
  process.exit(1);
}

copyFileSync(join(demoDir, "index.html"), join(outDir, "index.html"));
copyFileSync(join(root, "models.json"), join(outDir, "models.json"));
console.log(`Built static demo into ${outDir}`);

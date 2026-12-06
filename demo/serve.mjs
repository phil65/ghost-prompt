import { readFileSync, existsSync } from "node:fs";
import http from "node:http";
import { extname, join, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const distDir = join(root, "dist");
const ortDir = join(root, "node_modules/onnxruntime-web/dist");
const demoDir = join(root, "demo");
const workerOut = join(demoDir, "worker.bundle.mjs");
const cmOut = join(demoDir, "cm.bundle.mjs");

// Ensure dist/ is built
if (!existsSync(join(distDir, "index.js"))) {
  console.log("Building dist/ first...");
  Bun.spawnSync(["bun", "run", "build"], { cwd: root, stdio: "inherit" });
}

// Bundle the WebGPU worker + CodeMirror 6 demo helper for browser ES modules
console.log("Bundling demo WebGPU worker and CodeMirror 6 adapter...");
const [workerBuild, cmBuild] = await Promise.all([
  Bun.build({
    entrypoints: [join(root, "src/webgpu-worker.ts")],
    outdir: demoDir,
    naming: "worker.bundle.mjs",
    target: "browser",
    format: "esm",
    minify: true,
  }),
  Bun.build({
    entrypoints: [join(demoDir, "cm-entry.ts")],
    outdir: demoDir,
    naming: "cm.bundle.mjs",
    target: "browser",
    format: "esm",
    minify: true,
  }),
]);
if (!workerBuild.success || !cmBuild.success) {
  console.error("Demo bundle failed:", workerBuild.logs, cmBuild.logs);
  process.exit(1);
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json",
};

const port = Number(process.env.PORT || "4173");
const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];
  let filePath;
  if (urlPath === "/" || urlPath === "/index.html") {
    filePath = join(demoDir, "index.html");
  } else if (urlPath === "/worker.bundle.mjs") {
    filePath = workerOut;
  } else if (urlPath === "/cm.bundle.mjs") {
    filePath = cmOut;
  } else if (urlPath.startsWith("/dist/")) {
    filePath = join(distDir, urlPath.slice("/dist/".length));
  } else if (urlPath.startsWith("/ort/")) {
    filePath = join(ortDir, urlPath.slice("/ort/".length));
  } else {
    res.writeHead(404);
    res.end("Not found");
    return;
  }

  if (!existsSync(filePath)) {
    res.writeHead(404);
    res.end("Not found");
    return;
  }
  res.writeHead(200, { "content-type": MIME[extname(filePath)] || "application/octet-stream" });
  res.end(readFileSync(filePath));
});

server.listen(port, "127.0.0.1", () => {
  console.log(`ghost-prompt demo running at http://localhost:${port}`);
});

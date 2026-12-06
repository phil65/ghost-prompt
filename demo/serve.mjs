import { existsSync, readFileSync } from "node:fs";
import http from "node:http";
import { extname, join, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const outDir = join(root, "demo-dist");

// Always build the exact static bundle used for GitHub Pages
const build = Bun.spawnSync(["bun", "run", "demo/build.mjs"], { cwd: root, stdio: "inherit" });
if (build.exitCode !== 0) process.exit(build.exitCode);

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
  const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
  const filePath = join(outDir, rel);

  if (!filePath.startsWith(outDir) || !existsSync(filePath)) {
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

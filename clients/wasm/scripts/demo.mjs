// Assemble the browser demo in demo/vendor and, with --serve, host it.
//
// A module worker cannot use an import map, so the jco output's bare
// `@bytecodealliance/preview2-shim/*` imports are rewritten to relative paths
// and the shim's browser build is copied next to it. Run `npm run build` first.
//
//   node scripts/demo.mjs                  assemble demo/vendor
//   node scripts/demo.mjs --serve [port]   assemble, then serve demo/
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(fileURLToPath(import.meta.url), "../..");
const dist = join(root, "dist");
const demo = join(root, "demo");
const vendor = join(demo, "vendor");
const shim = join(root, "node_modules/@bytecodealliance/preview2-shim/lib/browser");

if (!existsSync(join(dist, "propagon.js"))) {
  console.error("dist/propagon.js is missing: run `npm run build` first.");
  process.exit(1);
}

rmSync(vendor, { recursive: true, force: true });
mkdirSync(vendor, { recursive: true });
cpSync(shim, join(vendor, "shim"), { recursive: true });

for (const wasm of ["propagon.core.wasm", "propagon.core2.wasm"]) {
  cpSync(join(dist, wasm), join(vendor, wasm));
}

const glue = readFileSync(join(dist, "propagon.js"), "utf8").replace(
  /(['"])@bytecodealliance\/preview2-shim\/([a-z]+)\1/g,
  "$1./shim/$2.js$1",
);

if (glue.includes("@bytecodealliance/preview2-shim")) {
  console.error("an import of the preview2 shim was not rewritten.");
  process.exit(1);
}

writeFileSync(join(vendor, "propagon.js"), glue);
console.log(`assembled ${vendor}`);

const serve = process.argv.indexOf("--serve");

if (serve !== -1) {
  const types = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".wasm": "application/wasm",
  };

  const server = createServer((request, response) => {
    const path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
    const file = normalize(join(demo, path === "/" ? "index.html" : path));

    // Refuse anything that resolves outside demo/.
    if (!file.startsWith(demo) || !existsSync(file)) {
      response.writeHead(404).end("not found");
      return;
    }

    response.writeHead(200, {
      "content-type": types[extname(file)] ?? "application/octet-stream",
    });
    response.end(readFileSync(file));
  });

  // Port 0 asks the OS for a free one when none is given.
  server.listen(Number(process.argv[serve + 1] ?? 0), "127.0.0.1", () => {
    console.log(`demo at http://127.0.0.1:${server.address().port}/`);
  });
}

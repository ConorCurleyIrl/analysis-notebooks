// Copy DuckDB-WASM's engine and workers into public/duckdb, so the site serves them itself (no CDN at run time).
// Runs before `next dev` and `next build`; public/duckdb is git-ignored.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const dist = path.dirname(require.resolve("@duckdb/duckdb-wasm/dist/duckdb-mvp.wasm"));
const out = path.join(process.cwd(), "public", "duckdb");
fs.mkdirSync(out, { recursive: true });
for (const f of ["duckdb-mvp.wasm", "duckdb-eh.wasm", "duckdb-browser-mvp.worker.js", "duckdb-browser-eh.worker.js"]) {
  fs.copyFileSync(path.join(dist, f), path.join(out, f));
}
console.log(`DuckDB-WASM copied to ${path.relative(process.cwd(), out)}`);

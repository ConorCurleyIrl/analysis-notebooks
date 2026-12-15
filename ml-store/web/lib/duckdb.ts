"use client";
// DuckDB-WASM: the query engine for the practitioner lab, running in a Web Worker in the browser.
// Loaded on first use only, so pages that never query (the executive view) never download it. Every parquet file
// in data/manifest.json (written by ../export_data.py) is registered under the name SQL uses, and read over HTTP
// range requests: DuckDB fetches the footer, then only the columns and row groups a query touches.
import type { AsyncDuckDBConnection } from "@duckdb/duckdb-wasm";
import manifest from "@/data/manifest.json";

export type Row = Record<string, unknown>;
export type Result<T = Row> = { rows: T[]; ms: number };

let ready: Promise<{ conn: AsyncDuckDBConnection; version: string }> | null = null;

async function boot() {
  const duckdb = await import("@duckdb/duckdb-wasm");
  const base = window.location.origin;
  const bundle = await duckdb.selectBundle({
    mvp: { mainModule: `${base}/duckdb/duckdb-mvp.wasm`, mainWorker: `${base}/duckdb/duckdb-browser-mvp.worker.js` },
    eh: { mainModule: `${base}/duckdb/duckdb-eh.wasm`, mainWorker: `${base}/duckdb/duckdb-browser-eh.worker.js` },
  });
  const db = new duckdb.AsyncDuckDB(new duckdb.VoidLogger(), new Worker(bundle.mainWorker!));
  await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
  await Promise.all(
    manifest.files.map((f) => db.registerFileURL(f.name, `${base}${f.url}`, duckdb.DuckDBDataProtocol.HTTP, false)),
  );
  return { conn: await db.connect(), version: await db.getVersion() };
}

/** Start the engine (once). Safe to call early, e.g. on hover, to hide the download. */
export const warmUp = () => (ready ??= boot());

/** Arrow values to plain JS: BIGINT and HUGEINT come back as bigint, dates as numbers. */
function plain(v: unknown): unknown {
  if (typeof v === "bigint") return Number(v);
  if (v && typeof v === "object" && "toJSON" in v && !Array.isArray(v)) return plain((v as { toJSON(): unknown }).toJSON());
  if (Array.isArray(v)) return v.map(plain);
  return v;
}

/** Run SQL and return rows as plain objects, with the time DuckDB took. */
export async function query<T = Row>(sql: string): Promise<Result<T>> {
  const { conn } = await warmUp();
  const t0 = performance.now();
  const table = await conn.query(sql);
  const ms = performance.now() - t0;
  const names = table.schema.fields.map((f) => f.name);
  const rows = table.toArray().map((r) => {
    const o: Row = {};
    for (const n of names) o[n] = plain(r[n]);
    return o as T;
  });
  return { rows, ms };
}

/** Run SQL and return whole columns (one array per column): cheaper than row objects for tens of thousands of rows. */
export async function queryCols(sql: string): Promise<{ cols: Record<string, unknown[]>; n: number; ms: number }> {
  const { conn } = await warmUp();
  const t0 = performance.now();
  const table = await conn.query(sql);
  const ms = performance.now() - t0;
  const cols: Record<string, unknown[]> = {};
  for (const f of table.schema.fields) cols[f.name] = Array.from(table.getChild(f.name)!, plain);
  return { cols, n: table.numRows, ms };
}

export const duckVersion = async () => (await warmUp()).version;

/** Bytes of the parquet files a page queries, for the "how much was downloaded" notes. */
export const fileBytes = (name: string) => manifest.files.find((f) => f.name === name)?.bytes ?? 0;

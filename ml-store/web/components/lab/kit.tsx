"use client";
// Building blocks for the practitioner lab: query status notes, tables, controls and code.
import { useEffect, useState } from "react";
import { warmUp } from "@/lib/duckdb";
import type { QueryState } from "@/lib/useQuery";

export { Kpis } from "@/components/act/kit";

/** Under a chart: what DuckDB did, in the browser, and how long it took (as duck_note() in app.py). */
export function DuckNote({ q, source }: { q: QueryState<unknown>; source: string }) {
  if (q.error) return <div className="duck err">Query failed: {q.error}</div>;
  if (q.loading || !q.rows) return <div className="duck">Querying {source} with DuckDB in your browser…</div>;
  return (
    <div className="duck">
      DuckDB in your browser: {q.rows.length.toLocaleString("en-AU")} rows from {source} in {q.ms.toFixed(0)} ms
    </div>
  );
}

/** While the engine and the first file load, hold the chart's space so the page does not jump. */
export const Pending = ({ height = 360, q }: { height?: number; q?: QueryState<unknown> }) => (
  <div className="pending" style={{ height }}>
    {q?.error ? `Query failed: ${q.error}` : <><span className="spinner" /> Loading the query engine and data…</>}
  </div>
);

/** Shows the engine's state once, at the top of the lab. */
export function EngineBadge() {
  const [s, setS] = useState<"loading" | "ready" | "error">("loading");
  const [ms, setMs] = useState(0);
  useEffect(() => {
    const t0 = performance.now();
    warmUp().then(() => { setMs(performance.now() - t0); setS("ready"); }, () => setS("error"));
  }, []);
  return (
    <div className={`engine ${s}`}>
      <span className="engine-dot" />
      {s === "loading" && "Starting DuckDB-WASM: the query engine runs in your browser, no server"}
      {s === "ready" && `DuckDB-WASM ready in ${(ms / 1000).toFixed(1)} s · every chart below is a live SQL query on parquet`}
      {s === "error" && "The query engine could not start in this browser"}
    </div>
  );
}

type Col<T> = { key: keyof T & string; label?: string; fmt?: (v: never, row: T) => React.ReactNode; num?: boolean };

export function DataTable<T extends Record<string, unknown>>({ rows, cols, max }: { rows: T[]; cols?: Col<T>[]; max?: number }) {
  const cs: Col<T>[] = cols ?? Object.keys(rows[0] ?? {}).map((k) => ({ key: k, num: typeof rows[0][k] === "number" }));
  return (
    <div className="scroll tablebox" style={max ? { maxHeight: max } : undefined}>
      <table className="ptable dense">
        <thead><tr>{cs.map((c) => <th key={c.key} className={c.num ? "num" : ""}>{c.label ?? c.key}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {cs.map((c) => (
                <td key={c.key} className={c.num ? "num" : ""}>
                  {c.fmt ? c.fmt(r[c.key] as never, r) : show(r[c.key])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const show = (v: unknown) =>
  v === null || v === undefined ? "–"
    : typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString("en-AU") : v.toLocaleString("en-AU", { maximumFractionDigits: 3 }))
    : typeof v === "boolean" ? (v ? "true" : "false") : String(v);

/** A slider over a fixed set of values (the grid the model was scored on), showing the value, not its index. */
export function SnapSlider({ label, values, value, onChange, unit = "" }: {
  label: string; values: number[]; value: number; onChange: (v: number) => void; unit?: string;
}) {
  const i = Math.max(0, values.indexOf(value));
  return (
    <label className="slider">
      <span className="slider-label">{label}</span>
      <span className="slider-row">
        <input type="range" min={0} max={values.length - 1} step={1} value={i}
          onChange={(e) => onChange(values[Number(e.target.value)])} />
        <span className="valbox">{value}{unit}</span>
      </span>
    </label>
  );
}

export function Select<V extends string | number>({ label, options, value, onChange }: {
  label: string; options: [V, string][]; value: V; onChange: (v: V) => void;
}) {
  return (
    <label className="slider">
      <span className="slider-label">{label}</span>
      <select className="select" value={String(value)}
        onChange={(e) => onChange(options.find(([v]) => String(v) === e.target.value)![0])}>
        {options.map(([v, l]) => <option key={String(v)} value={String(v)}>{l}</option>)}
      </select>
    </label>
  );
}

export const Toggle = ({ label, on, onChange }: { label: string; on: boolean; onChange: (v: boolean) => void }) => (
  <label className="toggle">
    <input type="checkbox" checked={on} onChange={(e) => onChange(e.target.checked)} />
    <span className="toggle-track"><span className="toggle-thumb" /></span>
    {label}
  </label>
);

export const Code = ({ code }: { code: string }) => <pre className="code"><code>{code}</code></pre>;

/** The scikit-learn tools behind a case, linked to their docs (as chips() in app.py). */
export const Chips = ({ tools }: { tools: string[][] }) => (
  <div className="chips">
    {tools.map(([path, name]) => (
      <a key={path} className="chip" target="_blank" rel="noreferrer"
        href={`https://scikit-learn.org/stable/modules/generated/${path}.html`}>{name}</a>
    ))}
  </div>
);

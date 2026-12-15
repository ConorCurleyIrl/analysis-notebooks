"use client";
// useQuery: run SQL in DuckDB-WASM and re-run it when the SQL text changes. Results are cached by SQL text, so
// moving back to a step, or a control back to an earlier value, is instant.
import { useEffect, useState } from "react";
import { query, type Result, type Row } from "@/lib/duckdb";

const cache = new Map<string, Promise<Result>>();

export function runCached<T = Row>(sql: string): Promise<Result<T>> {
  let p = cache.get(sql);
  if (!p) {
    p = query(sql);
    p.catch(() => cache.delete(sql)); // let a failed query be retried
    cache.set(sql, p);
  }
  return p as Promise<Result<T>>;
}

export type QueryState<T> = { rows: T[] | null; ms: number; loading: boolean; error: string | null };

export function useQuery<T = Row>(sql: string | null): QueryState<T> {
  const [s, setS] = useState<QueryState<T>>({ rows: null, ms: 0, loading: !!sql, error: null });
  useEffect(() => {
    if (!sql) return;
    let live = true;
    setS((p) => ({ ...p, loading: true, error: null }));
    runCached<T>(sql).then(
      (r) => live && setS({ rows: r.rows, ms: r.ms, loading: false, error: null }),
      (e) => live && setS({ rows: null, ms: 0, loading: false, error: String(e?.message ?? e) }),
    );
    return () => {
      live = false;
    };
  }, [sql]);
  return s;
}

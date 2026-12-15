// Population stability index, as psi() in app.py: how far a column's distribution has moved from training.
// Numeric columns with more than `bins` distinct values use decile edges of the reference (numpy's linear
// quantiles, open-ended at both ends, right-closed bins as pd.cut); anything else is compared as categories,
// keeping the reference's `top` most common values and pooling the rest as "other".

const quantile = (sorted: number[], q: number) => {
  const h = (sorted.length - 1) * q, lo = Math.floor(h), hi = Math.ceil(h);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (h - lo);
};

function shares<K>(keys: K[], domain: K[]): number[] {
  const counts = new Map<K, number>(domain.map((k) => [k, 0]));
  for (const k of keys) counts.set(k, (counts.get(k) ?? 0) + 1);
  return domain.map((k) => (counts.get(k) ?? 0) / keys.length);
}

function score(p: number[], q: number[]) {
  let s = 0;
  for (let i = 0; i < p.length; i++) {
    const a = Math.max(p[i], 1e-4), b = Math.max(q[i], 1e-4);
    s += (b - a) * Math.log(b / a);
  }
  return s;
}

export function psi(ref: unknown[], cur: unknown[], bins = 10, top = 20): number {
  const numeric = ref.every((v) => typeof v === "number" || v === null);
  const refN = ref.filter((v) => v !== null);
  if (!numeric || new Set(refN).size <= bins) {
    const str = (v: unknown) => String(v);
    const counts = new Map<string, number>();
    for (const v of ref) counts.set(str(v), (counts.get(str(v)) ?? 0) + 1);
    const common = new Set([...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, top).map(([k]) => k));
    const fold = (xs: unknown[]) => xs.map((v) => (common.has(str(v)) ? str(v) : "other"));
    const r = fold(ref), c = fold(cur);
    const domain = [...new Set([...r, ...c])];
    return score(shares(r, domain), shares(c, domain));
  }
  const sorted = (refN as number[]).slice().sort((a, b) => a - b);
  const edges = [...new Set(Array.from({ length: bins + 1 }, (_, i) => quantile(sorted, i / bins)))];
  edges[0] = -Infinity;
  edges[edges.length - 1] = Infinity;
  const bin = (v: number) => { let i = 1; while (v > edges[i]) i++; return i - 1; }; // (a, b] as pd.cut
  const domain = Array.from({ length: edges.length - 1 }, (_, i) => i);
  const r = (refN as number[]).map(bin), c = (cur.filter((v) => v !== null) as number[]).map(bin);
  return score(shares(r, domain), shares(c, domain));
}

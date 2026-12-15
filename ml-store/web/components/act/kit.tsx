"use client";
// Shared pieces for the Act steps: stat tiles and a slider. Chart colours and builders are in charts/theme.ts.

export type Control = { min: number; max: number; step: number; value: number };

export function Kpis({ items }: { items: [string, string, string][] }) {
  return (
    <div className="kpis kpis4">
      {items.map(([label, value, sub]) => (
        <div className="kpi" key={label}>
          <div className="kpi-label">{label}</div>
          <div className="kpi-value">{value}</div>
          <div className="kpi-sub">{sub}</div>
        </div>
      ))}
    </div>
  );
}

export function Slider({ label, c, value, onChange, unit = "" }: {
  label: string; c: Control; value: number; onChange: (v: number) => void; unit?: string;
}) {
  return (
    <label className="slider">
      <span className="slider-label">{label}</span>
      <span className="slider-row">
        <input type="range" min={c.min} max={c.max} step={c.step} value={value}
          onChange={(e) => onChange(Number(e.target.value))} />
        <span className="valbox">{value}{unit}</span>
      </span>
    </label>
  );
}

/** Index of the largest value. */
export const argmax = (xs: number[]) => xs.reduce((b, x, i) => (x > xs[b] ? i : b), 0);

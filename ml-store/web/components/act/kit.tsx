"use client";
// Shared pieces for the Act steps: stat tiles, a slider, and the chart look of the app (style() in app.py).

export const C = {
  model: "#3a7bd5", // the model being shown
  alt: "#9a5cd6",
  good: "#3fb44f",
  bad: "#e8483c",
  grey: "#9aa08c", // baselines and context
  ink: "#2f3527",
  cone: "#f54e00", // "the pick"
  reed: "#e2e4cc",
  outline: "#3a4030",
  text: "#6d7460",
};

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

// Recharts props for a recessive grid, axes and tooltip
export const axis = { tick: { fill: C.text, fontSize: 12 }, stroke: C.outline, tickLine: false };
export const grid = { stroke: C.reed, vertical: false };
export const tooltip = {
  contentStyle: { background: "white", border: `2px solid ${C.outline}`, borderRadius: 8, fontSize: 13 },
  labelStyle: { color: C.ink, fontWeight: 600 },
};
// Legend in series order, its text in ink (the coloured mark beside it carries identity)
export const legend = {
  wrapperStyle: { fontSize: 13 },
  itemSorter: null,
  formatter: (v: string) => <span style={{ color: C.ink }}>{v}</span>,
};

/** Index of the largest value. */
export const argmax = (xs: number[]) => xs.reduce((b, x, i) => (x > xs[b] ? i : b), 0);

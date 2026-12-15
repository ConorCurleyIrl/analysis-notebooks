// The app's chart colours (MODEL, GOOD, BAD, GREY, INK... in app.py) and small option builders shared by every chart.
import { aud, pct } from "@/lib/format";

export const T = {
  model: "#3a7bd5", // the model being shown
  modelSoft: "#a9c6ee",
  alt: "#9a5cd6",
  good: "#3fb44f",
  bad: "#e8483c",
  warn: "#f08a2c",
  grey: "#9aa08c", // baselines and context
  ink: "#2f3527",
  cone: "#f54e00", // "the pick"
  reed: "#e2e4cc",
  outline: "#3a4030",
  text: "#6d7460",
};

/** Plot margins that leave room for axis titles and a legend underneath. */
export const grid = (o: { left?: number; bottom?: number; legend?: boolean } = {}) => ({
  left: o.left ?? 64, right: 24, top: 28, bottom: (o.bottom ?? 48) + (o.legend === false ? 0 : 28), containLabel: false,
});
export const legendBottom = { bottom: 0, left: "center" };

export const fmtPct = (d = 0) => (v: number) => pct(v, d);
export const fmtPts = (v: number) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)} pts`;
export const fmtAud = (v: number) => aud(v);
export const fmtInt = (v: number) => Math.round(v).toLocaleString("en-AU");

/** "The pick": a cone-orange dot with an outline and a label, as marker() in app.py. */
export const pick = (x: number, y: number, label: string) => ({
  type: "scatter", name: label, data: [[x, y]], symbolSize: 15, z: 10,
  itemStyle: { color: T.cone, borderColor: T.outline, borderWidth: 2 },
  label: { show: true, formatter: label, position: "top", color: T.ink, fontWeight: 600, distance: 10 },
  tooltip: { show: false },
});

/** A flat reference line, e.g. y = 0 or PSI = 0.25. */
export const refLine = (axis: "x" | "y", v: number, label = "", dashed = true) => ({
  silent: true, symbol: "none",
  lineStyle: { color: T.grey, type: dashed ? "dashed" : "solid", width: 1.5 },
  label: { show: !!label, formatter: label, color: T.text },
  data: [{ [axis === "x" ? "xAxis" : "yAxis"]: v }],
});

// A bridge (waterfall), as bridge_figure() in app.py: a start total, signed steps, an end total. Drawn as two
// stacked bars, an invisible base and the visible step, so it needs no special chart type.
import type { Option } from "./EChart";
import { T } from "./theme";

const short = (v: number) =>
  Math.abs(v) >= 1e6 ? `${(v / 1e6).toFixed(2)}m` : `${v >= 0 ? "+" : "−"}${Math.round(Math.abs(v) / 1e3).toLocaleString("en-AU")}k`;

export function waterfall(steps: { name: string; value: number }[], end: string, o: { zoom?: boolean; yName?: string } = {}): Option {
  let cum = 0;
  const cums: number[] = [];
  const rows = steps.map((s, i) => {
    const before = cum;
    cum = i === 0 ? s.value : cum + s.value;
    cums.push(cum);
    return i === 0
      ? { name: s.name, base: 0, size: s.value, delta: s.value, color: T.model }
      : { name: s.name, base: Math.min(before, cum), size: Math.abs(s.value), delta: s.value, color: s.value >= 0 ? T.good : T.bad };
  });
  rows.push({ name: end, base: 0, size: cum, delta: cum, color: T.model });
  // A variance bridge: the steps are small against the total, so the axis does not start at zero
  const lo = Math.min(...cums) * 0.985, hi = Math.max(...cums) * 1.008;
  return {
    grid: { left: 64, right: 16, top: 30, bottom: 64 },
    tooltip: {
      trigger: "axis", axisPointer: { type: "shadow" },
      formatter: (p: { dataIndex: number }[]) => {
        const r = rows[p[0].dataIndex];
        const total = p[0].dataIndex === 0 || p[0].dataIndex === rows.length - 1;
        return `<b>${r.name}</b><br/>${total ? Math.round(r.delta).toLocaleString("en-AU") : short(r.delta)} bookings`;
      },
    },
    xAxis: { type: "category", data: rows.map((r) => r.name),
      axisLabel: { interval: 0, width: rows.length > 8 ? 58 : 84, overflow: "break", fontSize: rows.length > 8 ? 10.5 : 11, lineHeight: 13 } },
    yAxis: { type: "value", name: o.yName ?? "Flight bookings", nameGap: 48, scale: !!o.zoom,
      ...(o.zoom ? { min: lo, max: hi } : {}),
      axisLabel: { formatter: (v: number) => `${(v / 1e6).toFixed(o.zoom ? 2 : 1)}m` } },
    series: [
      { type: "bar", stack: "w", data: rows.map((r) => r.base), itemStyle: { color: "transparent" }, silent: true,
        emphasis: { disabled: true } },
      { type: "bar", stack: "w", barCategoryGap: "22%",
        data: rows.map((r) => ({ value: r.size, itemStyle: { color: r.color, borderRadius: [4, 4, 0, 0] } })),
        label: { show: true, position: "top", color: T.ink, fontSize: 12,
          formatter: (p: { dataIndex: number }) => short(rows[p.dataIndex].delta) } },
    ],
  };
}

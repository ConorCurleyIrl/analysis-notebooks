"use client";
// One ECharts canvas, themed as the app (style() in app.py): recessive grid, ink text, Inter, Pixelify for titles.
// Options are merged on update, so a control change animates the chart from its old state to the new one.
import { BarChart, HeatmapChart, LineChart, ScatterChart } from "echarts/charts";
import {
  DataZoomComponent, GridComponent, LegendComponent, MarkAreaComponent, MarkLineComponent, MarkPointComponent,
  TooltipComponent, VisualMapComponent,
} from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useEffect, useRef } from "react";
import { T } from "./theme";

echarts.use([
  BarChart, LineChart, ScatterChart, HeatmapChart, GridComponent, TooltipComponent, LegendComponent, MarkLineComponent,
  MarkPointComponent, MarkAreaComponent, DataZoomComponent, VisualMapComponent, CanvasRenderer,
]);

let themed = false;
function registerTheme() {
  if (themed) return;
  themed = true;
  // Canvas needs a real font family, not a CSS variable: read the one next/font gave the page
  const font = getComputedStyle(document.body).fontFamily || "Inter, system-ui, sans-serif";
  const axis = {
    axisLine: { lineStyle: { color: T.outline } }, axisTick: { show: false },
    axisLabel: { color: T.text, fontSize: 12 }, splitLine: { lineStyle: { color: T.reed } },
    nameTextStyle: { color: T.text, fontSize: 12 }, nameLocation: "middle", nameGap: 30,
  };
  echarts.registerTheme("pathsense", {
    color: [T.model, T.ink, T.good, T.alt, T.bad, T.cone],
    backgroundColor: "transparent",
    textStyle: { fontFamily: font, color: T.ink },
    categoryAxis: { ...axis, splitLine: { show: false } },
    valueAxis: { ...axis, axisLine: { show: false } },
    logAxis: { ...axis, axisLine: { show: false } },
    legend: { textStyle: { color: T.ink, fontSize: 13 }, icon: "roundRect", itemWidth: 16, itemHeight: 4 },
    tooltip: {
      backgroundColor: "#fff", borderColor: T.outline, borderWidth: 2, padding: [6, 10],
      textStyle: { color: T.ink, fontSize: 13 }, extraCssText: "border-radius:8px;box-shadow:3px 3px 0 #cdd4bb;",
    },
    line: { symbol: "none", lineStyle: { width: 2.5 }, emphasis: { focus: "series" } },
    bar: { itemStyle: { borderRadius: [3, 3, 0, 0] }, emphasis: { focus: "series" } },
  });
}

export type Option = echarts.EChartsCoreOption;

export default function EChart({ option, height = 400, onReady }: {
  option: Option; height?: number; onReady?: (c: echarts.ECharts) => void;
}) {
  const el = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    registerTheme();
    const c = echarts.init(el.current!, "pathsense", { renderer: "canvas" });
    chart.current = c;
    onReady?.(c);
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(el.current!);
    return () => {
      ro.disconnect();
      c.dispose();
      chart.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    // replaceMerge on series: a series that disappears is removed, the rest animate to their new data
    chart.current?.setOption({ animationDurationUpdate: 450, animationEasingUpdate: "cubicOut", ...option },
      { replaceMerge: ["series"] });
  }, [option]);

  return <div ref={el} style={{ width: "100%", height }} />;
}

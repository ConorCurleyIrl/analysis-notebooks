"use client";
// Incrementality, Act: how much brand-keyword search to keep. brandCase() is brand_case() from models.py, so the
// sliders are live.
import { useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { fmtAud, grid, pick, refLine, T } from "@/components/charts/theme";
import { Card, Finding } from "@/components/ui";
import { aud, pct } from "@/lib/format";
import { type Control, Kpis, Slider } from "./kit";

export type IncrementalityAct = {
  lift: number; lo: number; hi: number; nat_day: number; spend_yr: number; claimed: number;
  controls: { keep: Control; margin: Control };
};

/** A year of cutting brand search to the share kept, at a given incremental effect. */
function brandCase(a: IncrementalityAct, lift: number, keep: number, margin: number) {
  const bookingsYr = a.nat_day * 365;
  const lost = Math.abs(lift) * bookingsYr * (1 - keep);
  const saved = a.spend_yr * (1 - keep);
  return {
    saved, lost, net: saved - lost * margin,
    iroas: (Math.abs(lift) * bookingsYr * margin) / a.spend_yr,
    roasClaimed: (a.claimed * bookingsYr * margin) / a.spend_yr,
  };
}

export default function Incrementality({ a }: { a: IncrementalityAct }) {
  const [keepPct, setKeep] = useState(a.controls.keep.value);
  const [margin, setMargin] = useState(a.controls.margin.value);
  const keep = keepPct / 100;
  const cs = brandCase(a, a.lift, keep, margin);
  const range = [a.lo, a.lift, a.hi].map((x) => brandCase(a, x, keep, margin).net);
  const worst = Math.min(...range), best = Math.max(...range);
  const risk = worst < 0
    ? ` At the pessimistic end of the range the cut would lose ${aud(-worst)}, so cut in two steps and re-read.`
    : " Even at the pessimistic end of the range the cut pays.";
  const start = Math.min(a.lo, -0.001);
  const data = Array.from({ length: 40 }, (_, i) => {
    const x = start + (i * (0 - start)) / 39;
    return [-x, Math.round(brandCase(a, x, keep, margin).net)];
  });

  const option: Option = {
    grid: grid({ left: 78, legend: false }),
    tooltip: {
      trigger: "axis", valueFormatter: (v: number) => fmtAud(v),
      axisPointer: { label: { formatter: (p: { value: number }) => `Brand search adds ${pct(p.value, 1)} of bookings` } },
    },
    xAxis: { type: "value", min: 0, max: -start, name: "Bookings brand search adds", axisLabel: { formatter: (v: number) => pct(v, 1) } },
    yAxis: { type: "value", name: "Net value a year", nameGap: 62, axisLabel: { formatter: (v: number) => aud(v) } },
    series: [
      {
        type: "line", name: "Net a year", data, lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model },
        areaStyle: { color: "rgba(58,123,213,.06)" },
        markArea: { silent: true, itemStyle: { color: "rgba(58,123,213,.12)" }, label: { position: "insideTopLeft", color: T.ink },
          data: [[{ xAxis: -a.hi, name: "95% range" }, { xAxis: -a.lo }]] },
        markLine: refLine("y", 0, "", false),
      },
      pick(-a.lift, Math.round(cs.net), "Estimate"),
    ],
  };

  return (
    <div className="act">
      <Card>
        <div className="controls">
          <Slider label="Brand bidding kept where rivals bid on our name (%)" c={a.controls.keep} value={keepPct} onChange={setKeep} unit="%" />
          <Slider label="Margin per booking (A$)" c={a.controls.margin} value={margin} onChange={setMargin} />
        </div>
      </Card>
      <Finding text={`Each dollar on brand search returns ${cs.iroas.toFixed(2)} in margin, not the ${cs.roasClaimed.toFixed(1)} the platform reports. Keeping ${keepPct}% as cover saves ${aud(cs.saved)} and gives up about ${Math.round(cs.lost).toLocaleString("en-AU")} bookings: ${aud(cs.net)} a year better off.${risk}`} />
      <Kpis items={[
        ["Return per dollar, measured", cs.iroas.toFixed(2), "incremental margin ÷ spend"],
        ["Return per dollar, claimed", cs.roasClaimed.toFixed(1), "last-click margin ÷ spend"],
        ["Spend saved", aud(cs.saved), "a year"],
        ["Net a year", aud(cs.net), `range ${aud(worst)} to ${aud(best)}`],
      ]} />
      <Card title="Net value across the range of the estimate" caption="If the true effect is at the pessimistic end, is the cut still right?">
        <EChart option={option} height={360} />
      </Card>
      <p className="caption">
        Cut in steps: half the reduction first, re-read with the always-on regional hold-out, then the rest. The
        Forecasting case&apos;s paid-search estimate is updated with this result.
      </p>
    </div>
  );
}

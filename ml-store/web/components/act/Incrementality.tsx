"use client";
// Incrementality, Act: how much brand-keyword search to keep. brandCase() is brand_case() from app.py, so the
// sliders are live.
import { useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Finding } from "@/components/ui";
import { aud, pct } from "@/lib/format";
import { axis, C, type Control, grid, Kpis, Slider, tooltip } from "./kit";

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
    return { effect: -x, net: Math.round(brandCase(a, x, keep, margin).net) };
  });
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
        <ResponsiveContainer width="100%" height={340}>
          <LineChart data={data} margin={{ top: 20, right: 16, left: 8, bottom: 8 }}>
            <CartesianGrid {...grid} />
            <XAxis type="number" dataKey="effect" domain={[0, "dataMax"]} {...axis} tickFormatter={(v) => pct(v, 1)}
              label={{ value: "Bookings brand search really adds", position: "insideBottom", offset: -4, fill: C.text, fontSize: 12 }} />
            <YAxis {...axis} tickFormatter={(v) => aud(v)} width={72} />
            <ReferenceArea x1={-a.hi} x2={-a.lo} fill={C.model} fillOpacity={0.12}
              label={{ value: "95% range", position: "insideTopLeft", fill: C.ink, fontSize: 12 }} />
            <ReferenceLine y={0} stroke={C.grey} />
            <Tooltip {...tooltip} labelFormatter={(v) => `Brand search adds ${pct(Number(v), 1)} of bookings`} formatter={(v) => [aud(Number(v)), "Net a year"]} />
            <Line dataKey="net" stroke={C.model} strokeWidth={3} dot={false} isAnimationActive={false} />
            <ReferenceDot x={-a.lift} y={Math.round(cs.net)} r={7} fill={C.cone} stroke={C.outline} strokeWidth={2}
              label={{ value: "Estimate", position: "top", fill: C.ink, fontSize: 12, offset: 10 }} />
          </LineChart>
        </ResponsiveContainer>
      </Card>
      <p className="caption">
        Cut in steps: half the reduction first, re-read with the always-on regional hold-out, then the rest. The
        Forecasting case&apos;s paid-search estimate is updated with this result.
      </p>
    </div>
  );
}

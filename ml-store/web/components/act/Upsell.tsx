"use client";
// Upsell, Act: how many accounts to call, and which. Profit = extra contracts × margin − calls × cost per call,
// computed here from the exported curves (as tab_upsell() in app.py), so the sliders are live.
import { useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Finding } from "@/components/ui";
import { aud, money, pct } from "@/lib/format";
import { argmax, axis, C, type Control, grid, Kpis, legend, Slider, tooltip } from "./kit";

type Curve = { share: number[]; calls: number[]; extra: number[] };
export type UpsellAct = {
  curves: Record<string, Curve>; uplift: string; response: string; n_test: number; n_all: number;
  controls: { margin: Control; call: Control }; campaigns: number;
};

const STYLE: [string, string | undefined][] = [[C.model, undefined], [C.ink, "2 4"], [C.good, "7 5"]];

export default function Upsell({ a }: { a: UpsellAct }) {
  const [margin, setMargin] = useState(a.controls.margin.value);
  const [call, setCall] = useState(a.controls.call.value);
  const names = Object.keys(a.curves);
  const profit = Object.fromEntries(
    names.map((k) => [k, a.curves[k].extra.map((e, i) => e * margin - a.curves[k].calls[i] * call)]),
  );
  const share = a.curves[a.uplift].share;
  const pu = profit[a.uplift], pr = profit[a.response];
  const bu = argmax(pu), br = argmax(pr);
  const scale = a.n_all / a.n_test;
  const data = share.map((s, i) => ({ share: s, ...Object.fromEntries(names.map((k) => [k, Math.round(profit[k][i])])) }));
  return (
    <div className="act">
      <Card>
        <div className="controls">
          <Slider label="Margin per signed contract (A$)" c={a.controls.margin} value={margin} onChange={setMargin} />
          <Slider label="Cost per call (A$)" c={a.controls.call} value={call} onChange={setCall} />
        </div>
      </Card>
      <Finding text={`Call the top ${pct(share[bu])} of accounts, ranked by uplift. Profit is ${aud(pu[bu])}, ${aud(pu[bu] - pr[br])} more than the usual list.`} />
      <Kpis items={[
        ["Best campaign", `Call the top ${pct(share[bu])}`, "ranked by uplift"],
        ["Profit, uplift list", aud(pu[bu]), `${a.n_test.toLocaleString("en-AU")} held-out accounts`],
        ["Profit, response list", aud(pr[br]), `best at the top ${pct(share[br])}`],
        ["Calling everyone", aud(pu[pu.length - 1]), "sleeping dogs included"],
      ]} />
      <Card title="Profit peaks well before calling everyone" caption={`Extra contracts × ${aud(margin)} margin, less ${aud(call)} per call.`}>
        <ResponsiveContainer width="100%" height={380}>
          <LineChart data={data} margin={{ top: 8, right: 16, left: 8, bottom: 8 }}>
            <CartesianGrid {...grid} />
            <XAxis type="number" dataKey="share" domain={[0, 1]} {...axis} tickFormatter={(v) => pct(v)}
              label={{ value: "Share of accounts called", position: "insideBottom", offset: -4, fill: C.text, fontSize: 12 }} />
            <YAxis {...axis} tickFormatter={(v) => aud(v)} width={72} />
            <ReferenceLine y={0} stroke={C.grey} />
            <Tooltip {...tooltip} labelFormatter={(v) => `Call the top ${pct(Number(v))}`} formatter={(v, n) => [aud(Number(v)), n]} />
            <Legend {...legend} verticalAlign="bottom" wrapperStyle={{ ...legend.wrapperStyle, paddingTop: 14 }} />
            {names.map((k, i) => (
              <Line key={k} dataKey={k} stroke={STYLE[i][0]} strokeDasharray={STYLE[i][1]} strokeWidth={2.5} dot={false} isAnimationActive={false} />
            ))}
            <ReferenceDot x={share[bu]} y={Math.round(pu[bu])} r={7} fill={C.cone} stroke={C.outline} strokeWidth={2}
              label={{ value: "Best uplift campaign", position: "top", fill: C.ink, fontSize: 12, offset: 10 }} />
          </LineChart>
        </ResponsiveContainer>
      </Card>
      <p className="caption">
        These figures are the {a.n_test.toLocaleString("en-AU")} test accounts. Scaled to all {a.n_all.toLocaleString("en-AU")} (×
        {scale.toFixed(1)}) at these settings, the uplift list earns {money(pu[bu] * scale)} a campaign against {money(pr[br] * scale)}.
        Value at stake uses A${a.controls.margin.value} a contract, A${a.controls.call.value} a call and {a.campaigns} campaigns a year.
      </p>
    </div>
  );
}

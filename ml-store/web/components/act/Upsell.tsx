"use client";
// Upsell, Act: how many accounts to call, and which. Profit = extra contracts × margin − calls × cost per call,
// computed here from the exported curves (as tab_upsell() in app.py), so the sliders are live.
import { useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { fmtAud, grid, legendBottom, pick, refLine, T } from "@/components/charts/theme";
import { Card, Finding } from "@/components/ui";
import { aud, money, pct } from "@/lib/format";
import { argmax, type Control, Kpis, Slider } from "./kit";

type Curve = { share: number[]; calls: number[]; extra: number[] };
export type UpsellAct = {
  curves: Record<string, Curve>; uplift: string; response: string; n_test: number; n_all: number;
  controls: { margin: Control; call: Control }; campaigns: number;
};

const STYLE: [string, string, number][] = [[T.model, "solid", 3], [T.ink, "dotted", 2.5], [T.good, "dashed", 2.5]];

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

  const option: Option = {
    grid: grid({ left: 78 }),
    legend: { ...legendBottom, data: names },
    tooltip: {
      trigger: "axis", valueFormatter: (v: number) => fmtAud(v),
      axisPointer: { label: { formatter: (p: { value: number }) => `Call the top ${pct(p.value)}` } },
    },
    xAxis: { type: "value", min: 0, max: 1, name: "Share of accounts called", axisLabel: { formatter: (v: number) => pct(v) } },
    yAxis: { type: "value", name: "Profit", nameGap: 62, axisLabel: { formatter: (v: number) => aud(v) } },
    series: [
      ...names.map((k, i) => ({
        type: "line", name: k, data: share.map((s, j) => [s, Math.round(profit[k][j])]),
        lineStyle: { color: STYLE[i][0], type: STYLE[i][1], width: STYLE[i][2] }, itemStyle: { color: STYLE[i][0] },
        ...(i === 0 ? {
          areaStyle: { color: "rgba(58,123,213,.07)" },
          markLine: refLine("y", 0, "", false),
        } : {}),
      })),
      pick(share[bu], Math.round(pu[bu]), "Best uplift campaign"),
    ],
  };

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
        <EChart option={option} height={400} />
      </Card>
      <p className="caption">
        These figures are the {a.n_test.toLocaleString("en-AU")} test accounts. Scaled to all {a.n_all.toLocaleString("en-AU")} (×
        {scale.toFixed(1)}) at these settings, the uplift list earns {money(pu[bu] * scale)} a campaign against {money(pr[br] * scale)}.
        Value at stake uses A${a.controls.margin.value} a contract, A${a.controls.call.value} a call and {a.campaigns} campaigns a year.
      </p>
    </div>
  );
}

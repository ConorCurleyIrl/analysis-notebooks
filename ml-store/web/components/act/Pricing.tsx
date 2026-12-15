"use client";
// Pricing, Act: the next regular-price review inside a guardrail. Every guardrail from 2% to 20% is precomputed.
import { useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { legendBottom, T } from "@/components/charts/theme";
import { Card, Finding } from "@/components/ui";
import { aud, money, pct } from "@/lib/format";
import { Kpis, Slider } from "./kit";

type Plan = {
  margin: number; margin_naive: number; up: number; down: number; units: number;
  by_category: { category: string; dml: number; naive: number }[];
  prices: { product: string; category: string; today: number; new: number; change: number }[];
};
export type PricingAct = { default_guard: number; plans: Record<string, Plan> };

const signed = (x: number) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${pct(Math.abs(x), 1)}`;

export default function Pricing({ a }: { a: PricingAct }) {
  const [guard, setGuard] = useState(a.default_guard);
  const p = a.plans[String(guard)];
  const wrong = p.by_category.filter((c) => c.naive < c.dml - 1000).map((c) => c.category.toLowerCase());
  const naive = wrong.length
    ? `Priced on the naive elasticities, ${wrong.join(" and ")} go the wrong way and the review earns ${aud(p.margin_naive)}.`
    : `Naive elasticities earn ${aud(p.margin_naive)} at this guardrail.`;
  const bar = (name: string, key: "dml" | "naive", color: string) => ({
    type: "bar", name, barGap: "8%", itemStyle: { color, borderRadius: [4, 4, 0, 0] },
    data: p.by_category.map((c) => c[key]),
  });
  const option: Option = {
    grid: { left: 72, right: 12, top: 12, bottom: 64 },
    legend: legendBottom,
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => aud(v) },
    xAxis: { type: "category", data: p.by_category.map((c) => c.category) },
    yAxis: { type: "value", axisLabel: { formatter: (v: number) => money(v) } },
    series: [bar("Double ML pricing", "dml", T.model), bar("Naive pricing", "naive", T.grey)],
  };
  const prices = [...p.prices].sort((x, y) => Math.abs(y.change) - Math.abs(x.change));
  return (
    <div className="act">
      <Card>
        <Slider label="Guardrail: the most a regular price may move (%)" c={{ min: 2, max: 20, step: 1, value: guard }}
          value={guard} onChange={setGuard} unit="%" />
      </Card>
      <Finding text={`Raise ${p.up} prices and cut ${p.down}: margin rises ${aud(p.margin)} a year on these 48 products. Staples and dairy can carry more price; premium lines are already priced past their best. ${naive}`} />
      <Kpis items={[
        ["Margin a year", aud(p.margin), "Double ML pricing, judged against the truth"],
        ["On naive elasticities", aud(p.margin_naive), "the same guardrail"],
        ["Prices up / down", `${p.up} / ${p.down}`, `within ±${guard}%`],
        ["Units", signed(p.units), "volume change, the trade the category manager signs off"],
      ]} />
      <div className="grid split">
        <Card title="Margin change by category" caption="A year, judged with the true elasticities.">
          <EChart option={option} height={340} />
        </Card>
        <Card title="The price list for the next review" caption="Largest moves first.">
          <div className="tablebox">
            <table className="ptable">
              <thead>
                <tr><th>Product</th><th>Category</th><th className="num">Today</th><th className="num">New</th><th className="num">Change</th></tr>
              </thead>
              <tbody>
                {prices.map((x) => (
                  <tr key={x.product}>
                    <td><b>{x.product}</b></td>
                    <td>{x.category}</td>
                    <td className="num">${x.today.toFixed(2)}</td>
                    <td className="num">${x.new.toFixed(2)}</td>
                    <td className="num">{signed(x.change)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
      <p className="caption">
        The guardrail is a business rule, not a model output: shoppers notice big jumps on staples, and price perception
        is an asset. Inelastic lines always gain from a rise inside the guardrail, so the guardrail, not the model, sets
        how far they go.
      </p>
    </div>
  );
}

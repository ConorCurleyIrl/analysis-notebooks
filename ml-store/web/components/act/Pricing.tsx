"use client";
// Pricing, Act: the next regular-price review inside a guardrail. Every guardrail from 2% to 20% is precomputed.
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Finding } from "@/components/ui";
import { aud, pct } from "@/lib/format";
import { axis, C, grid, Kpis, legend, Slider, tooltip } from "./kit";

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
          <ResponsiveContainer width="100%" height={340}>
            <BarChart data={p.by_category} margin={{ top: 8, right: 8, left: 8, bottom: 4 }} barGap={2}>
              <CartesianGrid {...grid} />
              <XAxis dataKey="category" {...axis} />
              <YAxis {...axis} tickFormatter={(v) => aud(v)} width={70} />
              <Tooltip {...tooltip} formatter={(v, n) => [aud(Number(v)), n]} cursor={{ fill: C.reed, opacity: 0.5 }} />
              <Legend {...legend} />
              <Bar dataKey="dml" name="Double ML pricing" fill={C.model} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="naive" name="Naive pricing" fill={C.grey} radius={[4, 4, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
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

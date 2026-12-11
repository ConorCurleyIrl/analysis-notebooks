"use client";
// Forecasting, Act: the FY27 plan and five alternatives. The scenarios need the trained models, so they are
// precomputed as presets; the practitioner lab has the full set of sliders.
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Finding, Rows } from "@/components/ui";
import { aud, pct } from "@/lib/format";
import { axis, C, grid, Kpis, tooltip } from "./kit";

type Args = { search: number; brand: number; discount: number; fare: number; routes: boolean; init: boolean; init_size: number };
type Preset = {
  name: string; args: Args; bookings: number; margin: number; spend: number; contribution: number;
  bridge: { step: string; bookings: number }[];
};
export type ForecastingAct = {
  plan: { bookings: number; contribution: number };
  optimised: { search: number; brand: number; discount: number; gain: number };
  presets: Preset[];
  handoffs: {
    peak_month: string; peak_agent_hours: number; quiet_agent_hours: number; bookings_per_fare_point: number;
    margin_total: number; best_search_months: string[];
    targets: { paid_search: number; discounts: number; brand: number };
  };
};

const sgn = (x: number, unit = "%") => `${x >= 0 ? "+" : "−"}${Math.abs(Math.round(x))}${unit}`;
const thousands = (x: number) => `${x >= 0 ? "+" : "−"}${Math.round(Math.abs(x) / 1e3).toLocaleString("en-AU")}k`;
const n = (x: number) => Math.round(x).toLocaleString("en-AU");

function describe(a: Args) {
  return [
    `Paid search ${sgn(a.search)}`, `brand ${sgn(a.brand)}`, `discounts ${sgn(a.discount)}`,
    `airfares ${sgn(a.fare, " pts")}`, `route changes ${a.routes ? "on" : "off"}`,
    a.init ? `fare alerts on (${a.init_size}% uplift)` : "fare alerts off",
  ].join(", ");
}

/** A waterfall from stacked bars: an invisible base, then the step. */
function bridgeRows(bridge: Preset["bridge"]) {
  let cum = 0;
  const rows = bridge.map((b, i) => {
    if (i === 0) {
      cum = b.bookings;
      return { step: "Base (Q1)", base: 0, size: b.bookings, delta: b.bookings, kind: "total" };
    }
    const before = cum;
    cum += b.bookings;
    return { step: b.step, base: Math.min(before, cum), size: Math.abs(b.bookings), delta: b.bookings, kind: b.bookings >= 0 ? "up" : "down" };
  });
  return [...rows, { step: "FY27 forecast", base: 0, size: cum, delta: cum, kind: "total" }];
}
const FILL: Record<string, string> = { total: C.model, up: C.good, down: C.bad };

export default function Forecasting({ a }: { a: ForecastingAct }) {
  const [i, setI] = useState(0);
  const p = a.presets[i], o = a.optimised, h = a.handoffs;
  const rows = bridgeRows(p.bridge);
  return (
    <div className="act">
      <div className="seg" role="tablist" aria-label="Scenario">
        {a.presets.map((x, k) => (
          <button key={x.name} role="tab" aria-selected={k === i} onClick={() => setI(k)}>{x.name}</button>
        ))}
      </div>
      <p className="preset-args">{describe(p.args)}.</p>
      <Finding text={`This plan: ${(p.bookings / 1e6).toFixed(2)}m bookings and ${aud(p.contribution)} contribution after marketing. The base, before any lever, is ${(p.bridge[0].bookings / 1e6).toFixed(2)}m. Moving the same budget to paid search ${sgn(o.search)}, brand ${sgn(o.brand)} and discounts ${sgn(o.discount)} would add about ${aud(o.gain)}.`} />
      <Kpis items={[
        ["FY27 bookings", `${(p.bookings / 1e6).toFixed(2)}m`, `${p.bookings >= a.plan.bookings ? "+" : "−"}${pct(Math.abs(p.bookings / a.plan.bookings - 1), 1)} on the plan`],
        ["Margin", aud(p.margin), "flights and attachments"],
        ["Marketing and discounts", aud(p.spend), "this scenario"],
        ["Contribution after marketing", aud(p.contribution), `${p.contribution > a.plan.contribution ? "+" : ""}${aud(p.contribution - a.plan.contribution)} against the plan`],
      ]} />
      <div className="grid split">
        <Card title="From base to forecast: what each driver adds"
          caption="FY27 flight bookings. Price pressure is against FY26 fares; route changes against FY26 capacity; new initiatives are an A/B-test assumption, not model output.">
          <ResponsiveContainer width="100%" height={400}>
            <BarChart data={rows} margin={{ top: 22, right: 8, left: 8, bottom: 8 }} barCategoryGap="18%">
              <CartesianGrid {...grid} />
              <XAxis dataKey="step" {...axis} interval={0} height={56} tick={{ ...axis.tick, fontSize: 11, width: 80 }} />
              <YAxis {...axis} tickFormatter={(v) => `${(v / 1e6).toFixed(1)}m`} width={48} />
              <Tooltip {...tooltip} cursor={{ fill: C.reed, opacity: 0.5 }}
                formatter={(_v, _n, item) => {
                  const r = item.payload as (typeof rows)[number];
                  return [r.kind === "total" ? `${n(r.delta)} bookings` : `${thousands(r.delta)} bookings`, ""];
                }} />
              <Bar dataKey="base" stackId="w" fill="transparent" isAnimationActive={false} />
              <Bar dataKey="size" stackId="w" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                {rows.map((r) => <Cell key={r.step} fill={FILL[r.kind]} />)}
                <LabelList dataKey="delta" position="top" fill={C.ink} fontSize={12}
                  formatter={(v) => (Math.abs(Number(v)) >= 1e6 ? `${(Number(v) / 1e6).toFixed(2)}m` : thousands(Number(v)))} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
        <Card title="The budget split that earns most" caption="Same total marketing and discount spend, reallocated; contribution after marketing.">
          <Rows items={[["Paid search", sgn(o.search)], ["Brand", sgn(o.brand)], ["Discounts", sgn(o.discount)]]} />
          <p className="problem" style={{ fontSize: 14 }}>
            Contribution rises by <b>{aud(o.gain)}</b> a year. Each lever moves at most 50%: beyond what history has seen,
            the estimates are guesses. Test the shift in a few regions before moving the whole budget.
          </p>
        </Card>
      </div>
      <Card title="What the plan hands to other teams" caption="The forecast is an input to these decisions. Figures for the FY27 plan.">
        <Rows items={[
          ["Rostering", `Contact centre: ${n(h.peak_agent_hours)} agent hours in ${h.peak_month}, the peak month, against ${n(h.quiet_agent_hours)} in the quietest.`],
          ["Pricing", `One index point higher on airfares costs about ${n(h.bookings_per_fare_point / 1e3)}k bookings a year: the sensitivity pricing decisions start from.`],
          ["Budgets", `Monthly bookings, attachment and margin targets for Finance: ${aud(h.margin_total)} margin for the year.`],
          ["Marketing calendar", `Paid search earns most per dollar in ${h.best_search_months.join(", ")}: weight the always-on budget there.`],
          ["Market changes", "Re-run monthly with actual fares, routes and spend; the bridge shows which driver moved."],
          ["Targets by lever", `Paid search should add ${n(h.targets.paid_search / 1e3)}k bookings, discounts ${n(h.targets.discounts / 1e3)}k and brand ${n(h.targets.brand / 1e3)}k: the expectations each team is measured against.`],
        ]} />
      </Card>
    </div>
  );
}

"use client";
// Trips, Act: which quote to show the rider. Three quoting rules on the February test trips.
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Finding } from "@/components/ui";
import { pct } from "@/lib/format";
import { axis, C, grid, Kpis, tooltip } from "./kit";

export type TripsAct = {
  n_test: number; late_min: number; trips_a_year: number;
  rules: { rule: string; late: number; over_min: number }[];
};

export default function Trips({ a }: { a: TripsAct }) {
  const [base, p50, p90] = a.rules;
  return (
    <div className="act">
      <Finding text={`Quoting the median leaves ${pct(p50.late)} of riders waiting longer than promised. Quoting the P90 cuts that to ${pct(p90.late)}, but over-quotes by ${p90.over_min.toFixed(1)} minutes on average.`} />
      <Kpis items={[
        ["Quote the median", `${pct(p50.late)} late`, "riders often wait longer than promised"],
        ["Quote the P90", `${pct(p90.late)} late`, `but ${p90.over_min.toFixed(1)} min over-quoted on average`],
        ["January route median", `${pct(base.late)} late`, "the lookup-table quote"],
        ["February trips", a.n_test.toLocaleString("en-AU"), "every one quoted before pickup"],
      ]} />
      <Card title="A safer quote means fewer late rides but longer promises"
        caption="Share of February trips that took longer than quoted. The median is the most accurate quote; the P90 is the one riders can trust. Many apps show a range for this reason.">
        <ResponsiveContainer width="100%" height={340}>
          <BarChart data={a.rules} margin={{ top: 24, right: 8, left: 8, bottom: 4 }}>
            <CartesianGrid {...grid} />
            <XAxis dataKey="rule" {...axis} />
            <YAxis {...axis} tickFormatter={(v) => pct(v)} domain={[0, 0.6]} ticks={[0, 0.2, 0.4, 0.6]} />
            <Tooltip {...tooltip} formatter={(v) => [pct(Number(v), 1), "Late"]} cursor={{ fill: C.reed, opacity: 0.5 }} />
            <Bar dataKey="late" fill={C.bad} radius={[4, 4, 0, 0]} maxBarSize={90} isAnimationActive={false}>
              <LabelList dataKey="late" position="top" formatter={(v) => pct(Number(v))} fill={C.ink} fontSize={13} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </Card>
      <p className="caption">
        These figures are {a.n_test.toLocaleString("en-AU")} February test trips. Value at stake applies the drop in
        rides {a.late_min}+ minutes late to {a.trips_a_year / 1e6} million rides a year.
      </p>
    </div>
  );
}

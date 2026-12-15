"use client";
// Trips, Act: which quote to show the rider. Three quoting rules on the February test trips.
import EChart, { type Option } from "@/components/charts/EChart";
import { fmtPct, T } from "@/components/charts/theme";
import { Card, Finding } from "@/components/ui";
import { pct } from "@/lib/format";
import { Kpis } from "./kit";

export type TripsAct = {
  n_test: number; late_min: number; trips_a_year: number;
  rules: { rule: string; late: number; over_min: number }[];
};

export default function Trips({ a }: { a: TripsAct }) {
  const [base, p50, p90] = a.rules;
  const option: Option = {
    grid: { left: 56, right: 16, top: 28, bottom: 32 },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => `${pct(v, 1)} late` },
    xAxis: { type: "category", data: a.rules.map((r) => r.rule) },
    yAxis: { type: "value", min: 0, max: 0.6, interval: 0.2, axisLabel: { formatter: fmtPct() } },
    series: [{ type: "bar", barMaxWidth: 90, data: a.rules.map((r) => r.late), itemStyle: { color: T.bad, borderRadius: [4, 4, 0, 0] },
      label: { show: true, position: "top", color: T.ink, fontSize: 13, formatter: (p: { value: number }) => pct(p.value) } }],
  };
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
        <EChart option={option} height={340} />
      </Card>
      <p className="caption">
        These figures are {a.n_test.toLocaleString("en-AU")} February test trips. Value at stake applies the drop in
        rides {a.late_min}+ minutes late to {a.trips_a_year / 1e6} million rides a year.
      </p>
    </div>
  );
}

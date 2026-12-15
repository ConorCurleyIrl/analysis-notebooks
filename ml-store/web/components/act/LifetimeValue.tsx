"use client";
// Lifetime value, Act: four groups by lapse risk and three-year value, and what each gets.
import EChart, { type Option } from "@/components/charts/EChart";
import { fmtPct, legendBottom, T } from "@/components/charts/theme";
import { Card, Finding } from "@/components/ui";
import { aud, money, pct } from "@/lib/format";

export type LifetimeValueAct = {
  r_thr: number; v_thr: number; n_test: number; n_all: number; protect_share: number;
  groups: { name: string; action: string; colour: string; members: number; lapsed: number; value: number }[];
  points: { risk: number[]; value: number[]; group: string[] };
};

export default function LifetimeValue({ a }: { a: LifetimeValueAct }) {
  const { risk, value, group } = a.points;
  const line = { color: T.grey, type: "dashed", width: 1.5 };
  const option: Option = {
    grid: { left: 72, right: 20, top: 16, bottom: 80 },
    legend: legendBottom,
    tooltip: { trigger: "item", formatter: (p: { seriesName: string; value: number[] }) => `${p.seriesName}<br/>Lapse risk ${pct(p.value[0], 1)} · value ${aud(p.value[1])}` },
    xAxis: { type: "value", min: 0, max: 0.45, name: "Lapse risk", axisLabel: { formatter: fmtPct() } },
    yAxis: { type: "value", min: -15000, max: 20000, interval: 5000, name: "Expected three-year value", nameGap: 58,
      axisLabel: { formatter: (v: number) => money(v) } },
    series: a.groups.map((g, i) => ({
      type: "scatter", name: g.name, symbolSize: 5, large: true,
      itemStyle: { color: g.colour, opacity: 0.55 }, emphasis: { focus: "series", itemStyle: { opacity: 0.9 } },
      data: risk.flatMap((r, j) => (group[j] === g.name ? [[r, value[j]]] : [])),
      ...(i === 0 ? { markLine: { silent: true, symbol: "none", lineStyle: line, label: { show: false },
        data: [{ xAxis: a.r_thr }, { yAxis: a.v_thr }] } } : {}),
    })),
  };
  return (
    <div className="act">
      <Finding text={`${pct(a.protect_share)} of members are both valuable and likely to leave: the Protect group. They get the retention call; the other groups get cheaper contact or none.`} />
      <div className="grid split">
        <Card title="Four groups, four actions"
          caption={`3,000 held-out members. Lines at twice the portfolio lapse rate and the median value (${aud(a.v_thr)}). Hover a group in the legend to pick it out.`}>
          <EChart option={option} height={430} />
        </Card>
        <Card title="The playbook" caption="Held-out members in each corner, with what actually happened to them.">
          <table className="ptable">
            <thead>
              <tr><th>Group</th><th className="num">Members</th><th className="num">Lapsed</th><th className="num">Avg value</th></tr>
            </thead>
            <tbody>
              {a.groups.map((g) => (
                <tr key={g.name}>
                  <td><b><span className="swatch" style={{ background: g.colour }} />{g.name}</b><br />{g.action}</td>
                  <td className="num">{g.members.toLocaleString("en-AU")}</td>
                  <td className="num">{pct(g.lapsed, 1)}</td>
                  <td className="num">{aud(g.value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="caption">Protect is where a retention budget earns most: members who are both valuable and likely to leave.</p>
        </Card>
      </div>
      <p className="caption">
        The grid and table show {a.n_test.toLocaleString("en-AU")} test members, a quarter of the fund. Value at stake
        scales to all {a.n_all.toLocaleString("en-AU")}.
      </p>
    </div>
  );
}

"use client";
// Lifetime value, Act: four groups by lapse risk and three-year value, and what each gets.
import { CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Finding } from "@/components/ui";
import { aud, money, pct } from "@/lib/format";
import { axis, C, grid, legend, tooltip } from "./kit";

export type LifetimeValueAct = {
  r_thr: number; v_thr: number; n_test: number; n_all: number; protect_share: number;
  groups: { name: string; action: string; colour: string; members: number; lapsed: number; value: number }[];
  points: { risk: number[]; value: number[]; group: string[] };
};

/** Small translucent dots, so 3,000 members stay readable. */
const dot = (fill: string) => (p: { cx?: number; cy?: number }) => <circle cx={p.cx} cy={p.cy} r={2.6} fill={fill} fillOpacity={0.55} />;

export default function LifetimeValue({ a }: { a: LifetimeValueAct }) {
  const { risk, value, group } = a.points;
  const series = a.groups.map((g) => ({
    ...g,
    data: risk.flatMap((r, i) => (group[i] === g.name ? [{ risk: r, value: value[i] }] : [])),
  }));
  return (
    <div className="act">
      <Finding text={`${pct(a.protect_share)} of members are both valuable and likely to leave: the Protect group. They get the retention call; the other groups get cheaper contact or none.`} />
      <div className="grid split">
        <Card title="Four groups, four actions"
          caption={`3,000 held-out members. Lines at twice the portfolio lapse rate and the median value (${aud(a.v_thr)}).`}>
          <ResponsiveContainer width="100%" height={400}>
            <ScatterChart margin={{ top: 8, right: 12, left: 8, bottom: 8 }}>
              <CartesianGrid {...grid} />
              <XAxis type="number" dataKey="risk" name="Lapse risk" domain={[0, 0.45]} allowDataOverflow {...axis}
                tickFormatter={(v) => pct(v)} label={{ value: "Lapse risk", position: "insideBottom", offset: -4, fill: C.text, fontSize: 12 }} />
              <YAxis type="number" dataKey="value" name="Three-year value" domain={[-15000, 20000]} allowDataOverflow {...axis}
                ticks={[-15000, -10000, -5000, 0, 5000, 10000, 15000, 20000]} tickFormatter={(v) => money(v)} width={70} />
              <ReferenceLine x={a.r_thr} stroke={C.grey} strokeDasharray="5 4" />
              <ReferenceLine y={a.v_thr} stroke={C.grey} strokeDasharray="5 4" />
              <Tooltip {...tooltip} formatter={(v, n) => [n === "Lapse risk" ? pct(Number(v), 1) : aud(Number(v)), n]} />
              <Legend {...legend} verticalAlign="bottom" wrapperStyle={{ ...legend.wrapperStyle, paddingTop: 12 }} />
              {series.map((s) => (
                <Scatter key={s.name} name={s.name} data={s.data} fill={s.colour} shape={dot(s.colour)} isAnimationActive={false} />
              ))}
            </ScatterChart>
          </ResponsiveContainer>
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

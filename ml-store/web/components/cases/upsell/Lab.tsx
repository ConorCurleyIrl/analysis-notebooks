"use client";
// Upsell, the practitioner lab: tab_upsell() in app.py, rebuilt on DuckDB-WASM. Every chart is a SQL query on
// parquet, run in the browser: the dataset (raw), every account scored by the trained models (scores) and the
// models scored over a grid of inputs (grid), all written by ../export_data.py.
import { useEffect, useMemo, useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { fmtInt, fmtPct, fmtPts, grid, legendBottom, pick, refLine, T } from "@/components/charts/theme";
import { Slider } from "@/components/act/kit";
import { Card, Finding } from "@/components/ui";
import { DataTable, DuckNote, Kpis, Pending, Select, SnapSlider, Toggle } from "@/components/lab/kit";
import Deploy from "@/components/lab/Deploy";
import c from "@/data/cases/upsell.json";
import { pct } from "@/lib/format";
import { useQuery } from "@/lib/useQuery";

const L = c.lab!;
const RAW = "'parcel_shippers.parquet'", SC = "'model/upsell/scores.parquet'", GR = "'grid/upsell.parquet'";
const n = (x: number) => x.toLocaleString("en-AU");

// --------------------------------------------------------------------------- Data
function Data() {
  const k = useQuery<{ n: number; called: number; rate_c: number; rate_n: number }>(
    `SELECT count(*)::INT AS n, avg(offered::INT) AS called,
            avg(converted_90d::INT) FILTER (WHERE offered) AS rate_c,
            avg(converted_90d::INT) FILTER (WHERE NOT offered) AS rate_n FROM ${RAW}`);
  const sample = useQuery(`SELECT * FROM ${RAW} USING SAMPLE reservoir(8 ROWS) REPEATABLE (4)`);
  const prof = useQuery(
    `SELECT column_name AS "Column", column_type AS "Type", min AS "Min", max AS "Max",
            approx_unique::INT AS "Distinct (approx.)", round(TRY_CAST(avg AS DOUBLE), 3) AS "Mean",
            null_percentage::DOUBLE AS "Null %" FROM (SUMMARIZE SELECT * FROM ${RAW})`);
  const r = k.rows?.[0];
  return (
    <>
      <Finding text={`Half the accounts were called at random, so the effect of a call can be measured: ${fmtPts(L.ate)} of signing on average.`} />
      {r ? (
        <Kpis items={[
          ["Accounts", n(r.n), "small businesses on casual rates"],
          ["Called at random", pct(r.called), "Q4 2025 contract offer"],
          ["Signed when called", pct(r.rate_c, 1), `not called ${pct(r.rate_n, 1)}`],
          ["Average uplift", fmtPts(L.ate), "observed on the test split"],
        ]} />
      ) : <Pending height={96} q={k} />}
      <Card title="A sample of the data" caption="true_uplift exists only because the data is synthetic; it is used to check the model, never to train it.">
        {sample.rows ? <DataTable rows={sample.rows} /> : <Pending height={200} q={sample} />}
        <DuckNote q={sample} source="parcel_shippers.parquet (reservoir sample, seed 4)" />
      </Card>
      <Card title="Every column, profiled" caption="DuckDB's SUMMARIZE: type, range, distinct values, mean and missing share for each column.">
        {prof.rows ? <DataTable rows={prof.rows} /> : <Pending height={300} q={prof} />}
        <DuckNote q={prof} source="parcel_shippers.parquet" />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Explore
const DIMS: Record<string, { label: string; expr: string; order?: string[] }> = {
  size: {
    label: "Parcels per month",
    expr: `CASE WHEN parcels_per_month < 20 THEN '<20' WHEN parcels_per_month < 50 THEN '20–49'
           WHEN parcels_per_month < 150 THEN '50–149' WHEN parcels_per_month < 400 THEN '150–399' ELSE '400+' END`,
    order: ["<20", "20–49", "50–149", "150–399", "400+"],
  },
  tickets: {
    label: "Support tickets, 90 days",
    expr: "CASE WHEN support_tickets_90d >= 3 THEN '3+' ELSE CAST(support_tickets_90d AS VARCHAR) END",
    order: ["0", "1", "2", "3+"],
  },
  industry: { label: "Industry", expr: "industry" },
  platform: { label: "Platform", expr: "platform" },
  integrated: { label: "Integrated with us", expr: "CASE WHEN integrated THEN 'Integrated' ELSE 'Not integrated' END" },
  late: {
    label: "Late deliveries",
    expr: `CASE WHEN late_delivery_rate < 0.02 THEN '<2%' WHEN late_delivery_rate < 0.05 THEN '2–5%'
           WHEN late_delivery_rate < 0.1 THEN '5–10%' ELSE '10%+' END`,
    order: ["<2%", "2–5%", "5–10%", "10%+"],
  },
  express: {
    label: "Express share",
    expr: `CASE WHEN express_share < 0.05 THEN '<5%' WHEN express_share < 0.15 THEN '5–15%'
           WHEN express_share < 0.3 THEN '15–30%' ELSE '30%+' END`,
    order: ["<5%", "5–15%", "15–30%", "30%+"],
  },
  state: { label: "State", expr: "state" },
};

type Band = { band: string; called: number; not_called: number; n: number };

function RateBy({ dim, height = 360 }: { dim: string; height?: number }) {
  const d = DIMS[dim];
  const q = useQuery<Band>(
    `SELECT ${d.expr} AS band, avg(converted_90d::INT) FILTER (WHERE offered) AS called,
            avg(converted_90d::INT) FILTER (WHERE NOT offered) AS not_called, count(*)::INT AS n
     FROM ${RAW} GROUP BY ALL`);
  const rows = useMemo(() => {
    if (!q.rows) return null;
    const o = d.order;
    return [...q.rows].sort((a, b) => (o ? o.indexOf(a.band) - o.indexOf(b.band) : a.band.localeCompare(b.band)));
  }, [q.rows, d.order]);
  const option = useMemo<Option | null>(() => rows && {
    grid: grid({ left: 56 }), legend: legendBottom,
    tooltip: { trigger: "axis", valueFormatter: (v: number) => pct(v, 1) },
    xAxis: { type: "category", data: rows.map((r) => r.band), name: d.label, axisLabel: { interval: 0, hideOverlap: true } },
    yAxis: [{ type: "value", name: "Signed within 90 days", nameGap: 44, axisLabel: { formatter: fmtPct() } },
      { type: "value", name: "Effect of a call", nameGap: 44, axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(0)} pts` }, splitLine: { show: false } }],
    series: [
      { type: "bar", name: "Not called", data: rows.map((r) => r.not_called), itemStyle: { color: T.modelSoft } },
      { type: "bar", name: "Called", data: rows.map((r) => r.called), itemStyle: { color: T.model } },
      { type: "line", name: "Effect of a call", yAxisIndex: 1, symbol: "circle", symbolSize: 9,
        data: rows.map((r) => r.called - r.not_called), lineStyle: { color: T.cone, width: 2.5 },
        itemStyle: { color: T.cone, borderColor: T.outline, borderWidth: 1.5 } },
    ],
  }, [rows, d.label]);
  return (
    <>
      {option ? <EChart option={option} height={height} /> : <Pending height={height} q={q} />}
      <DuckNote q={q} source={`${n(L.n_all)} accounts`} />
    </>
  );
}

function Explore() {
  const [dim, setDim] = useState("industry");
  return (
    <>
      <Finding text="A call helps some accounts and puts others off. Plain signing rates already show it." />
      <div className="grid">
        <Card title="Signing rate by size" caption="The gap between called and not called is widest for mid-sized accounts.">
          <RateBy dim="size" />
        </Card>
        <Card title="Signing rate by support tickets" caption="Accounts with open problems sign less when called.">
          <RateBy dim="tickets" />
        </Card>
      </div>
      <Card title="Slice it yourself" caption="Any column, grouped live by DuckDB in your browser. The orange line is the call's effect: signing rate called minus not called.">
        <div className="controls" style={{ marginBottom: ".4rem" }}>
          <Select label="Group accounts by" value={dim} onChange={setDim}
            options={Object.entries(DIMS).map(([k, v]) => [k, v.label])} />
        </div>
        <RateBy dim={dim} height={380} />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Features
const BAL = ["parcels_per_month", "growth_yoy", "express_share", "integrated", "support_tickets_90d", "late_delivery_rate"];

function Features() {
  const q = useQuery<{ feature: string; not_called: number; called: number; sd: number }>(
    `SELECT feature, avg(v) FILTER (WHERE NOT offered) AS not_called, avg(v) FILTER (WHERE offered) AS called,
            stddev_pop(v) AS sd
     FROM (UNPIVOT (SELECT offered, ${BAL.map((f) => `${f}::DOUBLE AS ${f}`).join(", ")} FROM ${RAW})
           ON COLUMNS(* EXCLUDE (offered)) INTO NAME feature VALUE v)
     GROUP BY feature`);
  const rows = q.rows && BAL.map((f) => q.rows!.find((r) => r.feature === f)!)
    .map((r) => ({ ...r, diff: r.called / r.not_called - 1, smd: (r.called - r.not_called) / r.sd }));
  const option: Option | null = rows && {
    grid: { left: 150, right: 40, top: 10, bottom: 40 },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => v.toFixed(3) },
    xAxis: { type: "value", name: "Standardised difference, called minus not called", min: -0.15, max: 0.15 },
    yAxis: { type: "category", data: rows.map((r) => r.feature), inverse: true },
    series: [{
      type: "bar", data: rows.map((r) => ({ value: r.smd, itemStyle: { color: Math.abs(r.smd) < 0.1 ? T.good : T.bad } })),
      markArea: { silent: true, itemStyle: { color: "rgba(63,180,79,.08)" }, data: [[{ xAxis: -0.1 }, { xAxis: 0.1 }]] },
      markLine: refLine("x", 0, "", false),
    }],
  };
  return (
    <>
      <Finding text="Called and not-called accounts look the same, so the randomisation held: any difference in signing comes from the call." />
      <div className="grid split">
        <Card title="Balance check" caption="Means of key features by arm. Within ±0.1 standard deviations (the green band) the randomisation held.">
          {option ? <EChart option={option} height={260} /> : <Pending height={260} q={q} />}
          {rows && (
            <DataTable rows={rows} cols={[
              { key: "feature", label: "Feature" },
              { key: "not_called", label: "Not called", num: true, fmt: (v: number) => v.toFixed(3) },
              { key: "called", label: "Called", num: true, fmt: (v: number) => v.toFixed(3) },
              { key: "diff", label: "Difference", num: true, fmt: (v: number) => pct(v, 1) },
            ]} />
          )}
          <DuckNote q={q} source={`${n(L.n_all)} accounts`} />
        </Card>
        <Card title="Choices that keep it honest">
          <ul className="list">
            <li><b>Randomised treatment:</b> the call was assigned at random, so the two groups differ only by chance. Without that, uplift cannot be estimated honestly.</li>
            <li><b>Pre-campaign features only:</b> everything is measured before the call.</li>
            <li><b>Held-out accounts:</b> {n(L.n_test)} (30%), stratified by arm and outcome.</li>
            <li><b>No encoding step:</b> industry, state and platform are pandas categories.</li>
          </ul>
        </Card>
      </div>
      <Card title="Feature roles" caption="How each column reaches the models. The treatment flag is a feature only in the S-learner; the T-learner splits on it instead.">
        <DataTable rows={L.roles} cols={[
          { key: "feature", label: "Feature" }, { key: "type", label: "Type" },
          { key: "how", label: "How the models use it" }, { key: "distinct", label: "Distinct values", num: true },
        ]} />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Model
function Model() {
  const get = (k: string) => L.learners.find((l) => l.name === k)!.extra;
  const best = L.learners.filter((l) => !l.name.startsWith("True")).reduce((a, b) => (b.extra > a.extra ? b : a));
  const option: Option = {
    grid: { left: 190, right: 70, top: 10, bottom: 44 },
    tooltip: { trigger: "item", formatter: (p: { name: string; value: number }) => `${p.name}: ${fmtInt(p.value)} extra contracts` },
    xAxis: { type: "value", name: "Extra signings, top 30% called" },
    yAxis: { type: "category", data: L.learners.map((l) => l.name), inverse: true },
    series: [{
      type: "bar", barWidth: "60%",
      data: L.learners.map((l) => ({
        value: l.extra,
        itemStyle: {
          color: l.name === best.name ? T.model : l.name.startsWith("True") ? T.good : l.name === "Random" ? T.grey : T.modelSoft,
          borderColor: l.name === best.name ? T.cone : "transparent", borderWidth: 3, borderRadius: [0, 3, 3, 0],
        },
      })),
      label: { show: true, position: "right", formatter: (p: { value: number }) => fmtInt(p.value), color: T.ink },
    }],
  };
  return (
    <>
      <Finding text={`At a 30% call budget, both uplift designs beat the usual response list: ${fmtInt(get("T-learner (two models)"))} and ${fmtInt(get("S-learner (one model)"))} extra contracts, against ${fmtInt(get("Response model"))}.`} />
      <Kpis items={[
        ["Called model", L.arm_auc.Called.mean.toFixed(3), "ROC AUC, 3-fold CV on called accounts"],
        ["Not-called model", L.arm_auc["Not called"].mean.toFixed(3), "ROC AUC on the other arm"],
        ["T-learner, top 30%", fmtInt(get("T-learner (two models)")), "extra signings on held-out accounts"],
        ["S-learner, top 30%", fmtInt(get("S-learner (one model)")), "same budget, one model"],
      ]} />
      <div className="grid split">
        <Card title="Both uplift designs beat the response list" caption="Extra contracts if the top 30% of held-out accounts were called, ranked by each design. Random calling and the true uplift (known only because the data is synthetic) bracket them.">
          <EChart option={option} height={300} />
        </Card>
        <Card title="The designs">
          <ul className="list">
            <li><b>Response model:</b> chance of signing when called. Finds sure things, not persuadables.</li>
            <li><b>S-learner:</b> one <code>HistGradientBoostingClassifier</code> with the call as a feature; uplift is the score with the flag on minus off.</li>
            <li><b>T-learner:</b> one model per arm (<code>clone</code>), uplift is the difference.</li>
            <li><b>The call:</b> both beat the response list by a similar margin, and here the S-learner edges ahead at 30%. This case keeps the T-learner because each arm model can be validated on its own with <code>cross_validate</code>, which makes it easier to monitor and explain.</li>
          </ul>
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Evaluate
const SCORES: Record<string, [string, string, string | undefined]> = { // column: name, colour, dash
  tl: ["Uplift model (T-learner)", T.model, undefined],
  resp: ["Response model", T.ink, "dotted"],
  truth: ["True uplift (known: synthetic)", T.good, "dashed"],
};
const SEG_COL: Record<string, string> = { Persuadable: T.model, "Sure thing": T.good, "Lost cause": T.grey, "Sleeping dog": T.bad };
const SEG_SQL = `CASE WHEN p1 - p0 < 0 THEN 'Sleeping dog' WHEN p1 - p0 >= 0.05 THEN 'Persuadable'
                      WHEN p0 >= 0.2 THEN 'Sure thing' ELSE 'Lost cause' END`;

/** The held-out accounts, with an optional filter: every Evaluate query starts here. */
const heldOut = (where: string) =>
  `SELECT s.ord, s.p0, s.p1, r.true_uplift, r.offered AS t, r.converted_90d AS y
   FROM ${SC} s JOIN ${RAW} r USING (account_id) WHERE s.split = 'test'${where ? ` AND ${where}` : ""}`;

/** uplift_curve() in app.py, in SQL: rank by each score, then cumulative signing rates called vs not called. */
const curveSql = (where: string) => `
  WITH t AS (SELECT ord, p1 - p0 AS tl, p1 AS resp, true_uplift AS truth, t, y FROM (${heldOut(where)})),
  long AS (UNPIVOT t ON tl, resp, truth INTO NAME model VALUE score),
  ranked AS (SELECT model, t, y, row_number() OVER (PARTITION BY model ORDER BY score DESC, ord) AS i FROM long),
  cum AS (SELECT model, i, sum(t::INT) OVER w AS nt, sum((NOT t)::INT) OVER w AS nc,
                 sum((y AND t)::INT) OVER w AS yt, sum((y AND NOT t)::INT) OVER w AS yc
          FROM ranked WINDOW w AS (PARTITION BY model ORDER BY i ROWS UNBOUNDED PRECEDING)),
  n AS (SELECT count(*) AS N FROM t),
  pts AS (SELECT m.model, g.range AS j, floor(g.range / 100 * n.N)::INT AS k
          FROM (SELECT DISTINCT model FROM long) m, range(0, 101) g, n)
  SELECT p.model, p.j / 100 AS x, p.k AS calls,
         coalesce(CASE WHEN c.nt >= 20 AND c.nc >= 20 THEN (c.yt / c.nt - c.yc / c.nc) * p.k END, 0)::DOUBLE AS extra
  FROM pts p LEFT JOIN cum c ON c.model = p.model AND c.i = p.k ORDER BY p.model, p.j`;

const FILTERS: [string, string][] = [
  ["", "All held-out accounts"],
  ...["Fashion & apparel", "Marketplace seller", "Health & beauty", "Electronics", "Home & garden"].map(
    (i): [string, string] => [`r.industry = '${i}'`, `Industry: ${i}`]),
  ...["Shopify", "eBay", "Amazon", "None (manual)"].map((p): [string, string] => [`r.platform = '${p}'`, `Platform: ${p}`]),
  ["r.parcels_per_month BETWEEN 50 AND 149", "Mid-sized (50–149 parcels)"],
  ["r.integrated", "Integrated with us"],
];

function Evaluate() {
  const [where, setWhere] = useState("");
  const cq = useQuery<{ model: string; x: number; calls: number; extra: number }>(curveSql(where));
  const sq = useQuery<{ seg: string; mean: number; n: number }>(
    `SELECT ${SEG_SQL} AS seg, avg(true_uplift) AS mean, count(*)::INT AS n FROM (${heldOut(where)}) GROUP BY seg`);
  const dq = useQuery<{ grp: number; predicted: number; observed: number }>(
    `WITH g AS (SELECT *, ntile(10) OVER (ORDER BY p1 - p0 DESC, ord) AS grp FROM (${heldOut(where)}))
     SELECT grp::INT AS grp, avg(p1 - p0) AS predicted,
            avg(y::INT) FILTER (WHERE t) - avg(y::INT) FILTER (WHERE NOT t) AS observed
     FROM g GROUP BY grp ORDER BY grp`);

  const curves = useMemo(() => {
    if (!cq.rows) return null;
    const by: Record<string, { x: number[]; extra: number[] }> = {};
    for (const r of cq.rows) (by[r.model] ??= { x: [], extra: [] }, by[r.model].x.push(r.x), by[r.model].extra.push(r.extra));
    return by;
  }, [cq.rows]);
  const segs = sq.rows && L.segments.map((s) => sq.rows!.find((r) => r.seg === s) ?? { seg: s, mean: 0, n: 0 });
  const total = segs?.reduce((a, s) => a + s.n, 0) ?? 0;
  const k30 = 30;

  const curveOpt: Option | null = curves && {
    grid: grid({ left: 64 }), legend: legendBottom,
    tooltip: { trigger: "axis", valueFormatter: (v: number) => fmtInt(v) },
    xAxis: { type: "value", min: 0, max: 1, name: "Share of accounts called", axisLabel: { formatter: fmtPct() } },
    yAxis: { type: "value", name: "Extra contracts signed", nameGap: 48 },
    dataZoom: [{ type: "inside", xAxisIndex: 0 }],
    series: [
      ...Object.entries(SCORES).map(([k, [name, color, dash]]) => ({
        type: "line", name, data: curves[k].x.map((x, i) => [x, curves[k].extra[i]]),
        lineStyle: { color, type: dash ?? "solid", width: k === "tl" ? 3 : 2.5 }, itemStyle: { color },
        ...(k === "tl" ? { areaStyle: { color: "rgba(58,123,213,.08)" }, markLine: refLine("x", 0.3, "30% budget") } : {}),
      })),
      { type: "line", name: "Random", data: [[0, 0], [1, curves.tl.extra[100]]],
        lineStyle: { color: T.grey, type: "dashed" }, itemStyle: { color: T.grey } },
    ],
  };
  const segOpt: Option | null = segs && {
    grid: { left: 56, right: 16, top: 34, bottom: 30 },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => fmtPts(v) },
    xAxis: { type: "category", data: segs.map((s) => s.seg), axisLabel: { interval: 0 } },
    yAxis: { type: "value", name: "Average true uplift", nameGap: 40, axisLabel: { formatter: fmtPct() } },
    series: [{
      type: "bar", barWidth: "55%",
      data: segs.map((s) => ({ value: s.mean, itemStyle: { color: SEG_COL[s.seg] } })),
      label: { show: true, position: "top", color: T.ink, fontSize: 12,
        formatter: (p: { dataIndex: number }) => `${fmtPts(segs[p.dataIndex].mean)}\n${pct(segs[p.dataIndex].n / total)}` },
      markLine: refLine("y", 0, "", false),
    }],
  };
  const decOpt: Option | null = dq.rows && {
    grid: grid({ left: 64 }), legend: legendBottom,
    tooltip: { trigger: "axis", valueFormatter: (v: number) => fmtPts(v) },
    xAxis: { type: "category", data: dq.rows.map((r) => String(r.grp)), name: "Group (1 = highest predicted uplift)" },
    yAxis: { type: "value", name: "Uplift in signing rate", nameGap: 48, axisLabel: { formatter: (v: number) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(0)}%` } },
    series: [
      { type: "bar", name: "Observed uplift", data: dq.rows.map((r) => r.observed), itemStyle: { color: T.modelSoft } },
      { type: "line", name: "Predicted uplift", data: dq.rows.map((r) => r.predicted), symbol: "circle", symbolSize: 8,
        lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model }, markLine: refLine("y", 0, "", false) },
    ],
  };
  const sleepers = segs ? (segs.find((s) => s.seg === "Sleeping dog")!.n / total) : 0;
  return (
    <>
      {curves && segs && (
        <Finding text={`Calling the top 30% by uplift wins ${fmtInt(curves.tl.extra[k30])} extra contracts, against ${fmtInt(curves.resp.extra[k30])} for the usual list. ${pct(sleepers)} of accounts are sleeping dogs: a call makes them less likely to sign.`} />
      )}
      <Card>
        <div className="controls">
          <Select label="Evaluate on" value={where} onChange={setWhere} options={FILTERS} />
          <p className="caption" style={{ alignSelf: "end" }}>
            Every chart on this step re-ranks and re-measures the chosen accounts in SQL. Small groups give noisy curves: that is the point of a hold-out big enough to measure.
          </p>
        </div>
      </Card>
      {curves ? (
        <Kpis items={[
          ["Extra signings, top 30%", fmtInt(curves.tl.extra[k30]), "called by uplift score"],
          ["Response list, top 30%", fmtInt(curves.resp.extra[k30]), "called by chance of signing"],
          ["Calling everyone", fmtInt(curves.tl.extra[100]), `of ${n(total)} held-out accounts`],
          ["Sleeping dogs", pct(sleepers), "predicted to sign less if called"],
        ]} />
      ) : <Pending height={96} q={cq} />}
      <div className="grid split">
        <Card title="Ranking by uplift wins more signings than the response list" caption="Held-out accounts ranked by each score; measured from the randomised split. Scroll on the chart to zoom.">
          {curveOpt ? <EChart option={curveOpt} height={420} /> : <Pending height={420} q={cq} />}
          <DuckNote q={cq} source="the scored held-out accounts (3 rankings, window functions)" />
        </Card>
        <Card title="Do the segments hold up?" caption="Predicted segment against the true uplift from the generator; labels give the share of accounts.">
          {segOpt ? <EChart option={segOpt} height={420} /> : <Pending height={420} q={sq} />}
          <DuckNote q={sq} source="the scored held-out accounts" />
        </Card>
      </div>
      <Card title="Is the predicted uplift the right size?" caption="Held-out accounts in ten groups by predicted uplift: predicted against observed (signing rate called minus not called in the group). Ranking can be right while sizes are off.">
        {decOpt ? <EChart option={decOpt} height={340} /> : <Pending height={340} q={dq} />}
        <DuckNote q={dq} source="the scored held-out accounts (ntile)" />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Predict
const G = L.grid.axes;
const segmentOf = (p0: number, u: number) => (u < 0 ? "Sleeping dog" : u >= 0.05 ? "Persuadable" : p0 >= 0.2 ? "Sure thing" : "Lost cause");
const HEAT_Y: Record<string, [string, number[], string]> = {
  tickets: ["Support tickets, 90 days", G.tickets, ""], late: ["Late deliveries", G.late, "%"],
  express: ["Express share", G.express, "%"], growth: ["Growth on last year", G.growth, "%"],
};

/** Linear interpolation on a log scale between the two grid sizes either side of x. */
function interp(xs: number[], ys: number[], x: number) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) {
    if (x <= xs[i]) {
      const w = (Math.log(x) - Math.log(xs[i - 1])) / (Math.log(xs[i]) - Math.log(xs[i - 1]));
      return ys[i - 1] + w * (ys[i] - ys[i - 1]);
    }
  }
  return ys[ys.length - 1];
}

function Predict() {
  const D = L.grid.defaults;
  const [parcels, setParcels] = useState(D.parcels);
  const [growth, setGrowth] = useState(D.growth);
  const [express, setExpress] = useState(D.express);
  const [late, setLate] = useState(D.late);
  const [tickets, setTickets] = useState(D.tickets);
  const [integrated, setIntegrated] = useState(D.integrated === 1);
  const [industry, setIndustry] = useState(D.industry);
  const [platform, setPlatform] = useState(D.platform);
  const [heatY, setHeatY] = useState("tickets");

  const fixed: Record<string, number> = { industry, platform, integrated: +integrated, tickets, late, express, growth };
  const where = (skip?: string) =>
    Object.entries(fixed).filter(([k]) => k !== skip).map(([k, v]) => `${k} = ${v}`).join(" AND ");
  const q = useQuery<{ parcels: number; p0: number; p1: number }>(
    `SELECT parcels::INT AS parcels, p0 / 10000 AS p0, p1 / 10000 AS p1 FROM ${GR} WHERE ${where()} ORDER BY parcels`);
  const hq = useQuery<{ parcels: number; y: number; u: number }>(
    `SELECT parcels::INT AS parcels, ${heatY}::INT AS y, (p1::INT - p0::INT) / 10000 AS u FROM ${GR} WHERE ${where(heatY)}`);

  // Keep the last answer on screen while the next lookup runs, so controls feel instant
  const [last, setLast] = useState<typeof q.rows>(null);
  useEffect(() => { if (q.rows) setLast(q.rows); }, [q.rows]);
  const rows = q.rows ?? last;

  const xs = rows?.map((r) => r.parcels) ?? [];
  const p0 = rows ? interp(xs, rows.map((r) => r.p0), parcels) : 0;
  const p1 = rows ? interp(xs, rows.map((r) => r.p1), parcels) : 0;

  const option: Option | null = rows && {
    grid: grid({ left: 64 }),
    tooltip: { trigger: "axis", valueFormatter: (v: number) => pct(v, 1) },
    xAxis: { type: "log", logBase: 10, min: 5, max: 800, name: "Parcels per month (log)" },
    yAxis: { type: "value", name: "Probability of signing in 90 days", nameGap: 48, axisLabel: { formatter: fmtPct() } },
    series: [
      { type: "line", name: "_base", stack: "band", stackStrategy: "all", data: rows.map((r) => [r.parcels, Math.min(r.p0, r.p1)]),
        lineStyle: { opacity: 0 }, tooltip: { show: false }, silent: true },
      { type: "line", name: "_gap", stack: "band", stackStrategy: "all", data: rows.map((r) => [r.parcels, Math.abs(r.p1 - r.p0)]),
        lineStyle: { opacity: 0 }, areaStyle: { color: "rgba(58,123,213,.16)" }, tooltip: { show: false }, silent: true },
      { type: "line", name: "Not called", data: rows.map((r) => [r.parcels, r.p0]),
        lineStyle: { color: T.ink, type: "dotted", width: 2.5 }, itemStyle: { color: T.ink } },
      { type: "line", name: "Called", data: rows.map((r) => [r.parcels, r.p1]),
        lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model } },
      pick(parcels, p1, "This account"),
    ],
    legend: { ...legendBottom, data: ["Not called", "Called"] },
  };

  const [yLabel, yVals, yUnit] = HEAT_Y[heatY];
  const umax = hq.rows ? Math.max(0.05, ...hq.rows.map((r) => Math.abs(r.u))) : 0.1;
  const heat: Option | null = hq.rows && {
    grid: { left: 72, right: 118, top: 10, bottom: 52 },
    tooltip: { formatter: (p: { value: [number, number, number] }) => `${G.parcels[p.value[0]]} parcels, ${yVals[p.value[1]]}${yUnit}: ${fmtPts(p.value[2])}` },
    xAxis: { type: "category", data: G.parcels.map(String), name: "Parcels per month", axisLabel: { interval: 3 } },
    yAxis: { type: "category", data: yVals.map((v) => `${v}${yUnit}`), name: yLabel, nameGap: 48 },
    visualMap: { min: -umax, max: umax, calculable: true, orient: "vertical", right: 4, top: "middle", itemHeight: 150, itemWidth: 12, text: ["Call helps", "Puts off"],
      inRange: { color: [T.bad, "#fbe3df", "#fbfbf2", "#d6e4f7", T.model] }, formatter: (v: number) => fmtPts(v),
      textStyle: { color: T.text, fontSize: 11 } },
    series: [{
      type: "heatmap", data: hq.rows.map((r) => [G.parcels.indexOf(r.parcels), yVals.indexOf(r.y), r.u]),
      itemStyle: { borderColor: "#fbfbf2", borderWidth: 1 }, emphasis: { itemStyle: { borderColor: T.cone, borderWidth: 2 } },
    }],
  };

  const pc = { min: 5, max: 800, step: 5, value: D.parcels };
  return (
    <>
      <Card>
        <div className="controls">
          <Slider label="Parcels per month" c={pc} value={parcels} onChange={setParcels} />
          <SnapSlider label="Growth on last year" values={G.growth} value={growth} onChange={setGrowth} unit="%" />
          <SnapSlider label="Express share" values={G.express} value={express} onChange={setExpress} unit="%" />
          <SnapSlider label="Late deliveries" values={G.late} value={late} onChange={setLate} unit="%" />
        </div>
        <div className="controls" style={{ marginTop: ".8rem" }}>
          <Select label="Industry" value={industry} onChange={setIndustry} options={G.industry.map((v, i) => [i, v])} />
          <Select label="Platform" value={platform} onChange={setPlatform} options={G.platform.map((v, i) => [i, v])} />
          <SnapSlider label="Support tickets, 90 days" values={G.tickets} value={tickets} onChange={setTickets} />
          <Toggle label="Integrated with us" on={integrated} onChange={setIntegrated} />
        </div>
      </Card>
      {rows ? (
        <>
          <Finding text={`A call moves this account from a ${pct(p0)} to a ${pct(p1)} chance of signing: ${fmtPts(p1 - p0)}.`} />
          <Kpis items={[
            ["Signs without a call", pct(p0), "model trained on accounts not called"],
            ["Signs with a call", pct(p1), "model trained on called accounts"],
            ["Uplift from the call", fmtPts(p1 - p0), segmentOf(p0, p1 - p0)],
            ["Looked up in", `${q.ms.toFixed(0)} ms`, `${rows.length} sizes from ${n(L.grid.rows)} pre-scored rows`],
          ]} />
        </>
      ) : <Pending height={150} q={q} />}
      <div className="grid split">
        <Card title="Where the call works" caption="This account at every size. The shaded gap between the lines is the uplift.">
          {option ? <EChart option={option} height={420} /> : <Pending height={420} q={q} />}
          <DuckNote q={q} source="grid/upsell.parquet (one row group, read by HTTP range request)" />
        </Card>
        <Card title="The uplift map" caption="The same account across two inputs at once. Blue: the call helps; red: it puts them off.">
          <Select label="Down the side" value={heatY} onChange={setHeatY}
            options={Object.entries(HEAT_Y).map(([k, v]) => [k, v[0]])} />
          {heat ? <EChart option={heat} height={330} /> : <Pending height={330} q={hq} />}
          <DuckNote q={hq} source="grid/upsell.parquet" />
        </Card>
      </div>
      <p className="caption">
        Scored offline by the two trained models over a grid of {n(L.grid.rows)} accounts ({L.grid.secs.toFixed(1)} s in Python),
        then looked up here. Sizes between grid points are interpolated on a log scale; the other controls snap to the values
        that were scored. Other inputs are held at a typical account&apos;s values, as in the app.
      </p>
    </>
  );
}

// --------------------------------------------------------------------------- Deploy and Measure
const roundHalfEven = (x: number) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r; };

function DeployStep() {
  return (
    <Deploy d={L.deploy} features={L.features}
      sql={`SELECT s.split, ${L.features.map((f) => `r.${f}`).join(", ")}, (s.p1 - s.p0)::DOUBLE AS out,
                   (s.p1_sim - s.p0_sim)::DOUBLE AS out_sim
            FROM ${SC} s JOIN ${RAW} r USING (account_id)`}
      simulate={(col, v) => col === "parcels_per_month" ? roundHalfEven((v as number) * 1.3)
        : col === "support_tickets_90d" ? (v as number) + 1 : v}
      curLabel="held-out accounts (a random split, so little drift is expected)" />
  );
}

function Measure() {
  const m = L.measure;
  return (
    <Kpis items={[
      ["Signing rate if called", pct(m.called, 1), "top 30% by uplift, held-out accounts"],
      ["If not called", pct(m.not_called, 1), "the same accounts in the random control"],
      ["Hold-out needed", `${n(m.holdout)} accounts`, "to read the call's effect within ±3 points"],
      ["Share of the call list", pct(m.holdout / m.list_size), `of ${n(m.list_size)} accounts in the top 30%`],
    ]} />
  );
}

const STEPS: Record<string, () => React.ReactNode> = {
  Data, Explore, Features, Model, Evaluate, Predict, Deploy: DeployStep, Measure,
};

export default function UpsellLab({ step }: { step: string }) {
  const S = STEPS[step];
  return S ? <div className="act"><S /></div> : null;
}

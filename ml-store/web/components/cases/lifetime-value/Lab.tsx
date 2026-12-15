"use client";
// Lifetime value, the practitioner lab: tab_clv() in app.py on DuckDB-WASM. Members (raw), every member scored by
// the five models (scores: lapse by boosting and logistic, value with its P10 and P90) and the models scored over
// a grid of members (grid) are parquet written by ../export_data.py. Evaluate's metrics (ROC AUC, Brier, R²,
// coverage) and the fairness check are computed live in SQL, so a filter re-measures everything.
import { useEffect, useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { fmtPct, grid, legendBottom, pick, refLine, T } from "@/components/charts/theme";
import { Slider } from "@/components/act/kit";
import { Card, Finding, Rows } from "@/components/ui";
import { DataTable, DuckNote, Kpis, Pending, Select, SnapSlider } from "@/components/lab/kit";
import Deploy from "@/components/lab/Deploy";
import c from "@/data/cases/lifetime-value.json";
import { aud, pct } from "@/lib/format";
import { useQuery } from "@/lib/useQuery";

const L = c.lab!;
const RAW = "'health_members.parquet'", SC = "'model/lifetime-value/scores.parquet'", GR = "'grid/lifetime-value.parquet'";
const n = (x: number) => x.toLocaleString("en-AU");
const QCOL = Object.fromEntries(L.quadrants.map((q) => [q.name, q.colour]));
const quadOf = (v: number, p: number) => (v >= L.v_thr ? (p >= L.r_thr ? "Protect" : "Reward") : p >= L.r_thr ? "Watch" : "Maintain");

/** Held-out members joined to their scores, with an optional filter on the member's columns (alias r). */
const heldOut = (where = "") =>
  `SELECT s.*, r.age, r.channel, r.hospital_tier, r.membership, r.lapsed_12m::INT AS y, r.clv_3y AS value
   FROM ${SC} s JOIN ${RAW} r USING (member_id) WHERE s.split = 'test'${where ? ` AND ${where}` : ""}`;

/** ROC AUC in SQL (Mann-Whitney): how often a leaver is ranked above a stayer. */
const aucExpr = (rank: string) =>
  `(sum(${rank}) FILTER (WHERE y = 1) - sum(y) * (sum(y) + 1) / 2) / (sum(y) * (count(*) - sum(y)))`;

// --------------------------------------------------------------------------- Data
function Data() {
  const k = useQuery<{ n: number; rate: number; value: number }>(
    `SELECT count(*)::INT AS n, avg(lapsed_12m::INT) AS rate, avg(clv_3y) AS value FROM ${RAW}`);
  const sample = useQuery(`SELECT * FROM ${RAW} USING SAMPLE reservoir(8 ROWS) REPEATABLE (1)`);
  const prof = useQuery(
    `SELECT column_name AS "Column", column_type AS "Type", min AS "Min", max AS "Max",
            approx_unique::INT AS "Distinct (approx.)", round(TRY_CAST(avg AS DOUBLE), 2) AS "Mean",
            null_percentage::DOUBLE AS "Null %" FROM (SUMMARIZE SELECT * FROM ${RAW})`);
  const r = k.rows?.[0];
  return (
    <>
      {r ? (
        <>
          <Finding text={`${pct(r.rate, 1)} of members leave within a year. The average member is worth ${aud(r.value)} over three years, but many older members cost the fund money.`} />
          <Kpis items={[
            ["Members", n(r.n), "synthetic policies, one row each"],
            ["Features", String(L.features.length), `${L.n_cat} categorical`],
            ["Lapsed within 12 months", pct(r.rate, 1), "target 1, classification"],
            ["Three-year value", aud(r.value), "average; target 2, regression"],
          ]} />
        </>
      ) : <Pending height={150} q={k} />}
      <Card title="A sample of the data" caption="Policy, cover, price, claims and engagement at the snapshot; the last three columns are outcomes and are never used as features.">
        {sample.rows ? <DataTable rows={sample.rows} /> : <Pending height={220} q={sample} />}
        <DuckNote q={sample} source="health_members.parquet (reservoir sample, seed 1)" />
      </Card>
      <Card title="Every column, profiled" caption="DuckDB's SUMMARIZE. NPS is missing for members who never answered the survey; the boosting models handle that natively.">
        {prof.rows ? <DataTable rows={prof.rows} max={420} /> : <Pending height={300} q={prof} />}
        <DuckNote q={prof} source="health_members.parquet" />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Explore
const DIMS: Record<string, { label: string; expr: string; order?: string }> = {
  age: { label: "Age band", expr: "CAST(ceil(age / 5.0) * 5 - 4 AS INT) || '–' || CAST(ceil(age / 5.0) * 5 AS INT)", order: "min(age)" },
  channel: { label: "Joined through", expr: "channel" },
  tier: { label: "Hospital cover", expr: "hospital_tier" },
  membership: { label: "Membership", expr: "membership" },
  extras: { label: "Extras cover", expr: "extras_tier" },
  payment: { label: "Pays", expr: "payment_frequency" },
  rise: { label: "Price increase", expr: "CASE WHEN price_increase_pct < 3 THEN '<3%' WHEN price_increase_pct < 4 THEN '3–4%' WHEN price_increase_pct < 5 THEN '4–5%' ELSE '5%+' END", order: "min(price_increase_pct)" },
  complaints: { label: "Complaints, 12 months", expr: "CASE WHEN complaints_12m >= 2 THEN '2+' ELSE CAST(complaints_12m AS VARCHAR) END", order: "min(complaints_12m)" },
  app: { label: "App logins, 90 days", expr: "CASE WHEN app_logins_90d = 0 THEN '0' WHEN app_logins_90d < 5 THEN '1–4' WHEN app_logins_90d < 15 THEN '5–14' ELSE '15+' END", order: "min(app_logins_90d)" },
  life: { label: "Life event", expr: "life_event_12m" },
  state: { label: "State", expr: "state" },
};

function Slice({ dim }: { dim: string }) {
  const d = DIMS[dim];
  const q = useQuery<{ band: string; rate: number; value: number; members: number }>(
    `SELECT ${d.expr} AS band, avg(lapsed_12m::INT) AS rate, avg(clv_3y) AS value, count(*)::INT AS members
     FROM ${RAW} GROUP BY ALL ORDER BY ${d.order ?? "rate"}`);
  const opt: Option | null = q.rows && {
    grid: grid({ left: 60 }), legend: legendBottom, tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: q.rows.map((r) => r.band), name: d.label, axisLabel: { interval: 0, hideOverlap: true } },
    yAxis: [
      { type: "value", name: "Lapsed within 12 months", nameGap: 44, axisLabel: { formatter: fmtPct() } },
      { type: "value", name: "Average three-year value", nameGap: 56, axisLabel: { formatter: (v: number) => aud(v) }, splitLine: { show: false } },
    ],
    series: [
      { type: "bar", name: "Lapse rate", data: q.rows.map((r) => r.rate), itemStyle: { color: T.modelSoft }, tooltip: { valueFormatter: (v: number) => pct(v, 1) },
        markLine: { ...refLine("y", L.base_rate, "fund average"), label: { formatter: "fund average", color: T.text, position: "insideEndTop" } } },
      { type: "line", name: "Three-year value", yAxisIndex: 1, data: q.rows.map((r) => r.value), symbol: "circle", symbolSize: 9,
        lineStyle: { color: T.cone, width: 2.5 }, itemStyle: { color: T.cone, borderColor: T.outline, borderWidth: 1.5 }, tooltip: { valueFormatter: (v: number) => aud(v) } },
    ],
  };
  return (
    <>
      {opt ? <EChart option={opt} height={380} /> : <Pending height={380} q={q} />}
      <DuckNote q={q} source={`${n(L.n_all)} members`} />
    </>
  );
}

function Explore() {
  const [dim, setDim] = useState("rise");
  const aq = useQuery<{ hi: number; v: number; members: number }>(
    `SELECT CAST(ceil(age / 5.0) * 5 AS INT) AS hi, avg(clv_3y) AS v, count(*)::INT AS members FROM ${RAW} GROUP BY ALL ORDER BY hi`);
  const cq = useQuery<{ channel: string; rate: number }>(
    `SELECT channel, avg(lapsed_12m::INT) AS rate FROM ${RAW} GROUP BY ALL ORDER BY rate`);
  const ageOpt: Option | null = aq.rows && {
    grid: grid({ left: 72, legend: false }), tooltip: { trigger: "axis", valueFormatter: (v: number) => aud(v) },
    xAxis: { type: "category", data: aq.rows.map((r) => `${r.hi - 4}–${r.hi}`), name: "Age" },
    yAxis: { type: "value", name: "Average three-year value", nameGap: 58, axisLabel: { formatter: (v: number) => aud(v) } },
    series: [{ type: "bar", data: aq.rows.map((r) => ({ value: r.v, itemStyle: { color: r.v >= 0 ? T.model : T.bad } })), markLine: refLine("y", 0, "", false) }],
  };
  const chOpt: Option | null = cq.rows && {
    grid: { left: 120, right: 60, top: 10, bottom: 44 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => pct(v, 1) },
    xAxis: { type: "value", name: "Lapsed within 12 months", axisLabel: { formatter: fmtPct() } },
    yAxis: { type: "category", data: cq.rows.map((r) => r.channel) },
    series: [{ type: "bar", data: cq.rows.map((r) => r.rate), itemStyle: { color: T.model, borderRadius: [0, 3, 3, 0] },
      label: { show: true, position: "right", formatter: (p: { value: number }) => pct(p.value, 1), color: T.ink },
      markLine: refLine("x", L.base_rate) }],
  };
  return (
    <>
      <Finding text="Value falls with age because claims rise while premiums, which are community rated, do not. Members who joined through comparison sites leave most often." />
      <div className="grid">
        <Card title="Value falls with age as claims rise" caption="Average value per member. Premiums are community rated, claims rise with age, so the oldest members cost the fund money.">
          {ageOpt ? <EChart option={ageOpt} height={360} /> : <Pending height={360} q={aq} />}
          <DuckNote q={aq} source={`${n(L.n_all)} members`} />
        </Card>
        <Card title="Comparison-site joiners leave most often" caption="Comparison-site joiners shop around again; corporate members stay. The dashed line is the fund average.">
          {chOpt ? <EChart option={chOpt} height={360} /> : <Pending height={360} q={cq} />}
          <DuckNote q={cq} source={`${n(L.n_all)} members`} />
        </Card>
      </div>
      <Card title="Slice it yourself" caption="Lapse rate (bars) and three-year value (orange) by any column, grouped live in your browser.">
        <div className="controls" style={{ marginBottom: ".4rem" }}>
          <Select label="Group members by" value={dim} onChange={setDim} options={Object.entries(DIMS).map(([k, v]) => [k, v.label])} />
        </div>
        <Slice dim={dim} />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Features
function Features() {
  const top = L.mi.slice(0, 2).map((m) => m.feature.replace(/_/g, " "));
  const mi = L.mi.slice(0, 12);
  const opt: Option = {
    grid: { left: 170, right: 50, top: 10, bottom: 44 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => v.toFixed(4) },
    xAxis: { type: "value", name: "Mutual information with lapse (nats)" },
    yAxis: { type: "category", data: mi.map((m) => m.feature), inverse: true },
    series: [{ type: "bar", data: mi.map((m) => m.mi), itemStyle: { color: T.model, borderRadius: [0, 3, 3, 0] } }],
  };
  return (
    <>
      <Finding text={`Nothing recorded after the snapshot date goes in. On their own, ${top[0]} and ${top[1]} say the most about who leaves.`} />
      <div className="grid" style={{ gridTemplateColumns: "minmax(0,2fr) minmax(0,3fr)" }}>
        <Card title="The leakage rule">
          <ul className="list">
            <li><b>Features</b> are what the fund knows on 30 June 2025: cover, price, last year&apos;s claims, complaints, app use.</li>
            <li><b>Outcomes</b> happen after it: lapse in the next 12 months, margin over the next three years.</li>
            <li>Nothing measured after the snapshot is a feature, so the score could be run on that day.</li>
            <li>A random 25% of members ({n(L.n_test)}) is held out and never touches training.</li>
          </ul>
        </Card>
        <Card title="The baseline pipeline" caption="Preparation lives inside the pipeline, so cross-validation and scoring repeat it exactly.">
          <div className="pipe">
            <div className="pipe-box">ColumnTransformer
              <div className="pipe-row"><span>categories</span><b>OneHotEncoder</b></div>
              <div className="pipe-row"><span>numbers</span><b>SimpleImputer → StandardScaler</b></div>
            </div>
            <div className="pipe-arrow">→</div>
            <div className="pipe-box">LogisticRegression</div>
          </div>
          <p className="caption">The gradient-boosting models need no preparation: categorical_features=&apos;from_dtype&apos; reads the pandas categories directly, and missing NPS scores are handled natively.</p>
        </Card>
      </div>
      <div className="grid">
        <Card title="A few columns carry most of the signal" caption="mutual_info_classif: how much each column tells us about lapse on its own, linear or not. A cheap filter that runs before any model is fitted.">
          <EChart option={opt} height={400} />
        </Card>
        <Card title="What the baseline pipeline builds" caption={`${L.features.length} columns in, ${L.n_out} model columns out (get_feature_names_out): each category becomes one-hot columns; numbers are imputed and scaled.`}>
          <DataTable rows={L.built} max={400} cols={[
            { key: "input", label: "Input" }, { key: "out", label: "Columns out", num: true },
            { key: "step", label: "Step" }, { key: "missing", label: "Missing", num: true, fmt: (v: number) => pct(v, 1) },
          ]} />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Model
function Model() {
  const C = L.cands as Record<string, { auc: number; auc_sd: number; ap: number; ap_sd: number }>;
  const names = [L.names.dummy, L.names.lr, L.names.hgb];
  const bars = (metric: "auc" | "ap", title: string): Option => {
    const vals = names.map((k) => C[k][metric]);
    const best = vals.indexOf(Math.max(...vals));
    return {
      grid: { left: 190, right: 90, top: 10, bottom: 44 }, tooltip: { show: false },
      xAxis: { type: "value", name: title, min: 0 },
      yAxis: { type: "category", data: names, inverse: true },
      series: [{
        type: "bar", barWidth: "58%",
        data: vals.map((v, i) => ({ value: v, itemStyle: { color: i === best ? T.model : T.modelSoft, borderColor: i === best ? T.cone : "transparent", borderWidth: 3, borderRadius: [0, 3, 3, 0] } })),
        label: { show: true, position: "right", color: T.ink, formatter: (p: { dataIndex: number; value: number }) => `${p.value.toFixed(3)} ± ${C[names[p.dataIndex]][`${metric}_sd`].toFixed(3)}` },
      }],
    };
  };
  return (
    <>
      <Finding text={`Tuned boosting ranks leavers best (ROC AUC ${C[L.names.hgb].auc.toFixed(3)}), just ahead of logistic regression (${C[L.names.lr].auc.toFixed(3)}). Both are far better than guessing (0.5).`} />
      <Kpis items={[
        ["Configurations tried", String(L.n_configs), `× 3 stratified folds = ${3 * L.n_configs} fits`],
        ["Tuned boosting", C[L.names.hgb].auc.toFixed(3), "cross-validated ROC AUC"],
        ["Logistic regression", C[L.names.lr].auc.toFixed(3), "cross-validated ROC AUC"],
        ["Predict the base rate", C[L.names.dummy].auc.toFixed(3), "DummyClassifier: the floor"],
      ]} />
      <div className="grid">
        <Card title="Tuned boosting ranks leavers best, just ahead of logistic regression" caption="StratifiedKFold keeps the 8% lapse rate in every fold. Higher is better; the winner is outlined; ± is the spread across folds.">
          <EChart option={bars("auc", "Cross-validated ROC AUC")} height={240} />
        </Card>
        <Card title="Finding the rare class: average precision" caption="With 8% positives, average precision shows what AUC hides. A dummy scores the base rate.">
          <EChart option={bars("ap", "Cross-validated average precision")} height={240} />
        </Card>
      </div>
      <Card title="Hyperparameter search" caption="RandomizedSearchCV with two metrics at once; refit on ROC AUC. The best configuration becomes the lapse model.">
        <DataTable rows={L.search} />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Evaluate
const FILTERS: [string, string][] = [
  ["", "All held-out members"],
  ...["Comparison site", "Online", "Corporate", "Contact centre", "Retail store"].map((x): [string, string] => [`r.channel = '${x}'`, `Joined through: ${x}`]),
  ...["Gold", "Silver", "Bronze", "Basic", "None"].map((x): [string, string] => [`r.hospital_tier = '${x}'`, `Hospital cover: ${x}`]),
  ["r.age < 35", "Under 35"], ["r.age BETWEEN 35 AND 59", "35 to 59"], ["r.age >= 60", "60 and over"],
];

function Evaluate() {
  const [where, setWhere] = useState("");
  const base = heldOut(where);
  const mq = useQuery<Record<string, number>>(`
    WITH t AS (${base}),
    rk AS (SELECT *, rank() OVER (ORDER BY p) AS r1, rank() OVER (ORDER BY p_lr) AS r2 FROM t)
    SELECT count(*)::INT AS n, ${aucExpr("r1")} AS auc, ${aucExpr("r2")} AS auc_lr,
           avg((p - y) ^ 2) AS brier, avg((p_lr - y) ^ 2) AS brier_lr,
           1 - sum((value - v) ^ 2) / sum((value - (SELECT avg(value) FROM t)) ^ 2) AS r2,
           avg((value BETWEEN v10 AND v90)::INT) AS cover, avg(abs(value - v)) AS mae
    FROM rk`);
  const gq = useQuery<{ model: string; x: number; caught: number }>(`
    WITH t AS (${base}),
    long AS (UNPIVOT (SELECT p, p_lr, y FROM t) ON p, p_lr INTO NAME model VALUE score),
    ranked AS (SELECT model, row_number() OVER w AS i, sum(y) OVER w AS cy FROM long
               WINDOW w AS (PARTITION BY model ORDER BY score DESC ROWS UNBOUNDED PRECEDING)),
    n AS (SELECT count(*) AS N, sum(y) AS Y FROM t),
    pts AS (SELECT m.model, g.range AS j, floor(g.range / 100 * n.N)::INT AS k FROM (SELECT DISTINCT model FROM long) m, range(0, 101) g, n)
    SELECT p.model, p.j / 100 AS x, coalesce(c.cy, 0) / n.Y AS caught
    FROM pts p CROSS JOIN n LEFT JOIN ranked c ON c.model = p.model AND c.i = p.k ORDER BY p.model, p.j`);
  const cq = useQuery<{ model: string; pred: number; actual: number }>(`
    WITH long AS (UNPIVOT (SELECT p, p_lr, y FROM (${base})) ON p, p_lr INTO NAME model VALUE score),
    g AS (SELECT *, ntile(10) OVER (PARTITION BY model ORDER BY score) AS bin FROM long)
    SELECT model, avg(score) AS pred, avg(y) AS actual FROM g GROUP BY model, bin ORDER BY model, bin`);

  const m = mq.rows?.[0];
  const by = <R extends { model: string }>(rows: R[] | null, k: string): R[] => rows?.filter((r) => r.model === k) ?? [];
  const g = gq.rows && { p: by(gq.rows, "p"), lr: by(gq.rows, "p_lr") };
  const caught10 = g?.p[10]?.caught ?? 0;
  const gainsOpt: Option | null = g && {
    grid: grid({ left: 60 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: (v: number) => pct(v) },
    xAxis: { type: "value", min: 0, max: 1, name: "Share of members contacted", axisLabel: { formatter: fmtPct() } },
    yAxis: { type: "value", min: 0, max: 1, name: "Share of lapsers reached", nameGap: 44, axisLabel: { formatter: fmtPct() } },
    series: [
      { type: "line", name: "Gradient boosting", data: g.p.map((r) => [r.x, r.caught]), lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model }, areaStyle: { color: "rgba(58,123,213,.08)" },
        markLine: refLine("x", 0.1, "top 10%") },
      { type: "line", name: "Logistic regression", data: g.lr.map((r) => [r.x, r.caught]), lineStyle: { color: T.ink, type: "dotted" }, itemStyle: { color: T.ink } },
      { type: "line", name: "Random", data: [[0, 0], [1, 1]], lineStyle: { color: T.grey, type: "dashed" }, itemStyle: { color: T.grey } },
    ],
  };
  const top = cq.rows ? Math.max(...cq.rows.map((r) => Math.max(r.pred, r.actual))) * 1.05 : 0.3;
  const calOpt: Option | null = cq.rows && {
    grid: grid({ left: 60 }), legend: legendBottom, tooltip: { trigger: "item", formatter: (p: { seriesName: string; value: number[] }) => `${p.seriesName}: predicted ${pct(p.value[0], 1)}, actual ${pct(p.value[1], 1)}` },
    xAxis: { type: "value", min: 0, max: top, name: "Predicted lapse risk", axisLabel: { formatter: fmtPct() } },
    yAxis: { type: "value", min: 0, max: top, name: "Actual lapse rate", nameGap: 44, axisLabel: { formatter: fmtPct() } },
    series: [
      { type: "line", name: "Gradient boosting", data: by(cq.rows, "p").map((r) => [r.pred, r.actual]), symbol: "circle", symbolSize: 8, lineStyle: { color: T.model }, itemStyle: { color: T.model } },
      { type: "line", name: "Logistic regression", data: by(cq.rows, "p_lr").map((r) => [r.pred, r.actual]), symbol: "circle", symbolSize: 6, lineStyle: { color: T.ink, type: "dotted" }, itemStyle: { color: T.ink } },
      { type: "line", name: "Perfect", data: [[0, 0], [top, top]], lineStyle: { color: T.grey, type: "dashed" }, itemStyle: { color: T.grey }, symbol: "none" },
    ],
  };
  const imp = (rows: { feature: string; imp: number }[], name: string): Option => {
    const t = rows.slice(0, 10);
    return {
      grid: { left: 170, right: 40, top: 10, bottom: 44 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => v.toFixed(4) },
      xAxis: { type: "value", name }, yAxis: { type: "category", data: t.map((r) => r.feature), inverse: true },
      series: [{ type: "bar", data: t.map((r) => r.imp), itemStyle: { color: T.model, borderRadius: [0, 3, 3, 0] } }],
    };
  };
  return (
    <>
      {g && <Finding text={`Contacting the riskiest 10% of members reaches ${pct(caught10)} of those who leave, and the risk scores are calibrated: predicted chances match what happened.`} />}
      <Card>
        <div className="controls">
          <Select label="Evaluate on" value={where} onChange={setWhere} options={FILTERS} />
          <p className="caption" style={{ alignSelf: "end" }}>ROC AUC, Brier score, R² and interval coverage are all recomputed in SQL for the members you choose: a model can be good overall and weak for a group.</p>
        </div>
      </Card>
      {m ? (
        <Kpis items={[
          ["Lapse ROC AUC", m.auc.toFixed(3), `logistic baseline ${m.auc_lr.toFixed(3)}`],
          ["Lapse Brier score", m.brier.toFixed(4), `logistic ${m.brier_lr.toFixed(4)}; lower is better`],
          ["Value R²", m.r2.toFixed(2), where ? `MAE ${aud(m.mae)}` : `premium rule of thumb ${L.r2_rule.toFixed(2)}`],
          ["P10–P90 coverage", pct(m.cover), `of ${n(m.n)} held-out members (target 80%)`],
        ]} />
      ) : <Pending height={96} q={mq} />}
      <div className="grid">
        <Card title={`The riskiest 10% of members include ${pct(caught10)} of those who left`} caption="Share of all leavers reached by contacting the riskiest x% of members.">
          {gainsOpt ? <EChart option={gainsOpt} height={380} /> : <Pending height={380} q={gq} />}
          <DuckNote q={gq} source="the scored held-out members (window functions)" />
        </Card>
        <Card title="Predicted risk matches what happened" caption="Held-out members in ten equal groups by predicted risk: predicted against the share who actually lapsed. On the diagonal, a 20% score means 20%.">
          {calOpt ? <EChart option={calOpt} height={380} /> : <Pending height={380} q={cq} />}
          <DuckNote q={cq} source="the scored held-out members (ntile)" />
        </Card>
      </div>
      <div className="grid">
        <Card title="What drives value" caption="permutation_importance: fall in held-out R² when a column is shuffled.">
          <EChart option={imp(L.imp_value, "Drop in held-out R² when shuffled")} height={360} />
        </Card>
        <Card title="What drives lapse" caption="Fall in held-out ROC AUC when a column is shuffled.">
          <EChart option={imp(L.imp_lapse, "Drop in held-out ROC AUC when shuffled")} height={360} />
        </Card>
      </div>
      <DuckNote q={mq} source="the scored held-out members: AUC by rank sums, Brier, R², coverage" />
      <p className="caption">On all held-out members: value MAE {aud(L.mae)} against {aud(L.mae_rule)} for the premium rule.</p>
    </>
  );
}

// --------------------------------------------------------------------------- Predict
const G = L.grid.axes;

function Predict() {
  const D = L.grid.defaults;
  const [age, setAge] = useState(D.age);
  const [tenure, setTenure] = useState(D.tenure);
  const [rise, setRise] = useState(D.rise);
  const [extras, setExtras] = useState(D.extras);
  const [adm, setAdm] = useState(D.adm);
  const [compl, setCompl] = useState(D.compl);
  const [tier, setTier] = useState(D.tier);
  const [memb, setMemb] = useState(D.memb);
  const [channel, setChannel] = useState(D.channel);
  const q = useQuery<{ age: number; v: number; v10: number; v90: number; p: number; p_lr: number }>(`
    SELECT age::INT AS age, v * 10 AS v, v10 * 10 AS v10, v90 * 10 AS v90, p / 10000 AS p, p_lr / 10000 AS p_lr FROM ${GR}
    WHERE tier = ${tier} AND memb = ${memb} AND channel = ${channel} AND tenure = ${tenure} AND rise = ${Math.round(rise * 10)}
      AND extras = ${extras} AND adm = ${adm} AND compl = ${compl} ORDER BY age`);
  const [last, setLast] = useState<typeof q.rows>(null);
  useEffect(() => { if (q.rows) setLast(q.rows); }, [q.rows]);
  const rows = q.rows ?? last;
  const at = rows?.find((r) => r.age === age);
  const rule = (L.grid.rules as Record<string, number>)[`${G.tier[tier]}|${G.memb[memb]}`];
  const quad = at && quadOf(at.v, at.p);
  const action = L.quadrants.find((x) => x.name === quad)?.action ?? "";

  const vOpt: Option | null = !rows || !at ? null : {
    grid: grid({ left: 72 }), legend: { ...legendBottom, data: ["Expected value", "P10–P90", "Premium rule of thumb"] },
    tooltip: { trigger: "axis", valueFormatter: (v: number) => aud(v) },
    xAxis: { type: "value", min: 18, max: 85, name: "Age" },
    yAxis: { type: "value", name: "Discounted margin over three years", nameGap: 58, axisLabel: { formatter: (v: number) => aud(v) } },
    series: [
      { type: "line", name: "_p10", stack: "r", stackStrategy: "all", data: rows.map((r) => [r.age, r.v10]), lineStyle: { opacity: 0 }, symbol: "none", tooltip: { show: false }, silent: true },
      { type: "line", name: "P10–P90", stack: "r", stackStrategy: "all", data: rows.map((r) => [r.age, r.v90 - r.v10]), lineStyle: { opacity: 0 }, symbol: "none", areaStyle: { color: "rgba(58,123,213,.15)" }, itemStyle: { color: "rgba(58,123,213,.4)" }, tooltip: { show: false } },
      { type: "line", name: "Expected value", data: rows.map((r) => [r.age, r.v]), lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model }, symbol: "none", markLine: refLine("y", 0, "", false) },
      { type: "line", name: "Premium rule of thumb", data: [[18, rule], [85, rule]], lineStyle: { color: T.ink, type: "dotted" }, itemStyle: { color: T.ink }, symbol: "none" },
      pick(age, at.v, "This member"),
    ],
  };
  const pOpt: Option | null = !rows || !at ? null : {
    grid: grid({ left: 60 }), legend: { ...legendBottom, data: ["Gradient boosting", "Logistic regression"] },
    tooltip: { trigger: "axis", valueFormatter: (v: number) => pct(v, 1) },
    xAxis: { type: "value", min: 18, max: 85, name: "Age" },
    yAxis: { type: "value", name: "Lapse risk, next 12 months", nameGap: 44, axisLabel: { formatter: fmtPct() }, min: 0 },
    series: [
      { type: "line", name: "Gradient boosting", data: rows.map((r) => [r.age, r.p]), lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model }, symbol: "none",
        markLine: { ...refLine("y", L.r_thr, "Protect line"), label: { formatter: "at-risk line (2× fund rate)", color: T.text, position: "insideEndTop" } } },
      { type: "line", name: "Logistic regression", data: rows.map((r) => [r.age, r.p_lr]), lineStyle: { color: T.ink, type: "dotted" }, itemStyle: { color: T.ink }, symbol: "none" },
      pick(age, at.p, ""),
    ],
  };
  return (
    <>
      <Card>
        <div className="controls">
          <Slider label="Age" c={{ min: 18, max: 85, step: 1, value: D.age }} value={age} onChange={setAge} />
          <SnapSlider label="Years with the fund" values={G.tenure} value={tenure} onChange={setTenure} />
          <SnapSlider label="Price increase this year" values={G.rise} value={rise} onChange={setRise} unit="%" />
          <SnapSlider label="Extras claims, 12 months" values={G.extras} value={extras} onChange={setExtras} />
        </div>
        <div className="controls" style={{ marginTop: ".8rem" }}>
          <Select label="Hospital cover" value={tier} onChange={setTier} options={G.tier.map((v, i) => [i, v])} />
          <Select label="Membership" value={memb} onChange={setMemb} options={G.memb.map((v, i) => [i, v])} />
          <Select label="Joined through" value={channel} onChange={setChannel} options={G.channel.map((v, i) => [i, v])} />
          <SnapSlider label="Hospital admissions" values={G.adm} value={adm} onChange={setAdm} />
          <SnapSlider label="Complaints" values={G.compl} value={compl} onChange={setCompl} />
        </div>
      </Card>
      {at ? (
        <>
          <Finding text={`This member is worth ${aud(at.v)} over three years and has a ${pct(at.p)} chance of leaving this year. Action: ${quad}.`} />
          <Kpis items={[
            ["Three-year value", aud(at.v), `80% range ${aud(at.v10)} to ${aud(at.v90)}`],
            ["Lapse risk, next 12 months", pct(at.p), `logistic says ${pct(at.p_lr)} · portfolio ${pct(L.base_rate, 1)}`],
            ["Action", quad!, action],
            ["Looked up in", `${q.ms.toFixed(0)} ms`, `5 models × 68 ages from ${n(L.grid.rows)} pre-scored members`],
          ]} />
        </>
      ) : <Pending height={150} q={q} />}
      <div className="grid split">
        <Card title="Three-year value by age" caption="This member at every age from 18 to 85. The premium stays the same (community rating); expected claims do not.">
          {vOpt ? <EChart option={vOpt} height={420} /> : <Pending height={420} q={q} />}
          <DuckNote q={q} source="grid/lifetime-value.parquet (one row group)" />
        </Card>
        <Card title="Lapse risk by age" caption="The same member, both lapse models. Above the line the member is at risk.">
          {pOpt ? <EChart option={pOpt} height={420} /> : <Pending height={420} q={q} />}
        </Card>
      </div>
      <p className="caption">
        Scored offline over {n(L.grid.rows)} members ({L.grid.secs.toFixed(1)} s in Python), one real member per cover and membership,
        then looked up here. Controls other than age snap to the values that were scored; the rest of the member is held as found in the data.
      </p>
    </>
  );
}

// --------------------------------------------------------------------------- Deploy and Measure
const halfEven = (x: number) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r; };
const sim = (col: string, v: unknown) =>
  col === "price_increase_pct" ? (v as number) + 3 : col === "app_logins_90d" ? halfEven((v as number) / 2) : v;

function DeployStep() {
  return (
    <Deploy d={L.deploy} features={L.features} simulate={sim}
      sql={`SELECT s.split, ${L.features.map((f) => `r.${f}`).join(", ")}, s.p::DOUBLE AS out, s.p_sim::DOUBLE AS out_sim
            FROM ${SC} s JOIN ${RAW} r USING (member_id)`}
      curLabel="held-out members (a random split, so little drift is expected)" />
  );
}

function Measure() {
  const q = useQuery<{ band: string; members: number; actual: number; predicted: number; auc: number; protect: number }>(`
    WITH t AS (SELECT *, CASE WHEN age <= 30 THEN '18–30' WHEN age <= 45 THEN '31–45' WHEN age <= 60 THEN '46–60'
                                WHEN age <= 75 THEN '61–75' ELSE '76+' END AS band FROM (${heldOut()})),
    rk AS (SELECT *, rank() OVER (PARTITION BY band ORDER BY p) AS r1 FROM t)
    SELECT band, count(*)::INT AS members, avg(y) AS actual, avg(p) AS predicted, ${aucExpr("r1")} AS auc,
           avg((v >= ${L.v_thr} AND p >= ${L.r_thr})::INT) AS protect
    FROM rk GROUP BY band ORDER BY band`);
  const opt: Option | null = q.rows && {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: (v: number) => pct(v, 1) },
    xAxis: { type: "category", data: q.rows.map((r) => r.band), name: "Age band" },
    yAxis: { type: "value", axisLabel: { formatter: fmtPct() } },
    series: [
      { type: "bar", name: "Lapsed (actual)", data: q.rows.map((r) => r.actual), itemStyle: { color: T.modelSoft } },
      { type: "line", name: "Lapse (predicted)", data: q.rows.map((r) => r.predicted), symbol: "circle", symbolSize: 9, lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model } },
      { type: "bar", name: "On the Protect list", data: q.rows.map((r) => r.protect), itemStyle: { color: QCOL.Protect } },
    ],
  };
  return (
    <>
      <Card title="Use and governance" caption="Australian private health insurance is community rated. What the scores may and may not be used for.">
        <Rows items={[
          ["Allowed", "Choosing who gets a retention call and a review of their cover before renewal."],
          ["Not allowed", "Price, eligibility, underwriting or claims decisions. Premiums cannot vary with a member's health or claims; age enters price only through Lifetime Health Cover loading, set by law."],
          ["Data", "Claims history is sensitive health information under the Privacy Act. The model uses counts and totals only, never diagnoses."],
          ["Fairness", "Older members score as lower value because they claim more. The check below makes sure the list does not quietly leave them out of service."],
          ["Sign-off", "The model card and this check go to the Risk and Compliance committee before each renewal season."],
        ]} />
      </Card>
      <div className="grid split" style={{ marginTop: "1rem" }}>
        <Card title="Fairness check by age band" caption="Is the lapse model as accurate and as well calibrated for every age group, and who ends up on the Protect list?">
          {q.rows ? <DataTable rows={q.rows} cols={[
            { key: "band", label: "Age band" }, { key: "members", label: "Members", num: true },
            { key: "actual", label: "Lapsed (actual)", num: true, fmt: (v: number) => pct(v, 1) },
            { key: "predicted", label: "Lapse (predicted)", num: true, fmt: (v: number) => pct(v, 1) },
            { key: "auc", label: "ROC AUC", num: true, fmt: (v: number) => v.toFixed(3) },
            { key: "protect", label: "On the Protect list", num: true, fmt: (v: number) => pct(v, 1) },
          ]} /> : <Pending height={200} q={q} />}
          <DuckNote q={q} source="the scored held-out members (AUC by rank sums within each band)" />
        </Card>
        <Card title="The same check, drawn">
          {opt ? <EChart option={opt} height={300} /> : <Pending height={300} q={q} />}
        </Card>
      </div>
      <p className="caption">Predicted close to actual in every band means the scores are calibrated for each group. A band missing from the Protect list is a service decision for the owner to make in the open, not one to leave to the model.</p>
    </>
  );
}

const STEPS: Record<string, () => React.ReactNode> = { Data, Explore, Features, Model, Evaluate, Predict, Deploy: DeployStep, Measure };

export default function LifetimeValueLab({ step }: { step: string }) {
  const S = STEPS[step];
  return S ? <div className="act"><S /></div> : null;
}

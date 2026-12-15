"use client";
// Pricing, the practitioner lab: tab_pricing() in app.py on DuckDB-WASM. The sales data (raw), the double ML
// residuals (resid) and the served demand function's inputs and outputs (deploy) are parquet written by
// ../export_data.py; the elasticities are small and come with the case JSON. Predict needs no lookup: with an
// elasticity, units and margin at any price are a formula, so they are computed exactly in the browser.
import { useMemo, useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { fmtPct, grid, legendBottom, pick, T } from "@/components/charts/theme";
import { Slider } from "@/components/act/kit";
import { Card, Finding, Rows } from "@/components/ui";
import { DataTable, DuckNote, Kpis, Pending, Select } from "@/components/lab/kit";
import Deploy from "@/components/lab/Deploy";
import c from "@/data/cases/pricing.json";
import { aud, pct } from "@/lib/format";
import { useQuery } from "@/lib/useQuery";

const L = c.lab!;
const GROC = "'grocery_prices.parquet'";
const { naive: NAIVE, pred: PRED, dml: DML } = L.estimators;
type Est = (typeof L.cat)[number];
const e = (x: Est, k: string) => (x as unknown as Record<string, number>)[k];
const n = (x: number) => x.toLocaleString("en-AU");
const EST_COL: Record<string, string> = { [NAIVE]: T.grey, [PRED]: T.alt, [DML]: T.model };

// --------------------------------------------------------------------------- Data
function Data() {
  const k = useQuery<{ products: number; stores: number; weeks: number; promo: number; revenue: number }>(`
    SELECT count(DISTINCT product)::INT AS products, count(DISTINCT store)::INT AS stores, count(DISTINCT week)::INT AS weeks,
           avg(promo) AS promo, sum(units * price) / 2 AS revenue FROM ${GROC}`);
  const sample = useQuery(`SELECT strftime(week, '%Y-%m-%d') AS week, * EXCLUDE (week, true_elasticity) FROM ${GROC}
                           USING SAMPLE reservoir(10 ROWS) REPEATABLE (1)`);
  const prof = useQuery(`SELECT column_name AS "Column", column_type AS "Type", min AS "Min", max AS "Max",
                         approx_unique::INT AS "Distinct (approx.)", round(TRY_CAST(avg AS DOUBLE), 3) AS "Mean"
                         FROM (SUMMARIZE SELECT * EXCLUDE (true_elasticity) FROM ${GROC})`);
  const r = k.rows?.[0];
  return (
    <>
      {r ? (
        <>
          <Finding text={`${n(L.n_rows)} product-store-weeks. Prices moved for reasons: ${pct(r.promo)} of rows are promotions, regular prices follow costs, and affluent stores are priced higher. Every one of those reasons is recorded, which is what makes a causal estimate possible.`} />
          <Kpis items={[
            ["Products", String(r.products), "six categories"], ["Stores", String(r.stores), "different affluence and size"],
            ["Weeks", String(r.weeks), "July 2024 to June 2026"], ["Revenue a year", aud(r.revenue), "these 48 products"],
          ]} />
        </>
      ) : <Pending height={150} q={k} />}
      <Card title="A sample of the data" caption="One row per product, store and week. The true elasticity is left out: it exists only to check the estimates.">
        {sample.rows ? <DataTable rows={sample.rows} /> : <Pending height={240} q={sample} />}
        <DuckNote q={sample} source="grocery_prices.parquet (reservoir sample, seed 1)" />
      </Card>
      <Card title="Every column, profiled" caption="DuckDB's SUMMARIZE over 200,000 rows.">
        {prof.rows ? <DataTable rows={prof.rows} /> : <Pending height={300} q={prof} />}
        <DuckNote q={prof} source="grocery_prices.parquet" />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Explore
function Explore() {
  const [catg, setCatg] = useState("Drinks");
  const wq = useQuery<{ w: number; promo: number; units: number }>(`
    SELECT week(week)::INT AS w, avg(promo) AS promo, avg(units) AS units FROM ${GROC}
    WHERE category = '${catg}' GROUP BY ALL ORDER BY w`);
  const sq = useQuery<{ store: string; aff: number; markup: number; units: number }>(`
    SELECT store, any_value(store_affluence) AS aff, avg(price / unit_cost) AS markup, avg(units / store_size) AS units
    FROM ${GROC} WHERE promo = 0 GROUP BY store`);
  const wOpt: Option | null = wq.rows && {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: wq.rows.map((r) => r.w), name: "Week of the year", axisLabel: { interval: 3 } },
    yAxis: [
      { type: "value", name: "On promotion", nameGap: 44, axisLabel: { formatter: fmtPct() } },
      { type: "value", name: "Units a store-week", nameGap: 44, splitLine: { show: false }, scale: true },
    ],
    series: [
      { type: "bar", name: "On promotion", data: wq.rows.map((r) => r.promo), itemStyle: { color: "#c9cdb4" }, tooltip: { valueFormatter: (v: number) => pct(v) } },
      { type: "line", name: "Units a store-week", yAxisIndex: 1, data: wq.rows.map((r) => r.units), smooth: true, lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model }, symbol: "none", tooltip: { valueFormatter: (v: number) => v.toFixed(0) } },
    ],
  };
  const sOpt: Option | null = sq.rows && {
    grid: { left: 64, right: 90, top: 20, bottom: 52 },
    tooltip: { formatter: (p: { value: number[]; name: string }) => `${p.name}: price ÷ cost ${p.value[0].toFixed(3)}, ${p.value[1].toFixed(1)} units, affluence ${p.value[2].toFixed(2)}` },
    xAxis: { type: "value", name: "Price ÷ cost", scale: true, nameGap: 30 },
    yAxis: { type: "value", name: "Units a week (size-adjusted)", nameGap: 44, scale: true },
    visualMap: { dimension: 2, min: Math.min(...sq.rows.map((r) => r.aff)), max: Math.max(...sq.rows.map((r) => r.aff)), right: 0, top: "middle",
      itemHeight: 140, itemWidth: 12, text: ["Affluent", "Less"], inRange: { color: ["#d6e4f7", T.model] }, textStyle: { color: T.text, fontSize: 11 } },
    series: [{ type: "scatter", symbolSize: 13, itemStyle: { borderColor: T.outline, borderWidth: 1 },
      data: sq.rows.map((r) => ({ name: r.store, value: [r.markup, r.units, r.aff] })) }],
  };
  return (
    <>
      <Finding text="Promotions run in each category's peak weeks, when demand is high anyway. Compare promo weeks with normal weeks and the price cut takes credit for the season too." />
      <div className="grid">
        <Card title="Promotions land in peak weeks" caption={`Share of ${catg} rows on promotion, and units sold, by week of the year.`}>
          <Select label="Category" value={catg} onChange={setCatg} options={L.cats.map((x) => [x, x])} />
          {wOpt ? <EChart option={wOpt} height={340} /> : <Pending height={340} q={wq} />}
          <DuckNote q={wq} source="all product-store-weeks" />
        </Card>
        <Card title="Dearer stores sell more" caption="Average regular-price markup and units, by store; colour is affluence.">
          {sOpt ? <EChart option={sOpt} height={400} /> : <Pending height={400} q={sq} />}
          <DuckNote q={sq} source="regular-price weeks, 40 stores" />
        </Card>
      </div>
      <p className="caption">Higher prices and higher sales together: affluence drives both. A model that ignores it concludes customers barely mind price.</p>
    </>
  );
}

// --------------------------------------------------------------------------- Features
function Features() {
  const [catg, setCatg] = useState("Staples");
  const q = useQuery<{ rp: number; ry: number }>(`SELECT rp, ry FROM 'model/pricing/resid.parquet' WHERE category = '${catg}'`);
  const fit = useMemo(() => {
    if (!q.rows) return null;
    let xy = 0, xx = 0;
    for (const r of q.rows) { xy += r.rp * r.ry; xx += r.rp * r.rp; }
    const b = xy / xx, xs = q.rows.map((r) => r.rp);
    return { b, lo: Math.min(...xs), hi: Math.max(...xs) };
  }, [q.rows]);
  const truth = L.cat.find((x) => x.key === catg)!.truth;
  const opt: Option | null = q.rows && fit && {
    grid: grid({ left: 64 }), legend: legendBottom, tooltip: { show: false },
    xAxis: { type: "value", name: "What is left of log price", nameGap: 30 },
    yAxis: { type: "value", name: "What is left of log units", nameGap: 48 },
    series: [
      { type: "scatter", name: "Product-store-weeks", data: q.rows.map((r) => [r.rp, r.ry]), symbolSize: 4, large: true, itemStyle: { color: T.model, opacity: 0.35 } },
      { type: "line", name: `Slope ${fit.b.toFixed(2)} (double ML)`, data: [[fit.lo, fit.b * fit.lo], [fit.hi, fit.b * fit.hi]], symbol: "none", lineStyle: { color: T.cone, width: 3 }, itemStyle: { color: T.cone } },
      { type: "line", name: `Truth ${truth.toFixed(2)}`, data: [[fit.lo, truth * fit.lo], [fit.hi, truth * fit.hi]], symbol: "none", lineStyle: { color: T.ink, type: "dashed" }, itemStyle: { color: T.ink } },
    ],
  };
  return (
    <>
      <Finding text="A control belongs in the model if it moves both price and demand: season, holidays, displays, costs, competitor prices and the store. The price itself is not a feature here; it is the treatment." />
      <div className="grid split">
        <Card title="Why each control is there">
          <DataTable rows={[
            { c: "Week of year, holiday", p: "Promotions are scheduled into peaks", d: "Season lifts sales" },
            { c: "Display", p: "Most promotions get a display", d: "A display sells on its own" },
            { c: "Cost index", p: "Regular prices pass costs on", d: "Inflation weeks differ in demand" },
            { c: "Competitor index", p: "Pricing reacts to rivals", d: "Dearer rivals send shoppers our way" },
            { c: "Store, affluence, size", p: "Affluent stores are priced higher", d: "and sell more" },
            { c: "Product, category", p: "Each has its own price level", d: "and its own base demand" },
          ]} cols={[{ key: "c", label: "Control" }, { key: "p", label: "How it moves price" }, { key: "d", label: "How it moves demand" }]} />
        </Card>
        <Card title="Double machine learning in three lines">
          <Rows items={[
            ["1", "Predict units from the controls, on folds the model did not train on."],
            ["2", "Predict price from the same controls, the same way."],
            ["3", "Regress what is left of units on what is left of price. The slope is the elasticity."],
          ]} />
          <p className="caption">How much the controls explain, out of fold: units R² {L.r2.units.toFixed(2)}, price R² {L.r2.price.toFixed(2)}. What price variation remains is close to an experiment.</p>
        </Card>
      </div>
      <Card title="Step 3, drawn: what is left after the controls" caption="Cross-fitted residuals for one category (a 6,000-row sample across all six). The slope through the cloud is the elasticity.">
        <Select label="Category" value={catg} onChange={setCatg} options={L.cats.map((x) => [x, x])} />
        {opt ? <EChart option={opt} height={380} /> : <Pending height={380} q={q} />}
        <DuckNote q={q} source="model/pricing/resid.parquet" />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Model and Evaluate
function Model() {
  const err = Object.fromEntries([NAIVE, PRED, DML].map((k) => [k, L.cat.reduce((a, x) => a + Math.abs(e(x, k) - x.truth), 0) / L.cat.length]));
  const opt: Option = {
    grid: { left: 90, right: 30, top: 10, bottom: 80 }, legend: legendBottom,
    tooltip: { trigger: "item", formatter: (p: { seriesName: string; value: number[] }) => `${p.seriesName}: ${p.value[0].toFixed(2)}` },
    xAxis: { type: "value", name: "Price elasticity (% change in units for a 1% price rise)", nameGap: 30 },
    yAxis: { type: "category", data: L.cats, inverse: true },
    series: [
      ...[NAIVE, PRED, DML].map((k) => ({
        type: "scatter", name: k, symbolSize: k === DML ? 15 : 12, z: k === DML ? 5 : 3,
        itemStyle: { color: EST_COL[k], borderColor: T.outline, borderWidth: 1 },
        data: L.cats.map((cat) => [e(L.cat.find((x) => x.key === cat)!, k), cat]),
        ...(k === DML ? { markLine: { silent: true, symbol: "none", lineStyle: { color: T.model, width: 3, type: "solid" }, label: { show: false },
          data: L.cat.map((x) => [{ coord: [e(x, DML) - 1.96 * x.se, x.key] }, { coord: [e(x, DML) + 1.96 * x.se, x.key] }]) } } : {}),
      })),
      { type: "scatter", name: "Truth", symbol: "rect", symbolSize: [4, 26], itemStyle: { color: T.cone }, z: 6,
        data: L.cat.map((x) => [x.truth, x.key]) },
    ],
  };
  return (
    <>
      <Finding text={`Double ML lands within ${err[DML].toFixed(2)} of the true elasticity on average. The naive slope is off by ${err[NAIVE].toFixed(2)}, in both directions, and the predictive model by ${err[PRED].toFixed(2)}: it forecasts sales well and gets the effect of price badly wrong.`} />
      <Kpis items={[
        [DML, err[DML].toFixed(2), "average error by category"], [NAIVE, err[NAIVE].toFixed(2), "log units on log price, per product"],
        [PRED, err[PRED].toFixed(2), "HistGradientBoosting, price as a feature"], ["Cross-fitting", "3 folds", "GroupKFold on weeks"],
      ]} />
      <Card title="Three estimates of the same number" caption="Elasticity by category. The orange tick is the truth; the blue line through Double ML is its 95% interval.">
        <EChart option={opt} height={420} />
      </Card>
      <p className="caption">Why the predictive model fails: it is built to forecast units, and regularisation shrinks the price effect towards zero whenever season and displays explain the same variation. Accuracy on sales says nothing about the accuracy of an effect.</p>
    </>
  );
}

function Evaluate() {
  const [k, setK] = useState(DML);
  const P = L.prod;
  const within = P.filter((x) => Math.abs(e(x, DML) - x.truth) <= 1.96 * x.se).length / P.length;
  const vals = P.flatMap((x) => [x.truth, e(x, k)]);
  const lo = Math.min(...vals) - 0.2, hi = Math.max(...vals) + 0.2;
  const err = P.reduce((a, x) => a + Math.abs(e(x, k) - x.truth), 0) / P.length;
  const cats = L.cats;
  const palette = [T.model, T.good, T.alt, T.cone, T.bad, T.ink];
  const opt: Option = {
    grid: grid({ left: 60 }), legend: { ...legendBottom, data: cats },
    tooltip: { trigger: "item", formatter: (p: { data: { name: string; value: number[] } }) => `${p.data.name}: true ${p.data.value[0].toFixed(2)}, estimated ${p.data.value[1].toFixed(2)}` },
    xAxis: { type: "value", min: lo, max: hi, name: "True elasticity", axisLabel: { formatter: (v: number) => v.toFixed(1) } },
    yAxis: { type: "value", min: lo, max: hi, name: "Estimated", nameGap: 40, axisLabel: { formatter: (v: number) => v.toFixed(1) } },
    series: [
      { type: "line", name: "Right", data: [[lo, lo], [hi, hi]], symbol: "none", lineStyle: { color: T.grey, type: "dashed" }, itemStyle: { color: T.grey }, silent: true },
      ...cats.map((cat, i) => ({
        type: "scatter", name: cat, symbolSize: 11, itemStyle: { color: palette[i], borderColor: T.outline, borderWidth: 1 },
        data: P.filter((x) => x.category === cat).map((x) => ({ name: x.key, value: [x.truth, e(x, k)] })),
        ...(k === DML ? { markLine: { silent: true, symbol: "none", lineStyle: { color: palette[i], width: 1.5, type: "solid", opacity: 0.6 }, label: { show: false },
          data: P.filter((x) => x.category === cat).map((x) => [{ coord: [x.truth, e(x, DML) - 1.96 * x.se] }, { coord: [x.truth, e(x, DML) + 1.96 * x.se] }]) } } : {}),
      })),
    ],
  };
  return (
    <>
      <Finding text={`Product by product, double ML tracks the truth; ${pct(within)} of 95% intervals contain it. The naive estimates spread wide of the diagonal, and a price set on them would be wrong for most products.`} />
      <Card>
        <div className="controls">
          <Select label="Estimator" value={k} onChange={setK} options={[DML, NAIVE, PRED].map((x) => [x, x])} />
          <p className="caption" style={{ alignSelf: "end" }}>{k}: average error {err.toFixed(2)} across {P.length} products{k === DML ? `; ${pct(within)} of 95% intervals contain the truth` : ""}.</p>
        </div>
      </Card>
      <Card title={`${k} against the truth`} caption="One dot per product, coloured by category. On the dashed line is right; Double ML shows each product's 95% interval.">
        <EChart option={opt} height={460} />
      </Card>
      <p className="caption">Outside a synthetic dataset the truth is unknown. The Measure step shows how a store-level price test checks the estimate before the whole chain moves.</p>
    </>
  );
}

// --------------------------------------------------------------------------- Predict
function Predict() {
  const [prod, setProd] = useState(L.base[0].product);
  const [chg, setChg] = useState(5);
  const b = L.base.find((x) => x.product === prod)!;
  const est = L.prod.find((x) => x.key === prod)!;
  const el = e(est, DML), se = est.se;
  const ks = Array.from({ length: 81 }, (_, i) => 0.8 + i * 0.005);
  const mg = (elas: number, k: number) => (b.price * k - b.cost) * b.units * k ** elas;
  const k = 1 + chg / 100;
  const dm = mg(el, k) - mg(el, 1);
  const hq = useQuery<{ price: number; units: number; promo: number }>(
    `SELECT price, units, promo FROM ${GROC} WHERE product = '${prod}' AND units > 0`);
  const opt: Option = {
    grid: grid({ left: 72 }), legend: { ...legendBottom, data: [DML, "95% range", "Truth"] },
    tooltip: { trigger: "axis", valueFormatter: (v: number) => aud(v), axisPointer: { label: { formatter: (p: { value: number }) => `A$${p.value.toFixed(2)}` } } },
    xAxis: { type: "value", min: b.price * 0.8, max: b.price * 1.2, name: "Regular price", axisLabel: { formatter: (v: number) => `A$${v.toFixed(2)}` } },
    yAxis: { type: "value", name: "Margin a year", nameGap: 58, scale: true, axisLabel: { formatter: (v: number) => aud(v) } },
    series: [
      { type: "line", name: "_lo", stack: "r", stackStrategy: "all", data: ks.map((x) => [b.price * x, Math.min(mg(el - 1.96 * se, x), mg(el + 1.96 * se, x))]), symbol: "none", lineStyle: { opacity: 0 }, tooltip: { show: false }, silent: true },
      { type: "line", name: "95% range", stack: "r", stackStrategy: "all", data: ks.map((x) => [b.price * x, Math.abs(mg(el + 1.96 * se, x) - mg(el - 1.96 * se, x))]), symbol: "none", lineStyle: { opacity: 0 }, areaStyle: { color: "rgba(58,123,213,.16)" }, itemStyle: { color: "rgba(58,123,213,.4)" }, tooltip: { show: false } },
      { type: "line", name: DML, data: ks.map((x) => [b.price * x, mg(el, x)]), symbol: "none", lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model },
        markLine: { silent: true, symbol: "none", lineStyle: { color: T.grey, type: "dotted" }, label: { formatter: "today", color: T.text }, data: [{ xAxis: b.price }] } },
      { type: "line", name: "Truth", data: ks.map((x) => [b.price * x, mg(b.truth, x)]), symbol: "none", lineStyle: { color: T.ink, type: "dashed" }, itemStyle: { color: T.ink } },
      pick(b.price * k, mg(el, k), "Your price"),
    ],
  };
  const hOpt: Option | null = hq.rows && {
    grid: grid({ left: 56 }), legend: legendBottom,
    tooltip: { trigger: "item", formatter: (p: { value: number[] }) => `A$${(10 ** p.value[0]).toFixed(2)}: ${Math.round(10 ** p.value[1])} units` },
    xAxis: { type: "value", name: "Shelf price (log scale)", scale: true, axisLabel: { formatter: (v: number) => `A$${(10 ** v).toFixed(2)}` } },
    yAxis: { type: "value", name: "Units a store-week (log scale)", nameGap: 40, scale: true, axisLabel: { formatter: (v: number) => `${Math.round(10 ** v)}` } },
    series: [0, 1].map((pr) => ({
      type: "scatter", name: pr ? "Promotion weeks" : "Regular weeks", symbolSize: 4, large: true,
      itemStyle: { color: pr ? T.cone : T.model, opacity: pr ? 0.55 : 0.25 },
      data: hq.rows!.filter((r) => r.promo === pr).map((r) => [Math.log10(r.price), Math.log10(r.units)]),
    })),
  };
  return (
    <>
      <Card>
        <div className="controls">
          <Select label="Product" value={prod} onChange={setProd} options={L.base.map((x) => [x.product, `${x.product} (${x.category})`])} />
          <Slider label="Regular price change (%)" c={{ min: -20, max: 20, step: 1, value: 5 }} value={chg} onChange={setChg} unit="%" />
        </div>
      </Card>
      <Finding text={`${prod} (${b.category}): elasticity ${el.toFixed(2)} ± ${(1.96 * se).toFixed(2)}. A ${chg >= 0 ? "+" : ""}${chg}% price change moves units by about ${pct(k ** el - 1, 1)} and margin by ${aud(dm)} a year.`} />
      <Kpis items={[
        ["Elasticity", el.toFixed(2), `95% ${(el - 1.96 * se).toFixed(2)} to ${(el + 1.96 * se).toFixed(2)} · truth ${b.truth.toFixed(2)}`],
        ["New price", `A$${(b.price * k).toFixed(2)}`, `today A$${b.price.toFixed(2)}, cost A$${b.cost.toFixed(2)}`],
        ["Units a year", pct(k ** el - 1, 1), `of ${n(b.units)} regular-price units`],
        ["Margin a year", aud(dm), `truth says ${aud(mg(b.truth, k) - mg(b.truth, 1))}`],
      ]} />
      <div className="grid split">
        <Card title="Margin a year at each regular price" caption="Shaded: the 95% range of the estimate. Dashed: the truth. Computed in your browser from the elasticity.">
          <EChart option={opt} height={400} />
        </Card>
        <Card title="Why the raw data misleads" caption={`Every store-week of ${prod}. Promotion weeks sell more partly because they sit in peaks: a slope through these dots is not the elasticity.`}>
          {hOpt ? <EChart option={hOpt} height={360} /> : <Pending height={360} q={hq} />}
          <DuckNote q={hq} source="grocery_prices.parquet" />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Deploy and Measure
const sim = (col: string, v: unknown) => (col === "competitor_index" ? (v as number) * 0.95 : v);

function DeployStep() {
  return (
    <Deploy d={L.deploy} features={L.features} simulate={sim} sql={`SELECT * FROM 'model/pricing/deploy.parquet'`}
      curLabel="the last 13 weeks" />
  );
}

function Measure() {
  return (
    <Card title="The store price test" caption="Before the whole chain moves, half the stores take the new prices.">
      <Rows items={[
        ["Design", "20 stores take the new regular prices, 20 matched stores keep today's, for 8 weeks."],
        ["Reads", `Elasticity per category to about ±${(1.96 * L.se_test).toFixed(2)}, enough to tell staples from premium and to confirm the direction of every move.`],
        ["Then", "Roll out by category where the test agrees; re-estimate the rest with the test weeks in the data."],
      ]} />
    </Card>
  );
}

const STEPS: Record<string, () => React.ReactNode> = { Data, Explore, Features, Model, Evaluate, Predict, Deploy: DeployStep, Measure };

export default function PricingLab({ step }: { step: string }) {
  const S = STEPS[step];
  return S ? <div className="act"><S /></div> : null;
}

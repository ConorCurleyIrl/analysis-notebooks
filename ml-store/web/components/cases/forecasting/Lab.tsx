"use client";
// Forecasting, the practitioner lab: tab_forecast() in app.py on DuckDB-WASM. The daily bookings (raw) are queried
// live; the FY27 plan comes as one row a day with the models' fixed part (model/forecasting/plan.parquet), and
// ./model.ts rebuilds any scenario from it exactly: the planner, the bridge and the budget optimiser all run here.
import { useMemo, useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { grid, legendBottom, T } from "@/components/charts/theme";
import { waterfall } from "@/components/charts/waterfall";
import { Slider } from "@/components/act/kit";
import { Card, Finding, Rows } from "@/components/ui";
import { DataTable, DuckNote, Kpis, Pending, Toggle } from "@/components/lab/kit";
import Deploy from "@/components/lab/Deploy";
import c from "@/data/cases/forecasting.json";
import { aud, pct } from "@/lib/format";
import { useQuery } from "@/lib/useQuery";
import { BRIDGE, byMonth, handoffs, optimise, PLAN_ARGS, scenario, type Args, type Consts, type Model, type PlanRow } from "./model";

const L = c.lab!;
const TB = "'travelbooker_daily.parquet'";
const PLAN = "'model/forecasting/plan.parquet'";
const M = L.model as unknown as Model, K = L.consts as Consts;
const SEG_COL: Record<string, string> = { Returning: T.model, New: T.alt, Recovered: T.good };
const STACK = ["Returning", "New", "Recovered"];
const FY_ORDER = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"];
const m2 = (x: number) => `${(x / 1e6).toFixed(2)}m`;
const k0 = (x: number) => `${Math.round(x / 1e3).toLocaleString("en-AU")}k`;
const n0 = (x: number) => Math.round(x).toLocaleString("en-AU");
const sgn = (x: number, d = 1) => `${x >= 0 ? "+" : "−"}${pct(Math.abs(x), d)}`;
const sgnInt = (x: number, u = "%") => `${x >= 0 ? "+" : "−"}${Math.abs(Math.round(x))}${u}`;
const mAxis = { axisLabel: { formatter: (v: number) => `${(v / 1e3).toFixed(0)}k` } };

/** The plan rows, read once with DuckDB: 365 days, the input to every scenario. */
function usePlan() {
  return useQuery<PlanRow>(`SELECT * FROM ${PLAN} ORDER BY date`);
}

// --------------------------------------------------------------------------- Data
function Data() {
  const k = useQuery<{ b26: number; b25: number; active: number; spend: number; att: number }>(`
    SELECT sum(bookings) FILTER (fy = 2026) AS b26, sum(bookings) FILTER (fy = 2025) AS b25,
           arg_max(active_customers_k, date) FILTER (fy = 2026) AS active,
           sum(paid_search_k + brand_k + discount_k) FILTER (fy = 2026) * 1000 AS spend,
           sum(hotel_attach + insurance_attach + car_attach) FILTER (fy = 2026) / sum(bookings) FILTER (fy = 2026) AS att
    FROM ${TB}`);
  const sample = useQuery(`
    SELECT * FROM (SELECT strftime(date, '%Y-%m-%d') AS date, round(bookings)::INT AS bookings, round(new_bookings)::INT AS new,
                          round(returning_bookings)::INT AS returning, round(recovered_bookings)::INT AS recovered,
                          round(paid_search_k, 1) AS paid_search_k, round(brand_k, 1) AS brand_k, round(discount_k, 1) AS discount_k,
                          round(fare_index, 1) AS fare_index, round(route_index, 1) AS route_index,
                          round(active_customers_k)::INT AS active_customers_k, sale
                   FROM ${TB} WHERE bookings IS NOT NULL) USING SAMPLE reservoir(8 ROWS) REPEATABLE (3)
    ORDER BY date`);
  const r = k.rows?.[0];
  return (
    <>
      <Finding text="Five years of bookings split into new, returning and recovered customers, with every lever the business pulls recorded daily. FY27 rows hold the plan: budgets, sales, fares, routes, no bookings." />
      {r ? (
        <Kpis items={[
          ["FY26 flight bookings", m2(r.b26), `${sgn(r.b26 / r.b25 - 1)} on FY25`],
          ["Active customers", `${n0(r.active)}k`, "booked in the last 12 months"],
          ["Marketing and discounts", aud(r.spend), "FY26 spend"],
          ["Attachments per booking", r.att.toFixed(2), "hotel, insurance and car hire"],
        ]} />
      ) : <Pending height={96} q={k} />}
      <div className="grid split">
        <Card title="A sample of the data" caption="One row a day, drawn by DuckDB. The plan columns (not shown) hold the FY26 plan as set in June 2025, so plan and actual can be compared.">
          {sample.rows ? <DataTable rows={sample.rows as Record<string, unknown>[]} /> : <Pending height={300} q={sample} />}
          <DuckNote q={sample} source={`${TB.slice(1, -1)} (reservoir sample, seed 3)`} />
        </Card>
        <Card title="The planning questions, and the data behind each">
          <Rows items={[
            ["Q1 Base", "Calendar, seasonality, trend, active customers"],
            ["Q2 Incremental", "Paid search, brand and discount spend; new, returning, recovered"],
            ["Q3 Price pressure", "Airfare index"],
            ["Q4 Supply", "Route capacity index: closures and new routes"],
            ["Q5 Initiatives", "Launch calendar; size from A/B tests, not the model"],
            ["Q6 Attachments", "Hotel, insurance and car hire per booking"],
            ["Q7 Margin", "Fare, commission, booking fee, attachment margins"],
          ]} />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Explore
function Explore() {
  const y = useQuery<{ fy: number; m: number; b: number }>(`
    SELECT fy, month(date)::INT AS m, sum(bookings) AS b FROM ${TB} WHERE bookings IS NOT NULL GROUP BY ALL ORDER BY fy, m`);
  const s = useQuery<{ fy: number; New: number; Returning: number; Recovered: number }>(`
    SELECT fy, sum(new_bookings) AS New, sum(returning_bookings) AS Returning, sum(recovered_bookings) AS Recovered
    FROM ${TB} WHERE bookings IS NOT NULL GROUP BY fy ORDER BY fy`);
  const fys = [...new Set((y.rows ?? []).map((r) => r.fy))];
  const shades = ["#c9cdb4", "#b5bb9c", "#a9c6ee", "#7fa6dd"];
  const yOpt: Option | null = y.rows && {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: (v: number) => n0(v) },
    xAxis: { type: "category", data: FY_ORDER, boundaryGap: false },
    yAxis: { type: "value", name: "Bookings a month", nameGap: 44, ...mAxis },
    series: fys.map((fy, i) => ({
      type: "line", name: `FY${fy % 100}`, symbol: "none",
      lineStyle: { width: fy === 2026 ? 3 : 1.5, color: fy === 2026 ? T.model : shades[i % 4] },
      itemStyle: { color: fy === 2026 ? T.model : shades[i % 4] }, z: fy === 2026 ? 5 : 2,
      data: FY_ORDER.map((_, j) => y.rows!.find((r) => r.fy === fy && r.m === ((j + 6) % 12) + 1)?.b ?? null),
    })),
  };
  const sOpt: Option | null = s.rows && {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => n0(v) },
    xAxis: { type: "category", data: s.rows.map((r) => `FY${r.fy % 100}`) },
    yAxis: { type: "value", name: "Bookings", nameGap: 44, axisLabel: { formatter: (v: number) => `${(v / 1e6).toFixed(1)}m` } },
    series: STACK.map((k) => ({ type: "bar", name: k, stack: "s", itemStyle: { color: SEG_COL[k] }, barWidth: "56%",
      data: s.rows!.map((r) => r[k as "New"]) })),
  };
  return (
    <>
      <Finding text="Bookings peak every January and dip before Christmas. Growth is uneven: FY24 fell when fares jumped and a route closed. Returning customers are the largest group, new customers the fastest to respond to marketing." />
      <div className="grid">
        <Card title="Every year peaks in January" caption="Monthly bookings by financial year.">
          {yOpt ? <EChart option={yOpt} height={360} /> : <Pending height={360} q={y} />}
          <DuckNote q={y} source="five years of daily bookings" />
        </Card>
        <Card title="Returning customers are the base; new customers drive growth" caption="Bookings by customer type and financial year.">
          {sOpt ? <EChart option={sOpt} height={360} /> : <Pending height={360} q={s} />}
          <DuckNote q={s} source="five years of daily bookings" />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Features
function Features() {
  const cv = L.curve;
  const opt: Option = {
    grid: grid({ left: 64, legend: false }),
    tooltip: { trigger: "axis", formatter: (p: { value: number[] }[]) => `A$${p[0].value[0]}k a day: +${n0(p[0].value[1])} bookings a day` },
    xAxis: { type: "value", name: "Paid search a day (A$k)", nameLocation: "middle", nameGap: 30, max: 80 },
    yAxis: { type: "value", name: "Extra bookings a day", nameGap: 48 },
    series: [{ type: "line", data: cv.spend.map((x, i) => [x, cv.extra[i]]), symbol: "none", smooth: false,
      lineStyle: { color: T.model, width: 3 }, areaStyle: { color: "rgba(58,123,213,.10)" },
      markLine: { silent: true, symbol: "none", lineStyle: { color: T.grey, type: "dashed" },
        label: { formatter: "FY26 average", color: T.text }, data: [{ xAxis: cv.fy26_mean }] } }],
  };
  return (
    <>
      <Finding text="Every planning question becomes one term in an additive model: seasonality, trend, customers, each lever with diminishing returns, fares and routes. That is what lets the forecast be split by driver and add up." />
      <div className="grid split">
        <Card title="From question to model term">
          <DataTable rows={[
            { Driver: "Seasonality", "How it enters": "SplineTransformer, periodic over the year", Q: "Q1" },
            { Driver: "Weekday, sales", "How it enters": "OneHotEncoder", Q: "Q1" },
            { Driver: "Trend, holidays, pay later", "How it enters": "passthrough", Q: "Q1" },
            { Driver: "Active customers", "How it enters": "log, FunctionTransformer", Q: "Q1" },
            { Driver: "Paid search, discounts", "How it enters": "log(1 + spend): diminishing returns", Q: "Q2" },
            { Driver: "Search × discount", "How it enters": "the two together, split out in the bridge", Q: "Q2" },
            { Driver: "Brand", "How it enters": "spend with carry-over (10-day half-life)", Q: "Q2" },
            { Driver: "Airfares", "How it enters": "log of the index: an elasticity", Q: "Q3" },
            { Driver: "Routes", "How it enters": "log of capacity", Q: "Q4" },
          ]} />
        </Card>
        <Card title="Each extra dollar of paid search buys less" caption="Extra bookings a day from paid search on a typical FY26 day, by daily budget.">
          <EChart option={opt} height={330} />
        </Card>
      </div>
      <Card title="The model for one customer type" caption="The same pipeline is fitted for new, returning and recovered customers; the plan adds the three.">
        <div className="pipe">
          <div className="pipe-box">ColumnTransformer
            {[["season", "SplineTransformer(n_knots=13, periodic) on doy"], ["calendar", "OneHotEncoder(drop='first') on dow, sale"],
              ["events", "passthrough: holidays, t, pay_later"], ["customers", "log: active_customers_k"],
              ["spend", "log1p: paid_search_k, discount_k"], ["brand", "StandardScaler(with_mean=False): brand_adstock"],
              ["market", "log: fare_index, route_index"]].map(([nm, tr]) => (
              <div className="pipe-row" key={nm}><span>{nm}</span><b>{tr}</b></div>
            ))}
          </div>
          <div className="pipe-arrow">→</div>
          <div className="pipe-box">PoissonRegressor(alpha={L.alpha.toExponential(0)})
            <div className="pipe-row"><span>link</span><b>log: the terms add on the log scale</b></div>
          </div>
        </div>
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Model
function Model() {
  const e = L.fy_err as Record<string, number[]>;
  const avg = (k: string) => e[k].reduce((a, x) => a + Math.abs(x), 0) / e[k].length;
  const cols: [string, string][] = [[L.glm, T.model], [L.boost, T.alt], [L.naive, T.grey]];
  const opt: Option = {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => sgn(v) },
    xAxis: { type: "category", data: ["FY24", "FY25", "FY26"] },
    yAxis: { type: "value", name: "Forecast ÷ actual − 1", nameGap: 44, axisLabel: { formatter: (v: number) => sgn(v, 0) } },
    series: cols.map(([k, col]) => ({ type: "bar", name: k, data: e[k], itemStyle: { color: col, borderRadius: 3 } })),
  };
  return (
    <>
      <Finding text={`The additive model plans a year with an average ${pct(avg(L.glm), 1)} error on the 12-month total, against ${pct(avg(L.naive), 1)} for last year plus growth. Boosting on its residuals adds little, so the plan uses the model that can be split by driver.`} />
      <Kpis items={[
        ["Additive model", pct(avg(L.glm), 1), "average error, 12-month total"],
        ["+ boosting on residuals", pct(avg(L.boost), 1), "accuracy check"],
        ["Last year plus growth", pct(avg(L.naive), 1), "the baseline"],
        ["Penalty chosen", L.alpha.toExponential(0), "GridSearchCV on yearly folds"],
      ]} />
      <div className="grid">
        <Card title="Error on the 12-month total, year by year" caption="Each year planned with only the years before it, using that year's actual inputs.">
          <EChart option={opt} height={340} />
        </Card>
        <Card title="What each customer type responds to" caption="Bookings change for a 10% rise in each driver, FY26 average day.">
          <DataTable rows={L.response} cols={[{ key: "driver", label: "Driver" },
            ...L.segments.map((s) => ({ key: s as "New", num: true, fmt: (v: never) => sgn(v as number) }))]} />
          <p className="caption">Discounts move returning and recovered customers most; paid search moves new customers. Every type books less when fares rise, new customers most.</p>
        </Card>
      </div>
      <Card title="Choosing the penalty" caption="GridSearchCV with each financial year as a test fold; the score is −MAPE.">
        <DataTable rows={L.cv} cols={[{ key: "alpha", num: true, fmt: (v: never) => (v as number).toExponential(0) }, { key: "score", label: "Mean score (−MAPE)", num: true, fmt: (v: never) => (v as number).toFixed(4) },
          { key: "sd", label: "Std", num: true, fmt: (v: never) => (v as number).toFixed(4) }]} />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Evaluate
function Evaluate() {
  const lc = useQuery<{ disc: number; search: number }>(`
    SELECT sum(discount_code_bookings) AS disc, sum(paid_search_click_bookings) AS search FROM ${TB} WHERE fy = 2026`);
  const b = L.backtest, [lo, hi] = L.band;
  const fy26 = L.fy_err[L.glm as keyof typeof L.fy_err][2];
  const band = (k: number) => b.map((r) => r.glm * k);
  const opt: Option = {
    grid: grid({ left: 56 }), legend: { ...legendBottom, data: ["80% range", "Actual", L.glm, L.naive] },
    tooltip: { trigger: "axis", valueFormatter: (v: number) => n0(v) },
    xAxis: { type: "category", data: b.map((r) => r.month), boundaryGap: false },
    yAxis: { type: "value", name: "Bookings a month", nameGap: 44, scale: true, ...mAxis },
    series: [
      { type: "line", name: "_lo", stack: "band", stackStrategy: "all", data: band(lo), symbol: "none", lineStyle: { opacity: 0 }, tooltip: { show: false }, silent: true },
      { type: "line", name: "80% range", stack: "band", stackStrategy: "all", data: b.map((r) => r.glm * (hi - lo)), symbol: "none",
        lineStyle: { opacity: 0 }, areaStyle: { color: "rgba(58,123,213,.16)" }, itemStyle: { color: "rgba(58,123,213,.4)" }, tooltip: { show: false } },
      { type: "line", name: "Actual", data: b.map((r) => r.actual), symbol: "circle", symbolSize: 5, lineStyle: { color: T.ink, width: 2.5 }, itemStyle: { color: T.ink } },
      { type: "line", name: L.glm, data: b.map((r) => r.glm), symbol: "none", lineStyle: { color: T.model, width: 2.5 }, itemStyle: { color: T.model } },
      { type: "line", name: L.naive, data: b.map((r) => r.naive), symbol: "none", lineStyle: { color: T.grey, type: "dotted", width: 2 }, itemStyle: { color: T.grey } },
    ],
  };
  const r = lc.rows?.[0];
  const aOpt: Option | null = r ? {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => n0(v) },
    xAxis: { type: "category", data: ["Discounts", "Paid search"] },
    yAxis: { type: "value", name: "FY26 bookings", nameGap: 44, ...mAxis },
    series: [
      { type: "bar", name: "Last-click credit", data: [r.disc, r.search], itemStyle: { color: "#c9cdb4", borderRadius: [4, 4, 0, 0] } },
      { type: "bar", name: "Added (model)", data: [L.added.discounts, L.added.search], itemStyle: { color: T.model, borderRadius: [4, 4, 0, 0] } },
    ],
  } : null;
  return (
    <>
      <Finding text={`Planned from June 2025, FY26 lands within ${pct(Math.abs(fy26), 1)} on the 12-month total.${r ? ` Last-click attribution credits discount codes with ${k0(r.disc)} bookings; the model finds ${k0(L.added.discounts)} that discounts actually added.` : ""}`} />
      <Kpis items={[
        ["FY26 12-month total", sgn(fy26), "forecast against actual"],
        ["Monthly error", pct(L.mon_err[L.glm as keyof typeof L.mon_err], 1), "average over three backtest years"],
        ["Months inside the 80% range", pct(L.inside), "by construction from the backtests"],
        ["Last year plus growth", pct(L.mon_err[L.naive as keyof typeof L.mon_err], 1), "monthly error, the baseline"],
      ]} />
      <div className="grid split">
        <Card title="FY26, planned a year ahead, against what happened" caption="Model trained to June 2025, run on FY26's inputs.">
          <EChart option={opt} height={380} />
        </Card>
        <Card title="Last-click attribution over-credits discounts" caption="FY26 bookings credited by last click (a live query), against bookings the model says each lever added.">
          {aOpt ? <EChart option={aOpt} height={340} /> : <Pending height={340} q={lc} />}
          <DuckNote q={lc} source="FY26 daily bookings" />
          <p className="caption">A discount code is used by many people who would have booked anyway. Only a spend hold-out or a regional test proves the split; the model&apos;s estimate is the starting point.</p>
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Predict
function Predict() {
  const q = usePlan();
  const sc = useMemo(() => q.rows && scenario(q.rows, M, K, PLAN_ARGS), [q.rows]);
  if (!q.rows || !sc) return <Pending height={480} q={q} />;
  const rows = q.rows, [lo, hi] = L.band, [rlo, rhi] = L.fy_range;
  const months = byMonth(rows, sc.daily.forecast);
  const att = byMonth(rows, sc.daily.attach), mg = byMonth(rows, sc.daily.margin);
  const segs = Object.fromEntries(STACK.map((s) => [s, byMonth(rows, sc.daily.seg[s])]));
  const attTot = sc.daily.attach.reduce((a, x) => a + x, 0);
  const x = months.map((m) => m.month);
  const opt: Option = {
    grid: grid({ left: 56 }), legend: { ...legendBottom, data: [...STACK, "80% range"] },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => n0(v) },
    xAxis: { type: "category", data: x },
    yAxis: { type: "value", name: "Bookings a month", nameGap: 44, ...mAxis },
    series: [
      ...STACK.map((s) => ({ type: "bar", name: s, stack: "s", barWidth: "62%", itemStyle: { color: SEG_COL[s] }, data: segs[s].map((m) => m.value) })),
      ...[hi, lo].map((k, i) => ({ type: "line", name: "80% range", data: months.map((m) => m.value * k), symbol: "none",
        lineStyle: { color: T.ink, type: "dotted", width: 1.2 }, itemStyle: { color: T.ink }, ...(i ? { tooltip: { show: false } } : {}) })),
    ],
  };
  const table = months.map((m, i) => ({ Month: m.month, Bookings: m.value, Attachments: att[i].value, Margin: mg[i].value }));
  return (
    <>
      <Finding text={`FY27 plan: ${m2(sc.bookings)} flight bookings (${sgn(sc.bookings / L.fy26_actual - 1)} on FY26), 80% range ${m2(rlo)} to ${m2(rhi)}. ${k0(attTot)} attachments and ${aud(sc.margin)} margin. January is the biggest month.`} />
      <Kpis items={[
        ["FY27 flight bookings", m2(sc.bookings), `80% range ${m2(rlo)}–${m2(rhi)}`],
        ["Change on FY26", sgn(sc.bookings / L.fy26_actual - 1), `FY26 ${m2(L.fy26_actual)}`],
        ["Attachments", k0(attTot), `${(attTot / sc.bookings).toFixed(2)} per booking`],
        ["Margin", aud(sc.margin), "flights and attachments, before marketing"],
      ]} />
      <div className="grid split">
        <Card title="January carries the year" caption="FY27 bookings a month by customer type, with the 80% range. Rebuilt in your browser from the plan rows.">
          <EChart option={opt} height={400} />
          <DuckNote q={q} source={`${PLAN.slice(1, -1)}, then 3 models × 365 days in TypeScript`} />
        </Card>
        <Card title="The monthly plan" caption="What Finance loads as targets.">
          <DataTable rows={table} max={430} cols={[{ key: "Month" },
            { key: "Bookings", num: true, fmt: (v: never) => n0(v) }, { key: "Attachments", num: true, fmt: (v: never) => n0(v) },
            { key: "Margin", num: true, fmt: (v: never) => aud(v) }]} />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Act: the planner, live
const PRESETS: [string, Partial<Args>][] = [
  ["The FY27 plan", {}],
  ["Best budget split", {}], // filled from the optimiser below
  ["Cut brand by half", { brand: -50 }],
  ["Airfares 5 points higher", { fare: 5 }],
  ["No route changes", { routes: false }],
  ["No fare alerts launch", { init: false }],
];

function Act() {
  const q = usePlan();
  const [a, setA] = useState<Args>(PLAN_ARGS);
  const set = <k extends keyof Args>(k: k) => (v: Args[k]) => setA((x) => ({ ...x, [k]: v }));
  const rows = q.rows;
  const t0 = typeof performance !== "undefined" ? performance.now() : 0;
  const plan = useMemo(() => rows && scenario(rows, M, K, PLAN_ARGS), [rows]);
  const sc = useMemo(() => rows && scenario(rows, M, K, a), [rows, a]);
  const ms = typeof performance !== "undefined" ? performance.now() - t0 : 0;
  const opt = useMemo(() => {
    if (!rows) return null;
    const s0 = performance.now();
    return { ...optimise(rows, M, K, a.fare, a.routes), ms: performance.now() - s0 };
  }, [rows, a.fare, a.routes]);
  const h = useMemo(() => rows && sc && handoffs(rows, M, K, a, sc), [rows, sc, a]);
  if (!rows || !sc || !plan || !opt || !h) return <Pending height={560} q={q} />;
  const split = { search: opt.search, brand: opt.brand, discount: Math.round(opt.discount * 10) / 10 };
  const preset = (p: Partial<Args>, i: number) => setA({ ...PLAN_ARGS, ...(i === 1 ? split : p) });
  const steps = BRIDGE.map((k) => ({ name: k === "Base" ? "Base (Q1)" : k, value: sc.bridge[k] }));
  return (
    <>
      <div className="seg" role="tablist" aria-label="Start from">
        {PRESETS.map(([name, p], i) => <button key={name} role="tab" aria-selected={false} onClick={() => preset(p, i)}>{name}</button>)}
      </div>
      <Card>
        <div className="controls">
          <Slider label="Paid search budget (%)" c={{ min: -50, max: 50, step: 5, value: a.search }} value={a.search} onChange={set("search")} unit="%" />
          <Slider label="Brand budget (%)" c={{ min: -100, max: 50, step: 10, value: a.brand }} value={a.brand} onChange={set("brand")} unit="%" />
          <Slider label="Discount budget (%)" c={{ min: -100, max: 100, step: 2, value: a.discount }} value={a.discount} onChange={set("discount")} unit="%" />
          <Slider label="Airfares, points above plan" c={{ min: -5, max: 10, step: 1, value: a.fare }} value={a.fare} onChange={set("fare")} />
        </div>
        <div className="controls">
          <Toggle label="Planned route changes" on={a.routes} onChange={set("routes")} />
          <Toggle label="Fare alerts launch (Oct)" on={a.init} onChange={set("init")} />
          <Slider label="Fare alerts uplift from the A/B test (%)" c={{ min: 0, max: 5, step: 0.5, value: a.init_size }} value={a.init_size} onChange={set("init_size")} unit="%" />
        </div>
        <p className="caption">Each move re-runs three Poisson models over 365 days and splits the result by driver, in your browser ({ms.toFixed(1)} ms).</p>
      </Card>
      <Finding text={`This plan: ${m2(sc.bookings)} bookings and ${aud(sc.contribution)} contribution after marketing. The base, before any lever, is ${m2(sc.bridge.Base)}. Moving the same budget to paid search ${sgnInt(opt.search)}, brand ${sgnInt(opt.brand)} and discounts ${sgnInt(opt.discount)} would add about ${aud(opt.gain)}.`} />
      <Kpis items={[
        ["FY27 bookings", m2(sc.bookings), `${sgn(sc.bookings / plan.bookings - 1)} on the plan`],
        ["Margin", aud(sc.margin), "flights and attachments"],
        ["Marketing and discounts", aud(sc.spend), "this scenario"],
        ["Contribution after marketing", aud(sc.contribution), `${sc.contribution >= plan.contribution ? "+" : ""}${aud(sc.contribution - plan.contribution)} against the plan`],
      ]} />
      <div className="grid split">
        <Card title="From base to forecast: what each driver adds"
          caption="FY27 flight bookings. Price pressure is against FY26 fares; route changes against FY26 capacity; new initiatives are an A/B-test assumption, not model output.">
          <EChart option={waterfall(steps, "FY27 forecast")} height={400} />
        </Card>
        <Card title="The budget split that earns most" caption={`Same total marketing and discount spend, reallocated: ${11 * 11} splits searched in ${opt.ms.toFixed(0)} ms, at these fares and routes.`}>
          <Rows items={[["Paid search", sgnInt(opt.search)], ["Brand", sgnInt(opt.brand)], ["Discounts", sgnInt(opt.discount)]]} />
          <p className="problem" style={{ fontSize: 14 }}>
            Contribution rises by <b>{aud(opt.gain)}</b> a year. Each lever moves at most 50%: beyond what history has seen,
            the estimates are guesses. Test the shift in a few regions before moving the whole budget.
          </p>
          <button className="button primary" onClick={() => setA((x) => ({ ...x, ...split }))}>Apply this split</button>
        </Card>
      </div>
      <Card title="What the plan hands to other teams" caption="The forecast is an input to these decisions. Worked out for the scenario above.">
        <Rows items={[
          ["Rostering", `Contact centre: ${n0(h.peakHours)} agent hours in ${h.peakMonth}, the peak month, against ${n0(h.quietHours)} in the quietest.`],
          ["Pricing", `One index point higher on airfares costs about ${k0(h.perFarePoint)} bookings a year: the sensitivity pricing decisions start from.`],
          ["Budgets", `Monthly bookings, attachment and margin targets for Finance: ${aud(sc.margin)} margin for the year.`],
          ["Marketing calendar", `Paid search earns most per dollar in ${h.bestMonths.join(", ")}: weight the always-on budget there.`],
          ["Market changes", "Re-run monthly with actual fares, routes and spend; the bridge shows which driver moved."],
          ["Targets by lever", `Paid search should add ${k0(sc.bridge["Paid search"])} bookings, discounts ${k0(sc.bridge.Discounts)} and brand ${k0(sc.bridge.Brand)}: the expectations each team is measured against.`],
        ]} />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Deploy and Measure
const sim = (col: string, v: unknown) => (col === "paid_search_k" ? (v as number) * 0.7 : v);

function DeployStep() {
  return (
    <Deploy d={L.deploy} features={L.features} simulate={sim} sql={`SELECT * FROM 'model/forecasting/deploy.parquet'`}
      curLabel="the FY27 plan inputs" refLabel="FY26 (the trend and the planned fare and route changes are meant to move)" />
  );
}

function Measure() {
  const v = L.variance;
  const actual = v.reduce((t, x) => t + x.bookings, 0);
  const steps = v.slice(1, -1);
  const big = steps.reduce((x, y) => (Math.abs(y.bookings) > Math.abs(x.bookings) ? y : x));
  return (
    <>
      <Finding text={`FY26 finished ${sgn(actual / v[0].bookings - 1)} against the plan set in June 2025. The biggest driver was ${big.step.toLowerCase()} (${big.bookings >= 0 ? "+" : "−"}${k0(Math.abs(big.bookings))} bookings): a variance the business can act on, because it names the lever.`} />
      <Card title="FY26: from plan to actual, by driver" caption="Each step swaps one input from its plan value to what actually happened. The axis does not start at zero.">
        <EChart option={waterfall(v.map((x) => ({ name: x.step, value: x.bookings })), "FY26 actual", { zoom: true })} height={400} />
      </Card>
    </>
  );
}

const STEPS: Record<string, () => React.ReactNode> = { Data, Explore, Features, Model, Evaluate, Predict, Act, Deploy: DeployStep, Measure };

export default function ForecastingLab({ step }: { step: string }) {
  const S = STEPS[step];
  return S ? <div className="act"><S /></div> : null;
}

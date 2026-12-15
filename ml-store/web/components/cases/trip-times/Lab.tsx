"use client";
// Trip times, the practitioner lab: tab_trips() in app.py on DuckDB-WASM. The NYC files are 120 MB, so the browser
// gets what each step needs, written by ../export_data.py: a 150,000-trip January sample, every route's January
// count, the zone names, the encoder's shrinkage, and for Predict the three quantile models scored on the busiest
// routes × 7 days × 24 hours (grid/trips.parquet, sorted by route so one lookup reads one small row group).
import { useEffect, useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { fmtPct, grid, legendBottom, pick, T } from "@/components/charts/theme";
import { Slider } from "@/components/act/kit";
import { Card, Finding } from "@/components/ui";
import { DataTable, DuckNote, Kpis, Pending, Select } from "@/components/lab/kit";
import Deploy from "@/components/lab/Deploy";
import c from "@/data/cases/trip-times.json";
import { pct } from "@/lib/format";
import { useQuery } from "@/lib/useQuery";

const L = c.lab!;
const JAN = "'model/trips/jan.parquet'", ROUTES = "'model/trips/routes.parquet'";
const ZONES = "'model/trips/zones.parquet'", SHRINK = "'model/trips/shrink.parquet'", GRID = "'grid/trips.parquet'";
const n0 = (x: number) => Math.round(x).toLocaleString("en-AU");
const label = (a: string) => `${a}.zone || ' (' || ${a}.borough || ')'`;

// --------------------------------------------------------------------------- Data
function Data() {
  const sample = useQuery(`
    SELECT ${label("zp")} AS pickup, ${label("zd")} AS dropoff, j.hour, j.dow, j.minutes
    FROM (FROM ${JAN} USING SAMPLE reservoir(8 ROWS) REPEATABLE (1)) j
    JOIN ${ZONES} zp ON zp.id = j.pu JOIN ${ZONES} zd ON zd.id = j.dz ORDER BY j.minutes`);
  const busy = useQuery<{ pickup: string; dropoff: string; trips: number }>(`
    SELECT zp.zone AS pickup, zd.zone AS dropoff, r.n AS trips FROM ${ROUTES} r
    JOIN ${ZONES} zp ON zp.id = r.pu JOIN ${ZONES} zd ON zd.id = r.dz ORDER BY r.n DESC LIMIT 8`);
  return (
    <>
      <Finding text="Distance is left out on purpose. The quote is made before pickup, from the route and the time of day alone." />
      <Kpis items={[
        ["January trips", n0(L.n_jan), "training sample of 3.5 million"],
        ["February trips", n0(L.n_feb), "test sample, the next month"],
        ["Zones", String(L.n_zones), "official taxi zones"],
        ["Routes seen", n0(L.n_pairs), "pickup–dropoff pairs in January"],
      ]} />
      <div className="grid split">
        <Card title="A sample of the data" caption="Drawn by DuckDB from a January sample and joined to the zone names. Distance is not a column: it is not known exactly at quote time.">
          {sample.rows ? <DataTable rows={sample.rows as Record<string, unknown>[]} /> : <Pending height={300} q={sample} />}
          <DuckNote q={sample} source={`${n0(L.n_sample)} January trips (reservoir sample, seed 1)`} />
        </Card>
        <Card title="The busiest routes" caption="January trips on each pickup–dropoff pair, every trip counted.">
          {busy.rows ? <DataTable rows={busy.rows} cols={[{ key: "pickup", label: "Pickup" }, { key: "dropoff", label: "Dropoff" },
            { key: "trips", label: "Trips", num: true, fmt: (v: never) => n0(v) }]} /> : <Pending height={300} q={busy} />}
          <DuckNote q={busy} source={`${n0(L.n_pairs)} routes`} />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Explore
const BANDS = ["1 trip", "2–9", "10–99", "100+"];

function Explore() {
  const h = useQuery<{ kind: string; hour: number; minutes: number; trips: number }>(`
    SELECT CASE WHEN dow >= 5 THEN 'Weekend' ELSE 'Weekday' END AS kind, hour::INT AS hour,
           median(minutes) AS minutes, count(*)::INT AS trips FROM ${JAN} GROUP BY ALL ORDER BY ALL`);
  const b = useQuery<{ band: string; routes: number; trips: number }>(`
    SELECT CASE WHEN n = 1 THEN '1 trip' WHEN n < 10 THEN '2–9' WHEN n < 100 THEN '10–99' ELSE '100+' END AS band,
           count(*)::INT AS routes, sum(n)::INT AS trips FROM ${ROUTES} GROUP BY ALL`);
  const hOpt: Option | null = h.rows && {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: (v: number) => `${v.toFixed(1)} min` },
    xAxis: { type: "category", data: [...Array(24).keys()], name: "Pickup hour", nameLocation: "middle", nameGap: 28, boundaryGap: false },
    yAxis: { type: "value", name: "Median minutes", nameGap: 40 },
    series: [["Weekday", T.model], ["Weekend", T.grey]].map(([k, col]) => ({
      type: "line", name: k, symbol: "none", lineStyle: { color: col, width: 3 }, itemStyle: { color: col },
      data: h.rows!.filter((r) => r.kind === k).map((r) => r.minutes) })),
  };
  const rows = b.rows ? BANDS.map((k) => b.rows!.find((r) => r.band === k)!) : null;
  const tot = rows && { routes: rows.reduce((a, r) => a + r.routes, 0), trips: rows.reduce((a, r) => a + r.trips, 0) };
  const bOpt: Option | null = rows && tot && {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => pct(v, 1) },
    xAxis: { type: "category", data: BANDS, name: "January trips on the route", nameLocation: "middle", nameGap: 28 },
    yAxis: { type: "value", axisLabel: { formatter: fmtPct() } },
    series: [
      { type: "bar", name: "Share of routes", data: rows.map((r) => r.routes / tot.routes), itemStyle: { color: T.modelSoft, borderRadius: [4, 4, 0, 0] } },
      { type: "bar", name: "Share of trips", data: rows.map((r) => r.trips / tot.trips), itemStyle: { color: T.model, borderRadius: [4, 4, 0, 0] } },
    ],
  };
  return (
    <>
      <Finding text="Trips take longest in the afternoon, and most routes have only a handful of trips, so a lookup table is often guessing." />
      <div className="grid">
        <Card title="Trips take longest in the afternoon peak" caption="Median trip time by pickup hour. The afternoon peak is the quote to get right.">
          {hOpt ? <EChart option={hOpt} height={360} /> : <Pending height={360} q={h} />}
          <DuckNote q={h} source={`${n0(L.n_sample)} January trips`} />
        </Card>
        <Card title="Most routes are rare" caption={rows && tot ? `${pct(rows[0].routes / tot.routes)} of routes were seen once: a lookup table has nothing to go on. Target encoding shrinks them toward their zones.` : ""}>
          {bOpt ? <EChart option={bOpt} height={360} /> : <Pending height={360} q={b} />}
          <DuckNote q={b} source={`every January route (${n0(L.n_pairs)})`} />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Features
function Features() {
  const sh = useQuery<{ mean: number; encoded: number; n: number }>(`SELECT mean, encoded, n FROM ${SHRINK}`);
  const pm = [...L.pu_means].reverse();
  const pOpt: Option = {
    grid: { left: 250, right: 24, top: 10, bottom: 40 },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => `${v.toFixed(1)} min` },
    xAxis: { type: "value", name: "Encoded minutes", nameLocation: "middle", nameGap: 26 },
    yAxis: { type: "category", data: pm.map((x) => x.zone), axisLabel: { width: 236, overflow: "truncate" } },
    series: [{ type: "bar", data: pm.map((x, i) => ({ value: x.minutes, itemStyle: { color: i >= 7 ? T.bad : T.good } })), barWidth: "62%" }],
  };
  const sOpt: Option | null = sh.rows && {
    grid: grid({ left: 56 }), legend: legendBottom,
    tooltip: { trigger: "item", formatter: (p: { value: number[] }) => `raw ${p.value[0].toFixed(1)} → encoded ${p.value[1].toFixed(1)} min (${p.value[2]} trips)` },
    xAxis: { type: "value", min: 0, max: 90, name: "Raw January average (minutes)", nameLocation: "middle", nameGap: 28 },
    yAxis: { type: "value", min: 0, max: 90, name: "Encoded value (minutes)", nameGap: 40 },
    series: [
      ...([["Fewer than 10 trips", (n: number) => n < 10, T.alt], ["10 or more trips", (n: number) => n >= 10, T.model]] as const).map(([nm, f, col]) => ({
        type: "scatter", name: nm, symbolSize: 4, large: true, itemStyle: { color: col, opacity: 0.45 },
        data: sh.rows!.filter((r) => f(r.n)).map((r) => [r.mean, r.encoded, r.n]) })),
      { type: "line", name: "No shrinkage", data: [[0, 0], [90, 90]], symbol: "none", silent: true, lineStyle: { color: T.grey, type: "dashed" }, itemStyle: { color: T.grey } },
    ],
  };
  return (
    <>
      <Finding text="Rare routes borrow from their pickup and dropoff zones, so a route seen twice still gets a sensible estimate." />
      <div className="grid split">
        <Card title="Choices that keep it honest">
          <ul className="list">
            <li><b>Quote-time features only:</b> pickup zone, dropoff zone, route, hour and weekday.</li>
            <li><b>A route feature:</b> pickup and dropoff joined into one category, so the model can learn routes as well as zones.</li>
            <li><b>Target encoding with cross-fitting:</b> each zone and route becomes a shrunk mean trip time; internal <code>KFold</code> means no trip sees its own duration.</li>
            <li><b>Next-month test:</b> train on January, test on February, as it would be deployed.</li>
            <li><b>Cleaning:</b> trips under 1 or over 180 minutes removed.</li>
          </ul>
        </Card>
        <Card title="The pipeline (median model)" caption="The same pipeline is fitted at the 0.1, 0.5 and 0.9 quantiles.">
          <div className="pipe">
            <div className="pipe-box">ColumnTransformer
              <div className="pipe-row"><span>route</span><b>TargetEncoder(cv=KFold(5)) on pu, do, pair</b></div>
              <div className="pipe-row"><span>remainder</span><b>passthrough: hour, dow</b></div>
            </div>
            <div className="pipe-arrow">→</div>
            <div className="pipe-box">HistGradientBoostingRegressor
              <div className="pipe-row"><span>loss</span><b>quantile, q = 0.1 · 0.5 · 0.9</b></div>
            </div>
          </div>
        </Card>
      </div>
      <div className="grid">
        <Card title="The encoder separates slow pickup zones from quick ones" caption="Encoded value (shrunk mean minutes) for the slowest and quickest pickup zones.">
          <EChart option={pOpt} height={420} />
        </Card>
        <Card title="Shrinkage: rare routes borrow from their zones" caption="Each dot is a route: January's raw average against the encoded value. Routes seen a few times are pulled toward the overall mean; busy routes keep their own.">
          {sOpt ? <EChart option={sOpt} height={420} /> : <Pending height={420} q={sh} />}
          <DuckNote q={sh} source="6,000 routes" />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Model
function Model() {
  const [dummy, lin, hgb] = L.cands, lc = L.lc;
  const cOpt: Option = {
    grid: { left: 210, right: 40, top: 10, bottom: 44 },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => `${v.toFixed(2)} min` },
    xAxis: { type: "value", name: "Validation MAE, minutes (lower is better)", nameLocation: "middle", nameGap: 28 },
    yAxis: { type: "category", data: L.cands.map((x) => x.name), axisLabel: { width: 196, overflow: "break" } },
    series: [{ type: "bar", barWidth: "52%", data: L.cands.map((x, i) => ({ value: x.mean, itemStyle: { color: i === 2 ? T.model : T.grey } })),
      label: { show: true, position: "right", formatter: (p: { value: number }) => p.value.toFixed(2), color: T.ink } }],
  };
  const lOpt: Option = {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: (v: number) => `${v.toFixed(2)} min` },
    xAxis: { type: "log", name: "Training trips (log)", nameLocation: "middle", nameGap: 28, min: 10000, max: 400000,
      axisLabel: { formatter: (v: number) => (v >= 1e6 ? `${v / 1e6}m` : `${v / 1e3}k`) } },
    yAxis: { type: "value", name: "MAE (minutes)", nameGap: 40, scale: true },
    series: [
      { type: "line", name: "Training error", data: lc.sizes.map((s, i) => [s, lc.train[i]]), lineStyle: { color: T.grey, type: "dotted", width: 2 }, itemStyle: { color: T.grey } },
      { type: "line", name: "Validation error", data: lc.sizes.map((s, i) => [s, lc.valid[i]]), lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model } },
    ],
  };
  return (
    <>
      <Finding text={`Gradient boosting wins: ${hgb.mean.toFixed(2)} minutes average error, against ${lin.mean.toFixed(2)} for ridge and ${dummy.mean.toFixed(2)} for one overall median.`} />
      <Kpis items={[
        ["Boosting, 400k rows", `${hgb.mean.toFixed(2)} min`, "validation MAE, January hold-out"],
        ["TargetEncoder + ridge", `${lin.mean.toFixed(2)} min`, "same split, linear in hour"],
        ["Overall median", `${dummy.mean.toFixed(2)} min`, "DummyRegressor: the floor to beat"],
        ["More data", `${(lc.valid[0] - lc.valid[lc.valid.length - 1]).toFixed(2)} min`, `MAE saved going from ${n0(lc.sizes[0])} to ${n0(lc.sizes[lc.sizes.length - 1])} rows`],
      ]} />
      <div className="grid">
        <Card title="Gradient boosting beats ridge and the overall median" caption="100,000 January trips held out twice (ShuffleSplit). Ridge cannot bend for the rush hour; boosting can.">
          <EChart option={cOpt} height={300} />
        </Card>
        <Card title="More training data still lowers the error" caption="learning_curve: validation error still falls at 400,000 trips, so training on the full month pays.">
          <EChart option={lOpt} height={300} />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Evaluate
function Evaluate() {
  const bh = L.by_hour, ch = L.cover_hour;
  const wins = bh.filter((x) => x.model < x.base).length;
  const hours = [...Array(24).keys()];
  const bOpt: Option = {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => `${v.toFixed(2)} min` },
    xAxis: { type: "category", data: hours, name: "Pickup hour", nameLocation: "middle", nameGap: 28 },
    yAxis: { type: "value", name: "MAE (minutes)", nameGap: 40 },
    series: [
      { type: "bar", name: "January route median", data: bh.map((x) => x.base), itemStyle: { color: T.modelSoft } },
      { type: "bar", name: L.hgb, data: bh.map((x) => x.model), itemStyle: { color: T.model } },
    ],
  };
  const cOpt: Option = {
    grid: grid({ left: 56, legend: false }), tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => pct(v, 1) },
    xAxis: { type: "category", data: hours, name: "Pickup hour", nameLocation: "middle", nameGap: 28 },
    yAxis: { type: "value", min: 0.5, max: 1, name: "Inside the 80% range", nameGap: 44, axisLabel: { formatter: fmtPct() } },
    series: [{ type: "bar", data: ch, itemStyle: { color: T.model, borderRadius: [3, 3, 0, 0] },
      markLine: { silent: true, symbol: "none", lineStyle: { color: T.cone, type: "dashed", width: 2 },
        label: { formatter: "target 80%", color: T.ink, position: "insideEndTop" }, data: [{ yAxis: 0.8 }] } }],
  };
  return (
    <>
      <Finding text={`On February trips the quote is off by ${L.mae.toFixed(1)} minutes on average, against ${L.mae_base.toFixed(1)} for last month's route median. ${pct(L.coverage)} of trips land inside the 80% range.`} />
      <Kpis items={[
        ["Test MAE (February)", `${L.mae.toFixed(1)} min`, "model median"],
        ["January route median", `${L.mae_base.toFixed(1)} min`, "the lookup-table baseline"],
        ["Inside the 80% range", pct(L.coverage), "of February trips (target 80%)"],
        ["Pinball loss P10 · P50 · P90", L.pinball.map((x) => x.toFixed(1)).join(" · "), "mean_pinball_loss, minutes"],
      ]} />
      <div className="grid">
        <Card title={`The model beats the route median in ${wins} of 24 hours`} caption="Mean absolute error against the January route median, February trips.">
          <EChart option={bOpt} height={380} />
        </Card>
        <Card title={`The range holds ${pct(Math.min(...ch))} to ${pct(Math.max(...ch))} of trips, hour by hour`} caption="Share of February trips inside the P10–P90 quote, by pickup hour. A band that only works on average would dip at rush hour.">
          <EChart option={cOpt} height={380} />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Predict
type GridRow = { hour: number; p10: number; p50: number; p90: number; obs: number | null };

function Predict() {
  const d = L.default;
  const [pu, setPu] = useState(d.pu), [dz, setDz] = useState(d.do), [dow, setDow] = useState(d.dow), [hour, setHour] = useState(d.hour);
  const pus = useQuery<{ id: number; label: string }>(`
    SELECT g.pu AS id, ${label("z")} AS label FROM (SELECT DISTINCT pu FROM ${GRID}) g JOIN ${ZONES} z ON z.id = g.pu ORDER BY label`);
  const dzs = useQuery<{ id: number; label: string; n: number }>(`
    SELECT r.dz AS id, ${label("z")} AS label, r.n FROM ${ROUTES} r JOIN ${ZONES} z ON z.id = r.dz
    WHERE r.pu = ${pu} AND r.dz IN (SELECT DISTINCT dz FROM ${GRID} WHERE pu = ${pu}) ORDER BY r.n DESC`);
  const ok = !!dzs.rows?.some((r) => r.id === dz);
  useEffect(() => { if (dzs.rows?.length && !ok) setDz(dzs.rows[0].id); }, [dzs.rows, ok]);
  const q = useQuery<GridRow>(ok ? `SELECT hour::INT AS hour, p10 / 10 AS p10, p50 / 10 AS p50, p90 / 10 AS p90, obs / 10 AS obs
    FROM ${GRID} WHERE pu = ${pu} AND dz = ${dz} AND dow = ${dow} ORDER BY hour` : "SELECT NULL AS hour WHERE false");
  const route = dzs.rows?.find((r) => r.id === dz);
  const name = (s?: string) => s?.split(" (")[0] ?? "";
  const pl = pus.rows?.find((r) => r.id === pu)?.label;
  const rows = ok ? q.rows : null;
  const x = rows?.[hour];
  const opt: Option | null = rows && x ? {
    grid: grid({ left: 56 }), legend: { ...legendBottom, data: ["80% band", "Model median", "January median"] },
    tooltip: { trigger: "axis", valueFormatter: (v: number) => (v == null ? "–" : `${v.toFixed(1)} min`) },
    xAxis: { type: "category", data: rows.map((r) => r.hour), name: "Pickup hour", nameLocation: "middle", nameGap: 28, boundaryGap: false },
    yAxis: { type: "value", name: "Minutes", nameGap: 40, min: 0 },
    series: [
      { type: "line", name: "_lo", stack: "b", data: rows.map((r) => r.p10), symbol: "none", lineStyle: { opacity: 0 }, tooltip: { show: false }, silent: true },
      { type: "line", name: "80% band", stack: "b", data: rows.map((r) => r.p90 - r.p10), symbol: "none", lineStyle: { opacity: 0 },
        areaStyle: { color: "rgba(58,123,213,.18)" }, itemStyle: { color: "rgba(58,123,213,.4)" }, tooltip: { show: false } },
      { type: "line", name: "Model median", data: rows.map((r) => r.p50), symbol: "none", lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model } },
      { type: "scatter", name: "January median", data: rows.map((r) => r.obs), symbolSize: 8, itemStyle: { color: T.ink } },
      pick(hour, x.p50, "Your pickup"),
    ],
  } : null;
  return (
    <>
      <Card>
        <div className="controls">
          {pus.rows ? <Select label="Pickup zone" value={pu} onChange={setPu} options={pus.rows.map((r) => [r.id, r.label])} /> : <span />}
          {dzs.rows ? <Select label="Dropoff zone (busiest first)" value={dz} onChange={setDz} options={dzs.rows.map((r) => [r.id, `${r.label} · ${n0(r.n)} trips`])} /> : <span />}
          <Select label="Day" value={dow} onChange={setDow} options={L.dows.map((s, i) => [i, s])} />
          <Slider label="Pickup hour" c={{ min: 0, max: 23, step: 1, value: hour }} value={hour} onChange={setHour} unit=":00" />
        </div>
        <p className="caption">The {n0(L.n_routes)} busiest January routes ({pct(L.covered)} of trips), every day and hour, scored by the three quantile pipelines and looked up here with DuckDB.</p>
      </Card>
      {x && route ? (
        <>
          <Finding text={`Quote ${x.p50.toFixed(0)} minutes. Eight in ten trips like this take ${x.p10.toFixed(0)} to ${x.p90.toFixed(0)} minutes.`} />
          <Kpis items={[
            ["Quoted time", `${x.p50.toFixed(0)} min`, `${name(pl)} → ${name(route.label)}, ${L.dows[dow]} ${String(hour).padStart(2, "0")}:00`],
            ["80% range", `${x.p10.toFixed(0)}–${x.p90.toFixed(0)} min`, `${n0(route.n)} January trips on this route`],
            ["Test MAE (February)", `${L.mae.toFixed(1)} min`, `January route median ${L.mae_base.toFixed(1)} min`],
            ["Looked up in", `${q.ms.toFixed(0)} ms`, "3 quantiles × 24 hours, one row group"],
          ]} />
        </>
      ) : null}
      <Card title="Quote by pickup hour" caption={`Median and 80% band; dots are January's median for this route by hour (${dow < 5 ? "weekdays" : "weekends"}, at least 5 trips).`}>
        {opt ? <EChart option={opt} height={420} /> : <Pending height={420} q={q} />}
        <DuckNote q={q} source={`${GRID.slice(1, -1)}, one route and day`} />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Deploy and Measure
// Half the trips move to a Saturday, picked by the same hash export_data.py uses for the model's output
const half = (i: number) => ((i * 2654435761) % 4294967296) / 4294967296 < 0.5;
const sim = (col: string, v: unknown, i: number) => (col === "dow" && half(i) ? 5 : v);

function DeployStep() {
  return (
    <Deploy d={L.deploy} features={L.features} simulate={sim} sql={`SELECT * FROM 'model/trips/deploy.parquet'`}
      curLabel="February's trips" refLabel="January's trips" />
  );
}

function Measure() {
  const m = L.measure;
  return (
    <Card title="The rider test" caption={`Rides ${L.late_min}+ minutes later than quoted, lookup table against the model, sized on February's rates.`}>
      <Kpis items={[
        ["Late rides, control", pct(m.late_base, 1), "lookup-table quote"],
        ["Late rides, model", pct(m.late_model, 1), "expected, from the February test"],
        ["Riders per arm", n0(m.n_arm), "to detect it with 95% confidence and 80% power"],
        ["Time to read", `${m.days} day${m.days === 1 ? "" : "s"}`, "at New York volume; run two weeks to cover every weekday"],
      ]} />
    </Card>
  );
}

const STEPS: Record<string, () => React.ReactNode> = { Data, Explore, Features, Model, Evaluate, Predict, Deploy: DeployStep, Measure };

export default function TripsLab({ step }: { step: string }) {
  const S = STEPS[step];
  return S ? <div className="act"><S /></div> : null;
}

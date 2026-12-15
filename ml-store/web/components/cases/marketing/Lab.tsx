"use client";
// Marketing, the practitioner lab: tab_incrementality() in app.py on DuckDB-WASM. The regional test data (raw),
// the treated regions' actual and counterfactual bookings (daily), the placebo tests (placebo) and the
// counterfactual model's inputs and outputs (deploy) are parquet written by ../export_data.py.
import { useMemo, useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { fmtInt, grid, legendBottom, refLine, T } from "@/components/charts/theme";
import { Card, Finding, Rows } from "@/components/ui";
import { DataTable, DuckNote, Kpis, Pending, Select, SnapSlider } from "@/components/lab/kit";
import Deploy from "@/components/lab/Deploy";
import c from "@/data/cases/marketing.json";
import { aud, pct } from "@/lib/format";
import { useQuery } from "@/lib/useQuery";

const L = c.lab!;
const GEO = "'travelbooker_geo.parquet'", DAILY = "'model/marketing/daily.parquet'", PLACEBO = "'model/marketing/placebo.parquet'";
const sp = (x: number, d = 1) => `${x >= 0 ? "+" : ""}${(x * 100).toFixed(d)}%`;
const TEST_AREA = { silent: true, itemStyle: { color: "rgba(253,228,214,.6)" }, label: { show: true, position: "insideTop", color: T.text, formatter: "test" },
  data: [[{ xAxis: L.test_start }, { xAxis: L.test_end }]] };

// --------------------------------------------------------------------------- Data
function Data() {
  const sample = useQuery(`SELECT strftime(date, '%Y-%m-%d') AS date, * EXCLUDE (date) FROM ${GEO}
                           USING SAMPLE reservoir(10 ROWS) REPEATABLE (2) ORDER BY date, region`);
  const prof = useQuery(
    `SELECT column_name AS "Column", column_type AS "Type", min AS "Min", max AS "Max",
            approx_unique::INT AS "Distinct (approx.)", null_percentage::DOUBLE AS "Null %" FROM (SUMMARIZE SELECT * FROM ${GEO})`);
  return (
    <>
      <Finding text={`40 regions, ${L.treated.length} of them with brand-keyword search switched off for ${L.days / 7} weeks from 2 March 2026. Regions were picked at random within four size bands, so each band has three treated regions.`} />
      <Kpis items={[
        ["Regions", "40", `${L.treated.length} treated, ${L.controls.length} control`],
        ["Before the test", `${L.pre_days} days`, "October 2025 to February 2026"],
        ["Test", `${L.days} days`, "brand search off in treated regions"],
        ["Brand search spend", aud(L.spend_yr), "a year, nationally"],
      ]} />
      <Card title="A sample of the data" caption="One row per region and day.">
        {sample.rows ? <DataTable rows={sample.rows} /> : <Pending height={240} q={sample} />}
        <DuckNote q={sample} source="travelbooker_geo.parquet (reservoir sample, seed 2)" />
      </Card>
      <Card title="Every column, profiled" caption="DuckDB's SUMMARIZE on the region-days.">
        {prof.rows ? <DataTable rows={prof.rows} /> : <Pending height={240} q={prof} />}
        <DuckNote q={prof} source="travelbooker_geo.parquet" />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Explore
function Explore() {
  const iq = useQuery<{ day: string; treated: number; idx: number }>(`
    WITH g AS (SELECT date, treated, any_value(period) AS period, sum(bookings)::DOUBLE AS b FROM ${GEO} GROUP BY date, treated),
    base AS (SELECT treated, avg(b) AS m FROM g WHERE period = 'Before' GROUP BY treated),
    r AS (SELECT date, treated, avg(b / m * 100) OVER w AS idx, row_number() OVER w AS rn
          FROM g JOIN base USING (treated) WINDOW w AS (PARTITION BY treated ORDER BY date ROWS 6 PRECEDING))
    SELECT strftime(date, '%Y-%m-%d') AS day, treated::INT AS treated, idx FROM r WHERE rn >= 7 ORDER BY date`);
  const lq = useQuery<{ wk: string; credited: number; bookings: number }>(`
    SELECT strftime(date_trunc('week', date), '%Y-%m-%d') AS wk, sum(brand_search_last_click)::INT AS credited,
           sum(bookings)::INT AS bookings FROM ${GEO} WHERE period = 'Before' GROUP BY ALL ORDER BY wk`);
  const hq = useQuery<{ region: string; t: number; band: number; wk: string; idx: number }>(`
    WITH w AS (SELECT region, any_value(treated)::INT AS t, any_value(size_band)::INT AS band,
                      date_trunc('week', date) AS wk, sum(bookings)::DOUBLE AS b
               FROM ${GEO} GROUP BY region, wk HAVING count(*) = 7),
    base AS (SELECT region, avg(b) AS m FROM w WHERE wk < DATE '${L.test_start}' GROUP BY region),
    own AS (SELECT w.*, b / m AS r FROM w JOIN base USING (region)),
    ctl AS (SELECT wk, avg(r) AS cr FROM own WHERE t = 0 GROUP BY wk)
    SELECT region, t, band, strftime(wk, '%Y-%m-%d') AS wk, r / cr * 100 AS idx
    FROM own JOIN ctl USING (wk) ORDER BY t, band DESC, region, wk`);

  const idxOpt: Option | null = iq.rows && {
    grid: grid({ left: 56 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: (v: number) => v.toFixed(1) },
    xAxis: { type: "time" }, yAxis: { type: "value", name: "Index (7-day average)", nameGap: 40, scale: true },
    dataZoom: [{ type: "inside" }],
    series: [
      { type: "line", name: "Control regions", data: iq.rows.filter((r) => !r.treated).map((r) => [r.day, r.idx]),
        lineStyle: { color: T.grey }, itemStyle: { color: T.grey }, markArea: TEST_AREA },
      { type: "line", name: "Treated regions", data: iq.rows.filter((r) => r.treated).map((r) => [r.day, r.idx]),
        lineStyle: { color: T.model }, itemStyle: { color: T.model } },
    ],
  };
  const lcOpt: Option | null = lq.rows && {
    grid: grid({ left: 64 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: fmtInt },
    xAxis: { type: "category", data: lq.rows.map((r) => r.wk.slice(5)) },
    yAxis: { type: "value", name: "Bookings a week", nameGap: 48 },
    series: [
      { type: "bar", name: "All bookings", data: lq.rows.map((r) => r.bookings), itemStyle: { color: "#c9cdb4" }, barGap: "-100%" },
      { type: "bar", name: "Credited to brand search", data: lq.rows.map((r) => r.credited), itemStyle: { color: T.alt } },
    ],
  };
  const heat = useMemo<Option | null>(() => {
    if (!hq.rows) return null;
    const regions = [...new Set(hq.rows.map((r) => r.region))];
    const tOf = Object.fromEntries(hq.rows.map((r) => [r.region, r.t]));
    const weeks = [...new Set(hq.rows.map((r) => r.wk))].sort();
    return {
      grid: { left: 150, right: 90, top: 26, bottom: 40 },
      tooltip: { formatter: (p: { value: [number, number, number] }) => `${regions[p.value[1]]}, week of ${weeks[p.value[0]]}: ${p.value[2].toFixed(0)}` },
      xAxis: { type: "category", data: weeks.map((w) => w.slice(5)), axisLabel: { interval: 3 } },
      yAxis: { type: "category", data: regions, axisLabel: { fontSize: 10.5,
        formatter: (v: string) => (tOf[v] ? `{t|● ${v}}` : v), rich: { t: { color: T.model, fontWeight: 700, fontSize: 10.5 } } } },
      visualMap: { min: 90, max: 110, calculable: true, right: 0, top: "middle", itemHeight: 200, itemWidth: 12,
        inRange: { color: [T.bad, "#fbe3df", "#fbfbf2", "#d6e4f7", T.model] }, textStyle: { color: T.text, fontSize: 11 } },
      series: [{
        type: "heatmap", data: hq.rows.map((r) => [weeks.indexOf(r.wk), regions.indexOf(r.region), r.idx]),
        itemStyle: { borderColor: "#fbfbf2", borderWidth: 0.5 },
        markLine: { silent: true, symbol: "none", lineStyle: { color: T.cone, width: 2 },
          label: { formatter: "test starts", color: T.ink }, data: [{ xAxis: L.test_start.slice(5) }] },
      }],
    };
  }, [hq.rows]);

  return (
    <>
      <Finding text={`The ad platform credits brand search with ${pct(L.claimed)} of bookings. In the test weeks the treated regions booked ${sp(L.naive, 0)} more than control regions a day, simply because the random draw gave them bigger regions. Neither number is the effect.`} />
      <div className="grid">
        <Card title="Treated and control regions move together" caption="Daily bookings, indexed to the average before the test = 100. Scroll to zoom.">
          {idxOpt ? <EChart option={idxOpt} height={360} /> : <Pending height={360} q={iq} />}
          <DuckNote q={iq} source="9,000 region-days (window functions)" />
        </Card>
        <Card title="What last-click reporting claims" caption="Bookings credited to brand search, before the test.">
          {lcOpt ? <EChart option={lcOpt} height={360} /> : <Pending height={360} q={lq} />}
          <DuckNote q={lq} source="region-days before the test" />
        </Card>
      </div>
      <Card title="Every region, every week" caption="Each region's weekly bookings against its own average before the test, relative to the control regions that week (100 = moved with the controls), so seasonality cancels. Treated regions (●) are at the top: their slight cooling after the test starts is the effect, small next to the week-to-week noise.">
        {heat ? <EChart option={heat} height={640} /> : <Pending height={640} q={hq} />}
        <DuckNote q={hq} source="9,000 region-days, rolled up to region-weeks and indexed in SQL" />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Features
function Features() {
  const q = useQuery<{ grp: string; regions: number; per_day: number; spend: number }>(`
    SELECT CASE WHEN treated = 1 THEN 'Treated' ELSE 'Control' END AS grp, count(DISTINCT region)::INT AS regions,
           avg(bookings) AS per_day, avg(brand_search_spend_k) AS spend
    FROM ${GEO} WHERE period = 'Before' GROUP BY ALL ORDER BY grp`);
  const bq = useQuery<{ band: number; treated: number; per_day: number }>(`
    SELECT size_band::INT AS band, treated::INT AS treated, avg(bookings) AS per_day FROM ${GEO}
    WHERE period = 'Before' GROUP BY ALL ORDER BY band, treated`);
  const opt: Option | null = bq.rows && {
    grid: grid({ left: 64 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: fmtInt },
    xAxis: { type: "category", data: [1, 2, 3, 4].map((b) => `Size band ${b}`) },
    yAxis: { type: "value", name: "Bookings a region-day", nameGap: 48 },
    series: [0, 1].map((t) => ({
      type: "bar", name: t ? "Treated" : "Control", itemStyle: { color: t ? T.model : T.modelSoft },
      data: [1, 2, 3, 4].map((b) => bq.rows!.find((r) => r.band === b && r.treated === t)?.per_day ?? 0),
    })),
  };
  return (
    <>
      <Finding text="In a test the design does the work features do elsewhere. Random assignment within size bands balances the groups; the five months before the test are what the model learns from." />
      <div className="grid">
        <Card title="How the test was set up">
          <Rows items={[
            ["Unit", "Region: big enough that a customer's search and booking fall in the same one"],
            ["Assignment", "Three regions at random from each of four size bands"],
            ["Treatment", "Brand-keyword search off; generic search, brand and discounts unchanged"],
            ["Length", `${L.days / 7} weeks, set in advance from the power analysis (Measure)`],
            ["Before-period", `${L.pre_days} days for the model to learn how regions move together`],
          ]} />
        </Card>
        <Card title="Balance before the test" caption="Random within bands keeps the groups comparable in shape, not in size, which is why the model learns the relationship.">
          {q.rows ? <DataTable rows={q.rows} cols={[
            { key: "grp", label: "" }, { key: "regions", label: "Regions", num: true },
            { key: "per_day", label: "Bookings a region-day", num: true, fmt: (v: number) => v.toFixed(1) },
            { key: "spend", label: "Brand spend (A$k a day)", num: true, fmt: (v: number) => v.toFixed(3) },
          ]} /> : <Pending height={90} q={q} />}
          {opt ? <EChart option={opt} height={260} /> : <Pending height={260} q={bq} />}
          <DuckNote q={bq} source="region-days before the test" />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Model
function Model() {
  const q = useQuery<{ day: string; actual: number; cf: number }>(`
    SELECT strftime(date, '%Y-%m-%d') AS day, avg(actual) OVER w AS actual, avg(cf) OVER w AS cf, row_number() OVER w AS rn
    FROM ${DAILY} WINDOW w AS (ORDER BY date ROWS 6 PRECEDING) QUALIFY rn >= 7 ORDER BY date`);
  const opt: Option | null = q.rows && {
    grid: grid({ left: 64 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: fmtInt },
    xAxis: { type: "time" }, yAxis: { type: "value", name: "Bookings a day", nameGap: 48, scale: true },
    dataZoom: [{ type: "inside" }],
    series: [
      { type: "line", name: "Actual", data: q.rows.map((r) => [r.day, r.actual]), lineStyle: { color: T.ink }, itemStyle: { color: T.ink }, markArea: TEST_AREA },
      { type: "line", name: "Synthetic control", data: q.rows.map((r) => [r.day, r.cf]), lineStyle: { color: T.model, type: "dotted", width: 3 }, itemStyle: { color: T.model } },
    ],
  };
  const top = L.coef.slice(0, 10);
  const coefOpt: Option = {
    grid: { left: 140, right: 50, top: 10, bottom: 40 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
    xAxis: { type: "value", name: "Coefficient" }, yAxis: { type: "category", data: top.map((x) => x.region), inverse: true },
    series: [{ type: "bar", data: top.map((x) => x.coef), itemStyle: { color: T.model, borderRadius: [0, 3, 3, 0] },
      label: { show: true, position: "right", formatter: (p: { value: number }) => p.value.toFixed(3), color: T.ink, fontSize: 11 } }],
  };
  return (
    <>
      <Finding text={`Learned on the before-period, the control regions predict the treated total to within ${pct(L.pre_err, 1)} a day. Against a known effect of ${sp(L.known)}, synthetic control estimates ${sp(L.lift)}, a simple difference-in-differences ${sp(L.did)} and the raw comparison ${sp(L.naive, 0)}.`} />
      <Kpis items={[
        ["Synthetic control", sp(L.lift), "RidgeCV on control regions, log scale"],
        ["Difference-in-differences", sp(L.did), "test ÷ before, treated against control"],
        ["Raw comparison", sp(L.naive, 0), "treated ÷ control, test weeks only"],
        ["Fit before the test", pct(L.pre_err, 1), "average daily error"],
      ]} />
      <div className="grid split">
        <Card title="Actual and predicted, before and during the test" caption="Treated regions' daily bookings, 7-day average. The gap in the shaded weeks is the effect.">
          {opt ? <EChart option={opt} height={380} /> : <Pending height={380} q={q} />}
          <DuckNote q={q} source="model/marketing/daily.parquet" />
        </Card>
        <Card title="Which control regions carry the prediction" caption={`Ridge coefficients on log bookings (alpha ${L.alpha.toFixed(2)}), largest ten.`}>
          <EChart option={coefOpt} height={380} />
        </Card>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- Evaluate
function Evaluate() {
  const [k, setK] = useState(12);
  const W = 0.004;
  const q = useQuery<{ bin: number; n: number }>(`
    SELECT floor(lift / ${W}) * ${W} + ${W / 2} AS bin, count(*)::INT AS n FROM ${PLACEBO}
    WHERE regions = ${k} GROUP BY ALL ORDER BY bin`);
  const sq = useQuery<{ sd: number; beyond: number; n: number }>(`
    SELECT stddev_samp(lift) AS sd, avg((abs(lift) < ${Math.abs(L.lift)})::INT) AS beyond, count(*)::INT AS n
    FROM ${PLACEBO} WHERE regions = ${k}`);
  const s = sq.rows?.[0];
  const opt: Option | null = q.rows && {
    grid: { left: 56, right: 30, top: 40, bottom: 48 }, tooltip: { trigger: "axis", valueFormatter: (v: number) => `${v} fake tests` },
    xAxis: { type: "value", name: "Measured effect", axisLabel: { formatter: (v: number) => sp(v, 0) }, min: -0.07, max: 0.05 },
    yAxis: { type: "value", name: "Fake tests", nameGap: 36, minInterval: 1 },
    series: [{
      type: "bar", name: "Fake tests", data: q.rows.map((r) => [r.bin, r.n]), barWidth: "90%", barMinWidth: 8,
      itemStyle: { color: "#c9cdb4", borderRadius: [2, 2, 0, 0] },
      markLine: { symbol: "none", silent: true, data: [
        { xAxis: L.lift, lineStyle: { color: T.cone, width: 3, type: "solid" }, label: { formatter: `this test ${sp(L.lift)}`, color: T.ink, fontWeight: 600 } },
        { xAxis: L.known, lineStyle: { color: T.ink, type: "dotted", width: 2 }, label: { formatter: `known ${sp(L.known)}`, color: T.ink, position: "insideEndBottom" } },
      ] },
      markArea: { silent: true, itemStyle: { color: "rgba(58,123,213,.08)" },
        data: [[{ xAxis: L.lo, name: "95% range" }, { xAxis: L.hi }]], label: { color: T.text, position: "insideTopLeft" } },
    }],
  };
  const has = L.lo <= L.known && L.known <= L.hi;
  return (
    <>
      <Finding text={`The data was built with a known effect: switching off brand search costs ${pct(-L.known, 1)} of bookings. The test estimates ${sp(L.lift)}, with a 95% range of ${sp(L.lo)} to ${sp(L.hi)} that ${has ? "contains" : "misses"} it. Across 120 fake tests noise alone moved bookings by ±${pct(L.sd, 1)}, so the estimate is beyond ${pct(1 - L.p)} of them. The raw comparison (${sp(L.naive, 0)}) and last-click credit (${pct(L.claimed)} of bookings) are far from the known answer.`} />
      <Card>
        <div className="controls">
          <SnapSlider label="Regions in each fake test" values={[6, 12, 18]} value={k} onChange={setK} />
          <p className="caption" style={{ alignSelf: "end" }}>
            Each fake test treats some control regions as if switched off and runs the whole synthetic-control analysis. Their spread is what noise alone produces for a test of that size.
          </p>
        </div>
      </Card>
      {s && (
        <Kpis items={[
          ["This test", sp(L.lift), `95% range ${sp(L.lo)} to ${sp(L.hi)}`],
          ["Noise, one fake test", `±${pct(s.sd, 1)}`, `spread of ${s.n} fake tests with ${k} regions`],
          ["Beyond noise", pct(s.beyond), "of fake tests show a smaller effect"],
          ["Known effect", sp(L.known), has ? "inside the 95% range" : "outside the 95% range"],
        ]} />
      )}
      <Card title="This test against what noise produces" caption={`Placebo tests: ${k} control regions at a time treated as if switched off.`}>
        {opt ? <EChart option={opt} height={360} /> : <Pending height={360} q={q} />}
        <DuckNote q={q} source="model/marketing/placebo.parquet (binned in SQL)" />
      </Card>
      <p className="caption">Outside a synthetic dataset the known answer is not available, which is why the placebo tests and the 95% range matter.</p>
    </>
  );
}

// --------------------------------------------------------------------------- Predict
function Predict() {
  const [weeks, setWeeks] = useState(L.days / 7);
  const gq = useQuery<{ day: string; lost: number; i: number }>(`
    SELECT strftime(date, '%Y-%m-%d') AS day, sum(cf - actual) OVER (ORDER BY date) AS lost, row_number() OVER (ORDER BY date)::INT AS i
    FROM ${DAILY} WHERE NOT pre ORDER BY date`);
  const wq = useQuery<{ week: number; est: number }>(`
    WITH t AS (SELECT actual, cf, (row_number() OVER (ORDER BY date) - 1) // 7 + 1 AS week FROM ${DAILY} WHERE NOT pre)
    SELECT w.week::INT AS week, sum(t.actual) / sum(t.cf) - 1 AS est FROM range(1, ${L.days / 7 + 1}) w(week)
    JOIN t ON t.week <= w.week GROUP BY w.week ORDER BY w.week`);
  const perDay = L.claimed_treated / L.days;
  const lost = gq.rows?.[gq.rows.length - 1]?.lost ?? 0;
  const gapOpt: Option | null = gq.rows && {
    grid: grid({ left: 64 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: fmtInt },
    xAxis: { type: "time" }, yAxis: { type: "value", name: "Bookings lost, cumulative", nameGap: 48 },
    series: [
      { type: "line", name: "Measured (synthetic control)", data: gq.rows.map((r) => [r.day, r.lost]), lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model }, areaStyle: { color: "rgba(58,123,213,.1)" } },
      { type: "line", name: "Last-click claim", data: gq.rows.map((r) => [r.day, perDay * r.i]), lineStyle: { color: T.alt, type: "dashed" }, itemStyle: { color: T.alt } },
    ],
  };
  // The 95% range narrows with the square root of the test's length (placebo spread measured at its full length)
  const half = (w: number) => 1.96 * L.sd * Math.sqrt(L.days / 7 / w);
  const at = wq.rows?.find((r) => r.week === weeks);
  const readOpt: Option | null = wq.rows && {
    grid: grid({ left: 64 }), legend: { ...legendBottom, data: ["Estimate so far", "95% range", "Known effect"] },
    tooltip: { trigger: "axis", valueFormatter: (v: number) => sp(v) },
    xAxis: { type: "category", data: wq.rows.map((r) => `Week ${r.week}`) },
    yAxis: { type: "value", name: "Effect on bookings", nameGap: 48, axisLabel: { formatter: (v: number) => sp(v, 0) } },
    series: [
      { type: "line", stack: "ci", stackStrategy: "all", name: "_lo", data: wq.rows.map((r) => r.est - half(r.week)), lineStyle: { opacity: 0 }, tooltip: { show: false }, silent: true, symbol: "none" },
      { type: "line", stack: "ci", stackStrategy: "all", name: "95% range", data: wq.rows.map((r) => 2 * half(r.week)), lineStyle: { opacity: 0 }, areaStyle: { color: "rgba(58,123,213,.15)" }, itemStyle: { color: "rgba(58,123,213,.35)" }, tooltip: { show: false }, symbol: "none" },
      { type: "line", name: "Estimate so far", data: wq.rows.map((r) => r.est), symbol: "circle", symbolSize: 8, lineStyle: { color: T.model, width: 3 }, itemStyle: { color: T.model },
        markLine: { symbol: "none", silent: true, data: [{ yAxis: 0, lineStyle: { color: T.grey, type: "solid" }, label: { show: false } }] },
        markPoint: { symbol: "circle", symbolSize: 16, itemStyle: { color: T.cone, borderColor: T.outline, borderWidth: 2 }, label: { show: false },
          data: at ? [{ coord: [`Week ${weeks}`, at.est] }] : [] } },
      { type: "line", name: "Known effect", data: wq.rows.map(() => L.known), lineStyle: { color: T.ink, type: "dotted" }, itemStyle: { color: T.ink }, symbol: "none" },
    ],
  };
  const clear = at ? at.est + half(weeks) < 0 : false;
  return (
    <>
      <Finding text={`Over the ${L.days / 7} weeks the treated regions lost about ${fmtInt(lost)} bookings. Last-click reporting would have predicted a loss of about ${fmtInt(L.claimed_treated)}: ${Math.round(L.claimed_treated / Math.max(lost, 1))}× too many. Most brand-search customers came anyway, through organic search or direct.`} />
      <Card title="Bookings lost in the treated regions, day by day" caption="Counterfactual minus actual, cumulative, with what last click predicted.">
        {gapOpt ? <EChart option={gapOpt} height={360} /> : <Pending height={360} q={gq} />}
        <DuckNote q={gq} source="model/marketing/daily.parquet (running sum)" />
      </Card>
      <Card title="What if the test had stopped early?" caption="The estimate re-read after each week, with a 95% range that narrows as the test runs. Early reads wobble; the range says when to trust one.">
        <div className="controls" style={{ marginBottom: ".4rem" }}>
          <SnapSlider label="Stop after" values={Array.from({ length: L.days / 7 }, (_, i) => i + 1)} value={weeks} onChange={setWeeks} unit=" weeks" />
          {at && (
            <p className="caption" style={{ alignSelf: "end" }}>
              After {weeks} week{weeks === 1 ? "" : "s"}: {sp(at.est)} (95% {sp(at.est - half(weeks))} to {sp(at.est + half(weeks))}).{" "}
              {clear ? "The range already excludes zero: the effect is real." : "The range still includes zero: too early to call."}
            </p>
          )}
        </div>
        {readOpt ? <EChart option={readOpt} height={340} /> : <Pending height={340} q={wq} />}
        <DuckNote q={wq} source="model/marketing/daily.parquet (cumulative by week)" />
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- Deploy and Measure
const sim = (_: string, v: unknown) => (v as number) * 1.04;

function DeployStep() {
  return (
    <Deploy d={L.deploy} features={L.controls} sql={`SELECT * FROM 'model/marketing/deploy.parquet'`} simulate={sim}
      curLabel="the test weeks (control regions only)" refLabel="the before-period" />
  );
}

function Measure() {
  const [regions, setRegions] = useState(12);
  const [weeks, setWeeks] = useState(8);
  const WEEKS = [2, 4, 6, 8, 12, 16];
  const mde = (k: number, w: number) => 2.8 * (L.placebo_sd as Record<string, number>)[String(k)] * Math.sqrt(L.days / 7 / w);
  const cols: Record<number, string> = { 6: T.alt, 12: T.model, 18: T.good };
  const opt: Option = {
    grid: grid({ left: 64 }), legend: legendBottom, tooltip: { trigger: "axis", valueFormatter: (v: number) => pct(v, 1) },
    xAxis: { type: "value", name: "Test length (weeks)", min: 2, max: 16 },
    yAxis: { type: "value", name: "Smallest detectable effect", nameGap: 48, axisLabel: { formatter: (v: number) => pct(v, 0) } },
    series: [
      ...[6, 12, 18].map((k) => ({
        type: "line", name: `${k} treated regions`, smooth: true, data: WEEKS.map((w) => [w, mde(k, w)]),
        lineStyle: { color: cols[k], width: k === regions ? 4 : 2 }, itemStyle: { color: cols[k] }, symbol: "circle", symbolSize: 6,
        ...(k === 12 ? { markLine: { symbol: "none", silent: true, lineStyle: { color: T.cone, type: "dashed" }, label: { formatter: "this test's effect", color: T.ink }, data: [{ yAxis: Math.abs(L.lift) }] } } : {}),
      })),
      { type: "scatter", name: "Your design", data: [[weeks, mde(regions, weeks)]], symbolSize: 16, z: 10,
        itemStyle: { color: T.cone, borderColor: T.outline, borderWidth: 2 }, tooltip: { show: false } },
    ],
  };
  const m = mde(regions, weeks);
  return (
    <Card title="Planning the next test" caption="Smallest effect a test can detect (80% power, 5% significance), from the placebo spread. Longer and wider tests see smaller effects.">
      <div className="controls">
        <SnapSlider label="Treated regions" values={[6, 12, 18]} value={regions} onChange={setRegions} />
        <SnapSlider label="Test length" values={WEEKS} value={weeks} onChange={setWeeks} unit=" wk" />
        <p className="caption" style={{ alignSelf: "end" }}>
          {regions} regions for {weeks} weeks detect effects of {pct(m, 1)} or more: {m <= Math.abs(L.lift) ? "enough to see this test's effect." : "too coarse to see this test's effect."}
        </p>
      </div>
      <EChart option={opt} height={340} />
      <p className="caption">Next: generic search, where the effect is expected to be larger. Six regions for six weeks would do; the business loses less while it learns.</p>
    </Card>
  );
}

const STEPS: Record<string, () => React.ReactNode> = { Data, Explore, Features, Model, Evaluate, Predict, Deploy: DeployStep, Measure };

export default function MarketingLab({ step }: { step: string }) {
  const S = STEPS[step];
  return S ? <div className="act"><S /></div> : null;
}

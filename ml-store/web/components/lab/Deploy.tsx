"use client";
// The Deploy step every case shares (deploy_step() in app.py): artefact, latency, model card, input contract,
// a live drift monitor and the serving code. The artefact numbers were measured in Python by export_data.py;
// the drift monitor runs here: DuckDB loads the training and current rows, and PSI is worked out in the browser.
import { useEffect, useMemo, useState } from "react";
import EChart, { type Option } from "@/components/charts/EChart";
import { refLine, T } from "@/components/charts/theme";
import { Card, Finding } from "@/components/ui";
import { queryCols } from "@/lib/duckdb";
import { psi } from "@/lib/psi";
import { Code, DataTable, Kpis, Pending, Toggle } from "./kit";

export type DeployInfo = {
  size_mb: number; load_ms: number; latency_ms: number; rows_s: number; sk_version: string;
  card: string[][]; sim_label: string; contract: Record<string, string>[]; serving: string;
};

type Cols = { cols: Record<string, unknown[]>; n: number; ms: number };

export default function Deploy({ d, features, sql, simulate, curLabel, refLabel = "training data" }: {
  d: DeployInfo; features: string[];
  /** One row per scored record: split ('train' or 'test'), the features, the model output (out) and its value
   *  on the simulated change (out_sim). */
  sql: string;
  /** The simulated change, column by column (identity for columns it leaves alone); i is the row's place among
   *  the current rows, for changes that move only some of them. */
  simulate: (col: string, v: unknown, i: number) => unknown;
  curLabel: string; refLabel?: string;
}) {
  const [data, setData] = useState<Cols | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [sim, setSim] = useState(false);
  useEffect(() => { queryCols(sql).then(setData, (e) => setErr(String(e?.message ?? e))); }, [sql]);

  const drift = useMemo(() => {
    if (!data) return null;
    const t0 = performance.now();
    const { cols } = data;
    const isRef = cols.split.map((s) => s === "train");
    const pickRows = (xs: unknown[], ref: boolean) => xs.filter((_, i) => isRef[i] === ref);
    const out = features.map((f) => {
      const cur = pickRows(cols[f], false);
      return { name: f, psi: psi(pickRows(cols[f], true), sim ? cur.map((v, i) => simulate(f, v, i)) : cur) };
    });
    out.push({ name: "Model output", psi: psi(pickRows(cols.out, true), pickRows(sim ? cols.out_sim : cols.out, false)) });
    return { rows: out.sort((a, b) => a.psi - b.psi), ms: performance.now() - t0 };
  }, [data, sim, features, simulate]);

  const bad = drift ? drift.rows.filter((r) => r.name !== "Model output" && r.psi > 0.25).length : 0;
  const option: Option | null = drift && {
    grid: { left: 170, right: 30, top: 10, bottom: 40 },
    tooltip: { trigger: "item", formatter: (p: { name: string; value: number }) => `${p.name}: PSI ${p.value.toFixed(3)}` },
    xAxis: { type: "value", name: "PSI", min: 0, max: Math.max(0.35, Math.max(...drift.rows.map((r) => r.psi)) * 1.1) },
    yAxis: { type: "category", data: drift.rows.map((r) => r.name) },
    series: [{
      type: "bar", barWidth: "62%",
      data: drift.rows.map((r) => ({
        value: r.psi, itemStyle: { color: r.psi > 0.25 ? T.bad : r.psi > 0.1 ? T.warn : T.good, borderRadius: [0, 3, 3, 0] },
      })),
      markLine: { ...refLine("x", 0.1), data: [{ xAxis: 0.1 }, { xAxis: 0.25 }] },
    }],
  };

  return (
    <>
      <Finding text={`Ready to ship: a ${d.size_mb.toFixed(1)} MB file that loads in ${d.load_ms} ms and answers one request in ${d.latency_ms.toFixed(1)} ms. The model card, input contract and drift check are below.`} />
      <Kpis items={[
        ["Artefact", `${d.size_mb.toFixed(1)} MB`, `joblib, scikit-learn ${d.sk_version}`],
        ["Load at start-up", `${d.load_ms} ms`, "once per server process"],
        ["One request", `${d.latency_ms.toFixed(1)} ms`, "median of 25 single-row calls"],
        ["Batch scoring", `${d.rows_s.toLocaleString("en-AU")} rows/s`, "10,000 rows in one call"],
      ]} />
      <div className="grid" style={{ gridTemplateColumns: "minmax(0,2fr) minmax(0,3fr)" }}>
        <Card title="Model card" caption="What a reviewer, an auditor or the next analyst needs to know.">
          {d.card.map(([k, v]) => <div className="card-row" key={k}><b>{k}</b><span>{v}</span></div>)}
        </Card>
        <Card title="Input contract" caption="Types and ranges seen in training. A service should reject anything outside them rather than score it silently.">
          <DataTable rows={d.contract} max={420} />
        </Card>
      </div>
      <div className="grid split">
        <Card title="Drift monitor" caption={`Population stability index, ${refLabel} against ${curLabel}${sim ? " with the simulated change" : ""}. Under 0.1 is stable, 0.1 to 0.25 is worth a look, over 0.25 means retrain. ${bad} input${bad === 1 ? "" : "s"} over 0.25.`}>
          <Toggle label={`Simulate: ${d.sim_label}`} on={sim} onChange={setSim} />
          {option ? <EChart option={option} height={Math.max(300, 26 * drift!.rows.length)} />
            : <Pending height={420} q={{ rows: null, ms: 0, loading: !err, error: err }} />}
          {data && drift && (
            <div className="duck">
              DuckDB in your browser: {data.n.toLocaleString("en-AU")} rows × {features.length + 1} columns in {data.ms.toFixed(0)} ms;
              PSI for {drift.rows.length} columns in {drift.ms.toFixed(0)} ms
            </div>
          )}
        </Card>
        <Card title="Serve it" caption="A minimal FastAPI service around the saved artefact. The pipeline does its own preparation, so the service only validates and scores.">
          <Code code={d.serving} />
          <p className="caption">
            Retrain when a key input or the model output passes 0.25, or on a fixed cadence; version every artefact with the
            scikit-learn release it was trained on.
          </p>
        </Card>
      </div>
    </>
  );
}

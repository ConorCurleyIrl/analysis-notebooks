import Forecasting from "@/components/act/Forecasting";
import Incrementality from "@/components/act/Incrementality";
import LifetimeValue from "@/components/act/LifetimeValue";
import Pricing from "@/components/act/Pricing";
import Trips from "@/components/act/Trips";
import Upsell from "@/components/act/Upsell";
import CaseViews from "@/components/CaseViews";
import LabStep from "@/components/cases/LabStep";
import { Chips, Code } from "@/components/lab/kit";
import { Card, Finding, G, Rows } from "@/components/ui";
import { type CaseData, getCase, LAB_URL, labLink, money, payback, site } from "@/lib/data";

// One page per case, all written at build time
export const dynamicParams = false;
export const generateStaticParams = () => site.cases.map((c) => ({ slug: c.slug }));

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }) {
  const c = getCase((await params).slug);
  const title = `${c.name} · ${site.title}`;
  return { title, description: c.question, openGraph: { title, description: c.question, type: "article" } };
}

/** The money at the top of each case: value a year against the baseline, the measure, payback and owner. */
function ValueStrip({ c }: { c: CaseData }) {
  const { brief: b, value: v } = c;
  const [base, ...rest] = b.baseline.split(": ");
  const tiles: [string, string, string, boolean][] = [
    ["Value a year", money(v.value, v.cur), v.value_sub, false],
    ["Measure", b.measure.split(",")[0], v.measure_sub, true],
    ["Baseline", base, rest.join(": "), true],
    ["Payback", payback(v.payback_months), `build ${money(v.build, v.cur)}, run ${money(v.run, v.cur)} a year`, false],
    ["Owner", b.owner, b.lever.toLowerCase(), true],
  ];
  return (
    <Card>
      <div className="eyebrow" style={{ marginBottom: ".5rem" }}>Value at stake</div>
      <div className="kpis">
        {tiles.map(([label, value, sub, txt]) => (
          <div className="kpi" key={label}>
            <div className="kpi-label">{label}</div>
            <div className={txt ? "kpi-value txt" : "kpi-value"}>{value}</div>
            <div className="kpi-sub"><G text={sub} /></div>
          </div>
        ))}
      </div>
      {v.note && <div className="practice" style={{ marginTop: ".7rem" }}><b>The call.</b> <G text={v.note} /></div>}
      <div className="assume">
        <div className="assume-h">
          Assumptions <span>· measured on data the models never saw; costs are illustrative and open to challenge</span>
        </div>
        <ul>{v.assumptions.map((a) => <li key={a}><G text={a} /></li>)}</ul>
      </div>
      <details className="method">
        <summary>How these numbers are worked out</summary>
        <ul>{site.method_notes.map((n) => <li key={n}>{n}</li>)}</ul>
      </details>
    </Card>
  );
}

function Frame({ b }: { b: Record<string, string> }) {
  return (
    <>
      <Finding text={b.frame_finding} />
      <div className="grid">
        <Card title="The brief" caption="Agreed with the owner before any data is pulled. The measure, baseline and owner are in Value at stake above.">
          <Rows items={[["Decision", b.decision], ["Lever", b.lever], ["Value", b.value]]} />
        </Card>
        <Card title="The judgment calls" caption="What no library decides.">
          <Rows items={[["Why this", b.chosen], ["Said no to", b.said_no], ["Without ML", b.without_ml], ["Why not an LLM", b.llm], ["Risks", b.risks]]} />
        </Card>
      </div>
    </>
  );
}

function Measure({ b, extra }: { b: Record<string, string>; extra?: React.ReactNode }) {
  return (
    <>
      <Finding text={b.measure_finding} />
      {extra && <div style={{ marginBottom: "1rem" }}>{extra}</div>}
      <Card title="Proving the value after launch" caption="A model is a cost until its benefit is measured against a control.">
        <Rows
          items={[["Proof", b.proof], ["Measure", b.kpi], ["Early signal", b.leading], ["Model health", b.health],
            ["Review", b.cadence], ["Switch off", b.kill], ["Running it", b.run]]}
        />
      </Card>
    </>
  );
}

/** Practitioner view, after the steps: the design in five steps, the core scikit-learn code, and what to try. */
function HowBuilt({ w }: { w: NonNullable<CaseData["lab"]>["walk"] }) {
  return (
    <div style={{ marginTop: "1rem" }}>
      <Card title="How it's built" caption="The design in five steps, with the core scikit-learn code.">
        <div className="grid" style={{ marginBottom: 0 }}>
          <div>
            {w.steps.map(([title, body], i) => (
              <div className="step" key={title}>
                <div className="step-n">{i + 1}</div>
                <div><b>{title}</b><br /><span dangerouslySetInnerHTML={{ __html: body }} /></div>
              </div>
            ))}
            <div className="card-title" style={{ marginTop: ".8rem" }}>Try this</div>
            <ul className="list">{w.try_this.map((t) => <li key={t} dangerouslySetInnerHTML={{ __html: t }} />)}</ul>
            <Chips tools={w.tools} />
          </div>
          <Code code={w.code} />
        </div>
      </Card>
    </div>
  );
}

// Labs whose practitioner Act replaces the executive one (a live planner instead of presets)
const LAB_ACT = new Set(["forecasting"]);

const PRO_STEPS = ["Frame", "Data", "Explore", "Features", "Model", "Evaluate", "Predict", "Act", "Deploy", "Measure"];

// The Act step of each case, picked by the kind the export writes
const ACTS: Record<string, React.ComponentType<{ a: never }>> = {
  upsell: Upsell, "lifetime-value": LifetimeValue, pricing: Pricing,
  incrementality: Incrementality, forecasting: Forecasting, trips: Trips,
};

function Act({ c }: { c: CaseData }) {
  const A = ACTS[(c.act as { kind: string }).kind];
  return <A a={c.act as never} />;
}

export default async function CasePage({ params }: { params: Promise<{ slug: string }> }) {
  const c = getCase((await params).slug);
  const withBlurb = (labels: string[], panels: React.ReactNode[]) => ({
    labels,
    panels: panels.map((p, i) => (
      <div key={labels[i]}>
        <div className="step-blurb"><G text={c.steps[labels[i]] ?? ""} /></div>
        {p}
      </div>
    )),
  });
  const exec = withBlurb(["Frame", "Act", "Measure"],
    [<Frame key="f" b={c.brief} />, <Act key="a" c={c} />, <Measure key="m" b={c.brief} />]);
  const pro = c.lab ? withBlurb(PRO_STEPS, PRO_STEPS.map((s) =>
    s === "Frame" ? <Frame key={s} b={c.brief} />
      : s === "Act" ? (LAB_ACT.has(c.slug) ? <LabStep key={s} slug={c.slug} step="Act" /> : <Act key={s} c={c} />)
        : s === "Measure" ? <Measure key={s} b={c.brief} extra={<LabStep slug={c.slug} step="Measure" />} />
          : <LabStep key={s} slug={c.slug} step={s} />)) : null;
  return (
    <>
      <div className="eyebrow">
        {c.industry}
        <span className="task">{c.brief.lever}</span>
        <span className="task">{c.task}</span>
      </div>
      <h1 className="story-q">{c.question}</h1>
      <div className="story-why"><G text={c.why} /></div>
      <div className="story-data">{c.data}</div>
      {(c.synthetic || c.public) && (
        <div className="synth">
          <b>{c.synthetic ? "Illustrative data." : "Public data."}</b> {c.synthetic || c.public} {site.pages.illustrative}
        </div>
      )}
      {c.practice && <div className="practice"><b>From experience.</b> {c.practice}</div>}
      <ValueStrip c={c} />
      <div style={{ marginTop: "1rem" }}>
        <CaseViews exec={exec} pro={pro} proFooter={c.lab && <HowBuilt w={c.lab.walk} />} />
      </div>
      {LAB_URL && !c.lab && (
        <div style={{ marginTop: "1rem" }}>
        <Card title="See the full build" caption="Data, features, model, evaluation and deployment, with the scikit-learn code.">
          <a className="button" href={labLink(c.slug)} target="_blank" rel="noreferrer">Open {c.name} in the practitioner lab →</a>
        </Card>
        </div>
      )}
    </>
  );
}

import { Button, Card, Hero, Rows } from "@/components/ui";
import { LAB_URL, money, site } from "@/lib/data";

export default function Start() {
  const P = site.pages.start;
  return (
    <>
      <Hero page={P} />
      <p className="hero-note">{site.pages.illustrative}</p>
      <div className="cta-row">
        <Button href={`/cases/${site.cases.find((c) => c.name === P.cta.case)!.slug}`} primary>{P.cta.label} →</Button>
        <Button href="/levers">{P.cta.alt} →</Button>
      </div>
      <div className="grid">
        {P.problems.map((p) => (
          <Card key={p.tag}>
            <div className="eyebrow">{p.tag}</div>
            <div className="card-title big">{p.title}</div>
            <div className="problem">{p.body}</div>
            <Button href={`/${p.page}`}>{p.link} →</Button>
          </Card>
        ))}
      </div>

      <h2 className="section-h" id="cases">{P.cases_h}</h2>
      <div className="grid">
        {site.cases.map((c) => (
          <Card key={c.slug}>
            <div className="eyebrow">
              {c.industry}
              <span className="task">{c.lever}</span>
              <span className="task">{c.task}</span>
            </div>
            <div className="card-title" style={{ marginTop: ".3rem" }}>{c.question}</div>
            <Rows
              items={[
                ["Decision", c.decision],
                ["Value", `${money(c.value, c.cur)} a year against ${c.baseline.split(":")[0].toLowerCase()}`],
                ["Owner", c.owner],
              ]}
            />
            <Button href={`/cases/${c.slug}`}>Open {c.name} →</Button>
          </Card>
        ))}
      </div>
      <p className="note">{P.not_additive}</p>

      <Card title="How each case reads">
        <p className="problem">
          Three steps. <b>Frame</b> is the brief and the judgment calls, <b>Act</b> is the decision the model
          changes, <b>Measure</b> is how the value is proven and when to stop.
          {LAB_URL && (
            <>
              {" "}The full build of each, in ten steps from data to drift monitoring with the scikit-learn code, is in
              the <a href={LAB_URL} target="_blank" rel="noreferrer">practitioner lab</a>.
            </>
          )}
        </p>
      </Card>
    </>
  );
}

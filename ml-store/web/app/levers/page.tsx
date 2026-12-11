import Portfolio from "@/components/Portfolio";
import Tabs from "@/components/Tabs";
import { Card, Hero, Rows } from "@/components/ui";
import { site } from "@/lib/data";

export const metadata = { title: `Value levers · ${site.title}` };

const slugOf = Object.fromEntries(site.cases.map((c) => [c.name, c.slug]));

/** The eight levers, with dots for how much each matters in one industry. */
function LeverGrid({ industry }: { industry: string }) {
  return (
    <>
      <div className="card-cap">
        {site.pages.levers.formula} Dots show how much each lever matters in <b>{industry}</b>.
      </div>
      {["Revenue", "Cost"].map((group) => (
        <div key={group}>
          <h3 className="section-h" style={{ fontSize: 18, marginTop: ".6rem" }}>{group}</h3>
          <div className="grid" style={{ "--cols": 4 } as React.CSSProperties}>
            {site.levers
              .filter((l) => l.group === group)
              .map((l) => {
                const w = (l.weights as Record<string, number>)[industry];
                return (
                  <div key={l.key} className={`card lever${w === 3 ? " top" : ""}`}>
                    <div className="card-title">{l.name}</div>
                    <div className="dots" aria-label={`${w} of 3`}>
                      {[0, 1, 2].map((i) => <span key={i} className={i < w ? "dot on" : "dot"} />)}
                    </div>
                    <div className="card-cap">{l.decisions}</div>
                    {l.cases.length ? (
                      l.cases.map((c) => (
                        <a key={c} className="tag built" href={`/cases/${slugOf[c]}`} style={{ marginRight: 4 }}>{c}</a>
                      ))
                    ) : (
                      <span className="tag declined">no case yet</span>
                    )}
                  </div>
                );
              })}
          </div>
        </div>
      ))}
      <details>
        <summary>Why the levers weigh differently in {industry}</summary>
        <Rows items={site.levers.map((l) => [l.name, l.why] as [string, string])} />
      </details>
    </>
  );
}

export default function Levers() {
  const P = site.pages.levers;
  return (
    <>
      <Hero page={P} small />
      <Tabs label="Industry" labels={site.industries} panels={site.industries.map((i) => <LeverGrid key={i} industry={i} />)} />

      <h2 className="section-h">Choosing what to build</h2>
      <div className="grid" style={{ "--cols": 1 } as React.CSSProperties}>
        <Card title={P.rubric_h} caption={P.rubric_cap}>
          <Rows items={site.rubric.map((r) => [r.test, `${r.question} ${r.why}`] as [string, string])} />
        </Card>
        <Portfolio />
      </div>

      <h2 className="section-h">Common traps</h2>
      <div className="grid" style={{ "--cols": 3 } as React.CSSProperties}>
        {site.traps.map((t) => (
          <Card key={t.trap} title={t.trap}>
            <div className="card-cap">{t.detail}</div>
            <div className="eyebrow">Shown in: {t.shown_in}</div>
          </Card>
        ))}
      </div>
    </>
  );
}

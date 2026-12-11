import Tabs from "@/components/Tabs";
import { Button, Card, Hero, Rows } from "@/components/ui";
import { site } from "@/lib/data";

export const metadata = { title: `ML patterns · ${site.title}` };

const byName = Object.fromEntries(site.cases.map((c) => [c.name, c]));

function Pattern({ p }: { p: (typeof site.patterns)[number] }) {
  return (
    <div className="grid" style={{ gridTemplateColumns: "3fr 2fr" }}>
      <Card title={p.name} caption={p.question}>
        <Rows items={[["Decision", p.decision], ["Measured by", p.measured_by], ["Classic trap", p.trap], ["scikit-learn", p.sklearn]]} />
      </Card>
      {p.cases.length ? (
        <Card title={p.cases.length > 1 ? "Worked cases" : "Worked case"}>
          {p.cases.map((name) => {
            const c = byName[name];
            return (
              <div key={name} style={{ marginTop: ".4rem" }}>
                <div className="card-title">{c.question}</div>
                <div className="card-cap">{c.industry} · {c.lever}</div>
                <Button href={`/cases/${c.slug}`}>Open {name} →</Button>
              </div>
            );
          })}
        </Card>
      ) : (
        <Card title="Not built here" caption={site.pages.patterns.not_built}>{null}</Card>
      )}
    </div>
  );
}

export default function Patterns() {
  const P = site.pages.patterns;
  const { columns, cells } = site.matrix;
  const cell = (p: string, col: string) => cells.find((x) => x.pattern === p && x.column === col);
  return (
    <>
      <Hero page={P} small />
      <Card title="Patterns against levers" caption={P.matrix_cap}>
        <div className="scroll">
          <table className="ptable matrix">
            <thead>
              <tr><th>Pattern</th>{columns.map((c) => <th key={c}>{c}</th>)}</tr>
            </thead>
            <tbody>
              {site.patterns.map((p) => (
                <tr key={p.name}>
                  <td><b>{p.name}</b></td>
                  {columns.map((col) => {
                    const x = cell(p.name, col);
                    return (
                      <td key={col}>
                        {x?.case ? <a className="tag built" href={`/cases/${x.case}`}>{x.example}</a>
                          : x ? <span className="tag declined">{x.example}</span> : null}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
      <div style={{ marginTop: "1rem" }}>
        <Tabs label="Pattern" labels={site.patterns.map((p) => p.name)} panels={site.patterns.map((p) => <Pattern key={p.name} p={p} />)} />
      </div>
    </>
  );
}

// Built and declined ideas by weeks to build and value a year (log scale). Plain SVG, drawn at build time.
import { Card } from "@/components/ui";
import { money, site } from "@/lib/data";

const W = 820, H = 340, L = 64, R = 16, T = 12, B = 44;
const FLOOR = 12_000; // ideas with no measurable value sit on the "none" line
const x = (weeks: number) => L + ((weeks - 3) / 20) * (W - L - R);
const y = (v: number) => T + (1 - (Math.log10(Math.max(v, FLOOR)) - Math.log10(8e3)) / (Math.log10(2e7) - Math.log10(8e3))) * (H - T - B);

// Where each label sits, so they do not collide (as LABEL_POS in app.py)
const POS: Record<string, [number, number, "start" | "middle" | "end"]> = {
  "Trip times": [12, 4, "start"], Pricing: [-12, 4, "end"], Forecasting: [12, 0, "start"], "Lifetime value": [12, 8, "start"],
  Upsell: [-12, 4, "end"], Marketing: [0, -12, "middle"],
  "Real-time homepage personalisation": [-12, 4, "end"], "Gen-AI chatbot for booking changes": [12, 4, "start"],
};

export default function Portfolio() {
  const P = site.pages.levers;
  const cur = Object.fromEntries(site.cases.map((c) => [c.slug, c]));
  return (
    <Card title={P.portfolio_h} caption={P.portfolio_cap}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={P.portfolio_h} style={{ fontSize: 11 }}>
        {[FLOOR, 1e5, 1e6, 1e7].map((v, i) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="var(--reed)" strokeWidth={1.5} />
            <text x={L - 8} y={y(v) + 4} textAnchor="end" fill="var(--grey)">{["none", "A$100k", "A$1m", "A$10m"][i]}</text>
          </g>
        ))}
        {[5, 10, 15, 20].map((w) => (
          <text key={w} x={x(w)} y={H - B + 18} textAnchor="middle" fill="var(--grey)">{w}</text>
        ))}
        <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" fill="var(--ink)">Weeks to build</text>
        <line x1={x(12)} x2={x(12)} y1={T} y2={H - B} stroke="#9aa08c" strokeDasharray="5 4" />
        <line x1={L} x2={W - R} y1={y(150_000)} y2={y(150_000)} stroke="#9aa08c" strokeDasharray="5 4" />
        {site.portfolio.map((p) => {
          const cx = x(p.weeks), cy = y(p.value_aud ?? 0);
          const [dx, dy, anchor] = POS[p.name] ?? [0, -12, "middle"];
          return (
            <g key={p.name}>
              <title>{`${p.name}: ${p.value_aud ? money(p.value_aud) : "no measurable value"}, ${p.weeks} weeks`}</title>
              {p.status === "Built" ? (
                <rect x={cx - 7} y={cy - 7} width={14} height={14} fill="var(--cone)" stroke="var(--outline)" strokeWidth={2} />
              ) : (
                <circle cx={cx} cy={cy} r={7} fill="var(--cream)" stroke="#9aa08c" strokeWidth={2} />
              )}
              <text x={cx + dx} y={cy + dy} textAnchor={anchor} fill="var(--ink)">{p.name}</text>
            </g>
          );
        })}
      </svg>
      <details>
        <summary>The decisions: how each idea was scored, and why it was built or turned down</summary>
        <div className="scroll">
          <table className="ptable">
            <thead>
              <tr><th>Idea</th><th>Value a year</th><th>Weeks</th><th>Payback (months)</th><th>Why</th></tr>
            </thead>
            <tbody>
              {site.portfolio.map((p) => {
                const c = p.slug ? cur[p.slug] : null;
                const shown = c && c.cur !== "A$" ? `${money(c.value, c.cur)} (${money(c.value_aud)})`
                  : p.value_aud ? money(p.value_aud) : "none to measure";
                return (
                  <tr key={p.name}>
                    <td>
                      <b>{p.name}</b><br />
                      <span className={`tag ${p.status.toLowerCase()}`}>{p.status}</span> {p.lever}
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>{shown}</td>
                    <td>{p.weeks}</td>
                    <td>{p.payback_months === null ? "" : Math.round(p.payback_months)}</td>
                    <td>{p.why}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="card-cap">{P.scoring}</p>
      </details>
    </Card>
  );
}

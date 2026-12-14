// The 1200×630 card LinkedIn and Slack show when a link is shared. Drawn once at build time by next/og.
export const OG_SIZE = { width: 1200, height: 630 };

export function OgCard({ eyebrow, title, lines }: { eyebrow: string; title: string; lines: string[] }) {
  return (
    <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", justifyContent: "space-between",
                  background: "#f3f4e6", padding: 64, fontFamily: "sans-serif", color: "#2f3527" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 18 }}>
        <div style={{ width: 56, height: 56, background: "#c73f00", color: "white", borderRadius: 10, display: "flex",
                      alignItems: "center", justifyContent: "center", fontSize: 34, fontWeight: 700 }}>V</div>
        <div style={{ fontSize: 30, fontWeight: 700 }}>The Value Case</div>
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
        <div style={{ fontSize: 24, color: "#c73f00", fontWeight: 700, textTransform: "uppercase", letterSpacing: 2 }}>{eyebrow}</div>
        <div style={{ fontSize: 58, fontWeight: 700, lineHeight: 1.12, maxWidth: 1040 }}>{title}</div>
        {lines.map((l) => <div key={l} style={{ fontSize: 30, color: "#5b6350" }}>{l}</div>)}
      </div>
      <div style={{ fontSize: 24, color: "#5b6350" }}>Conor Curley · Illustrative data, built to show the method</div>
    </div>
  );
}

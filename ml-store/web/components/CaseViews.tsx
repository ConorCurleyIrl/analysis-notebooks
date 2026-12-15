"use client";
// A case's two views (as the app's lens toggle): Executive (Frame → Act → Measure) and, where the case has a lab,
// Practitioner (Frame, the eight build steps, Measure). Only the open step is mounted, so a step's queries run
// when it is opened. The address bar follows the view and step (?view=practitioner&step=predict), as in the app.
import { useEffect, useState } from "react";
import { EngineBadge } from "@/components/lab/kit";

type View = { labels: string[]; panels: React.ReactNode[] };
const slug = (s: string) => s.toLowerCase();

export default function CaseViews({ exec, pro, proFooter }: { exec: View; pro: View | null; proFooter?: React.ReactNode }) {
  const [view, setView] = useState<"executive" | "practitioner">("executive");
  const [step, setStep] = useState(0);
  const v = view === "practitioner" && pro ? pro : exec;

  useEffect(() => { // open the view and step in the link, if any
    const p = new URLSearchParams(window.location.search);
    const vw = p.get("view") === "practitioner" && pro ? "practitioner" : "executive";
    const labels = (vw === "practitioner" ? pro! : exec).labels.map(slug);
    setView(vw);
    setStep(Math.max(0, labels.indexOf(p.get("step") ?? "")));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const go = (vw: "executive" | "practitioner", i: number) => {
    setView(vw);
    setStep(i);
    const labels = (vw === "practitioner" ? pro! : exec).labels;
    const p = new URLSearchParams(window.location.search);
    p.set("view", vw);
    p.set("step", slug(labels[i]));
    window.history.replaceState(null, "", `?${p}`);
  };

  // Switching view keeps the same step when the other view has it (Frame, Act, Measure)
  const switchTo = (vw: "executive" | "practitioner") => {
    const target = vw === "practitioner" ? pro! : exec;
    go(vw, Math.max(0, target.labels.indexOf(v.labels[step])));
  };

  return (
    <div>
      {pro && (
        <div className="seg lens" role="tablist" aria-label="View">
          {(["executive", "practitioner"] as const).map((x) => (
            <button key={x} role="tab" aria-selected={view === x} onClick={() => switchTo(x)}>
              {x === "executive" ? "Executive · the decision" : "Practitioner · the full build"}
            </button>
          ))}
        </div>
      )}
      {view === "practitioner" && <EngineBadge />}
      <div className="seg" role="tablist" aria-label="Step">
        {v.labels.map((l, k) => (
          <button key={l} role="tab" aria-selected={k === step} onClick={() => go(view, k)}>
            {k + 1} · {l}
          </button>
        ))}
      </div>
      <div role="tabpanel">{v.panels[step]}</div>
      {view === "practitioner" && proFooter}
    </div>
  );
}

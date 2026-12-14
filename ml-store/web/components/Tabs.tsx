"use client";
// The one interactive piece of the content pages: show one of several panels, all rendered at build time.
import { useState } from "react";

export default function Tabs({
  labels,
  panels,
  numbered = false,
  label,
}: {
  labels: string[];
  panels: React.ReactNode[];
  numbered?: boolean;
  label: string;
}) {
  const [i, setI] = useState(0);
  return (
    <div>
      <div className="seg" role="tablist" aria-label={label}>
        {labels.map((l, k) => (
          <button key={l} role="tab" aria-selected={k === i} onClick={() => setI(k)}>
            {numbered ? `${k + 1} · ${l}` : l}
          </button>
        ))}
      </div>
      <div role="tabpanel">{panels[i]}</div>
    </div>
  );
}

// Everything the site shows comes from data/, written by ../export_json.py. Read at build time only.
import fs from "node:fs";
import path from "node:path";
import site from "@/data/site.json";

export { site };
export type CaseSummary = (typeof site.cases)[number];

export type CaseData = {
  slug: string;
  name: string;
  industry: string;
  task: string;
  question: string;
  why: string;
  data: string;
  synthetic: string;
  practice: string;
  brief: Record<string, string>;
  value: {
    value: number;
    cur: string;
    value_aud: number;
    value_sub: string;
    measure_sub: string;
    note: string | null;
    assumptions: string[];
    build: number;
    run: number;
    weeks: number;
    payback_months: number | null;
  };
  steps: Record<string, string>;
  act: unknown; // each case has its own shape; the Act components read it
};

export function getCase(slug: string): CaseData {
  const file = path.join(process.cwd(), "data", "cases", `${slug}.json`);
  return JSON.parse(fs.readFileSync(file, "utf8"));
}

// The Streamlit practitioner lab. Set NEXT_PUBLIC_LAB_URL in Vercel; links are hidden until it is set.
export const LAB_URL = process.env.NEXT_PUBLIC_LAB_URL ?? "";
export const labLink = (slug: string) => `${LAB_URL}/?case=${slug}&view=practitioner`;

/** A$247k, A$3.7m, −A$12k: the same format as the app. */
export function money(x: number, cur = "A$"): string {
  const sign = x < 0 ? "−" : "";
  const a = Math.abs(x);
  return a >= 1e6
    ? `${sign}${cur}${(a / 1e6).toFixed(1)}m`
    : `${sign}${cur}${Math.round(a / 1e3).toLocaleString("en-AU")}k`;
}

export function payback(months: number | null): string {
  if (months === null) return "not on these numbers";
  if (months < 1) return "under a month";
  const m = Math.round(months);
  return `${m} month${m === 1 ? "" : "s"}`;
}

const esc = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const reEsc = (s: string) => s.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
const glossary = site.glossary as Record<string, string>;
const terms = Object.keys(glossary).sort((a, b) => b.length - a.length);

/** Escape text, then give the first use of each glossary term a hover definition (as gloss() in app.py). */
export function gloss(text: string): string {
  let html = esc(text);
  for (const term of terms) {
    const caseSensitive = term[0] !== term[0].toLowerCase();
    const re = new RegExp(`(?<![\\w-])${reEsc(esc(term))}(?![\\w-])`, caseSensitive ? "" : "i");
    const parts = html.split(/(<[^>]+>)/);
    let depth = 0;
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      if (p.startsWith("<abbr")) depth++;
      else if (p.startsWith("</abbr")) depth--;
      else if (!p.startsWith("<") && depth === 0) {
        const m = re.exec(p);
        if (m) {
          parts[i] =
            p.slice(0, m.index) + `<abbr title="${esc(glossary[term])}">${m[0]}</abbr>` + p.slice(m.index + m[0].length);
          break;
        }
      }
    }
    html = parts.join("");
  }
  return html;
}

// Formatting shared by build-time pages and the browser-side Act charts (no file access here).
import site from "@/data/site.json";

/** A$247k, A$3.7m, −A$12k: the same format as the app. */
export function money(x: number, cur = "A$"): string {
  const sign = x < 0 ? "−" : "";
  const a = Math.abs(x);
  return a >= 1e6
    ? `${sign}${cur}${(a / 1e6).toFixed(1)}m`
    : `${sign}${cur}${Math.round(a / 1e3).toLocaleString("en-AU")}k`;
}

/** Dollars as people say them: exact below A$10k, then A$767k or A$2.6m (as aud() in app.py). */
export const aud = (x: number) =>
  Math.abs(x) >= 10_000 ? money(x) : `${x < 0 ? "−" : ""}A$${Math.round(Math.abs(x)).toLocaleString("en-AU")}`;

export const pct = (x: number, nd = 0) => `${(x * 100).toFixed(nd)}%`;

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

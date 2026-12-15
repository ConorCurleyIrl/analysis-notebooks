// Everything the site shows comes from data/, written by ../export_data.py. Read at build time only.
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
  synthetic: string | null;
  public: string | null;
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
  /** The practitioner lab's small numbers (null until a case's lab is ported); its rows are parquet in public/data. */
  lab: {
    kind: string;
    walk: { steps: string[][]; code: string; tools: string[][]; try_this: string[] };
    [k: string]: unknown;
  } | null;
};

export function getCase(slug: string): CaseData {
  const file = path.join(process.cwd(), "data", "cases", `${slug}.json`);
  return JSON.parse(fs.readFileSync(file, "utf8"));
}

// The Streamlit practitioner lab. Set NEXT_PUBLIC_LAB_URL in Vercel; links are hidden until it is set.
export const LAB_URL = process.env.NEXT_PUBLIC_LAB_URL ?? "";
export const labLink = (slug: string) => `${LAB_URL}/?case=${slug}&view=practitioner`;

export { aud, gloss, money, payback, pct } from "@/lib/format";

"use client";
// One step of a case's practitioner lab. Each lab is its own chunk, loaded only when a practitioner step opens,
// so the executive view never downloads the lab code (or, through it, DuckDB-WASM).
import dynamic from "next/dynamic";
import { Pending } from "@/components/lab/kit";

type Lab = React.ComponentType<{ step: string }>;
const loading = () => <Pending height={420} />;

const LABS: Record<string, Lab> = {
  upsell: dynamic(() => import("./upsell/Lab"), { ssr: false, loading }),
  marketing: dynamic(() => import("./marketing/Lab"), { ssr: false, loading }),
  "lifetime-value": dynamic(() => import("./lifetime-value/Lab"), { ssr: false, loading }),
  pricing: dynamic(() => import("./pricing/Lab"), { ssr: false, loading }),
  forecasting: dynamic(() => import("./forecasting/Lab"), { ssr: false, loading }),
  "trip-times": dynamic(() => import("./trip-times/Lab"), { ssr: false, loading }),
};

export default function LabStep({ slug, step }: { slug: string; step: string }) {
  const L = LABS[slug];
  return L ? <L step={step} /> : null;
}

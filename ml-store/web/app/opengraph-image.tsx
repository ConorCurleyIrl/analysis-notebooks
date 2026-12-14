import { ImageResponse } from "next/og";
import { OG_SIZE, OgCard } from "@/components/OgCard";
import { site } from "@/lib/data";

export const dynamic = "force-static";
export const size = OG_SIZE;
export const contentType = "image/png";
export const alt = site.pages.start.hero;

export default function Image() {
  return new ImageResponse(
    <OgCard eyebrow="Six worked cases" title={site.pages.start.hero}
            lines={["Pick the lever, change a decision, measure it against a control."]} />, size);
}

import { ImageResponse } from "next/og";
import { OG_SIZE, OgCard } from "@/components/OgCard";
import { getCase, money, site } from "@/lib/data";

export const dynamic = "force-static";
export const size = OG_SIZE;
export const contentType = "image/png";
export const generateStaticParams = () => site.cases.map((c) => ({ slug: c.slug }));

export default async function Image({ params }: { params: Promise<{ slug: string }> }) {
  const c = getCase((await params).slug);
  return new ImageResponse(
    <OgCard eyebrow={`${c.name} · ${c.brief.lever}`} title={c.question}
            lines={[`${money(c.value.value, c.value.cur)} a year against ${c.brief.baseline.split(":")[0].toLowerCase()}`]} />,
    size);
}

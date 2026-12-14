import type { Metadata } from "next";
import { Inter, Pixelify_Sans } from "next/font/google";
import Nav from "@/components/Nav";
import { LAB_URL, site } from "@/lib/data";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
const pixel = Pixelify_Sans({ subsets: ["latin"], weight: ["500", "600", "700"], variable: "--font-pixel" });

// Link previews (LinkedIn, Slack) need absolute image URLs. Vercel sets VERCEL_PROJECT_PRODUCTION_URL at build time.
const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL
  ?? (process.env.VERCEL_PROJECT_PRODUCTION_URL ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}` : "http://localhost:3000");

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: site.title,
  description: site.pages.start.hero,
  openGraph: { title: site.title, description: site.pages.start.sub, type: "website", locale: "en_AU" },
  twitter: { card: "summary_large_image" },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en-AU" className={`${inter.variable} ${pixel.variable}`}>
      <body>
        <div className="page">
          <div className="brand">
            <div className="brand-left">
              <div className="brand-tile">V</div>
              <div>
                <div className="brand-word">{site.title}</div>
                <div className="brand-sub">{site.pages.tagline}</div>
              </div>
            </div>
            <div className="brand-right">
              <div>
                <div className="brand-name">Conor Curley</div>
                <div className="brand-role">{site.pages.role}</div>
              </div>
              <div className="brand-links">
                <a href="https://www.linkedin.com/in/ccurleyds" target="_blank" rel="noreferrer">LinkedIn</a>
                <a href="https://github.com/ConorCurleyIrl" target="_blank" rel="noreferrer">GitHub</a>
              </div>
            </div>
          </div>
          <Nav cases={site.cases.map((c) => ({ slug: c.slug, name: c.name }))} />
          <main>{children}</main>
          <footer className="footer">
            {site.pages.about}{" "}
            <a href="https://www.linkedin.com/in/ccurleyds" target="_blank" rel="noreferrer">LinkedIn</a>
            {" · "}
            <a href="https://github.com/ConorCurleyIrl" target="_blank" rel="noreferrer">GitHub</a>
            <br />
            {site.pages.data_footer}
            {LAB_URL && (
              <>
                {" "}The full builds, with the scikit-learn code, are in the{" "}
                <a href={LAB_URL} target="_blank" rel="noreferrer">practitioner lab</a>.
              </>
            )}
          </footer>
        </div>
      </body>
    </html>
  );
}

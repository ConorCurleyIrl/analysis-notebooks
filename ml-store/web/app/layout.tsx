import type { Metadata } from "next";
import { Inter, Pixelify_Sans } from "next/font/google";
import Nav from "@/components/Nav";
import { LAB_URL, site } from "@/lib/data";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
const pixel = Pixelify_Sans({ subsets: ["latin"], weight: ["500", "600", "700"], variable: "--font-pixel" });

export const metadata: Metadata = { title: site.title, description: site.pages.tagline };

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
                <div className="brand-role">Head of Data &amp; Analytics</div>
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
            Synthetic data, illustrative costs.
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

// Small building blocks shared by every page. All render at build time.
import Link from "next/link";
import { gloss } from "@/lib/format";

/** Text with glossary hovers. */
export const G = ({ text }: { text: string }) => <span dangerouslySetInnerHTML={{ __html: gloss(text) }} />;

export function Hero({ page, small }: { page: { badge: string; hero: string; sub: string }; small?: boolean }) {
  return (
    <header className="hero-block">
      <div className="badge">{page.badge}</div>
      <h1 className={small ? "hero small" : "hero"}>{page.hero}</h1>
      <p className="hero-sub">{page.sub}</p>
    </header>
  );
}

export function Card({ title, caption, children }: { title?: string; caption?: string; children: React.ReactNode }) {
  return (
    <section className="card">
      {title && <div className="card-title">{title}</div>}
      {caption && <div className="card-cap">{caption}</div>}
      {children}
    </section>
  );
}

/** Label and text rows, as card_rows() in app.py. */
export function Rows({ items }: { items: [string, string][] }) {
  return (
    <div>
      {items.map(([k, v]) => (
        <div className="card-row" key={k}>
          <b>{k}</b>
          <G text={v} />
        </div>
      ))}
    </div>
  );
}

export function Finding({ text }: { text: string }) {
  return (
    <div className="finding">
      <span className="finding-label">Key finding</span>
      <G text={text} />
    </div>
  );
}

export const Button = ({ href, primary, children }: { href: string; primary?: boolean; children: React.ReactNode }) =>
  href.startsWith("http") ? (
    <a className={primary ? "button primary" : "button"} href={href} target="_blank" rel="noreferrer">
      {children}
    </a>
  ) : (
    <Link className={primary ? "button primary" : "button"} href={href}>
      {children}
    </Link>
  );

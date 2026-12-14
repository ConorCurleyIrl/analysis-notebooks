"use client";
// Page navigation; on a case page a second row picks the case.
import Link from "next/link";
import { usePathname } from "next/navigation";

export default function Nav({ cases }: { cases: { slug: string; name: string }[] }) {
  const path = usePathname();
  const pages = [
    ["/", "Start"],
    ["/levers", "1 · Value levers"],
    ["/patterns", "2 · ML patterns"],
    [`/cases/${cases[0].slug}`, "3 · Cases"],
  ];
  const on = (href: string) => (href.startsWith("/cases") ? path.startsWith("/cases") : path === href);
  return (
    <nav>
      <div className="mainnav">
        {pages.map(([href, label]) => (
          <Link key={href} href={href} aria-current={on(href) ? "page" : undefined}>
            {label}
          </Link>
        ))}
      </div>
      {path.startsWith("/cases") && (
        <div className="seg casenav">
          {cases.map((c) => (
            <Link key={c.slug} href={`/cases/${c.slug}`} aria-current={path === `/cases/${c.slug}` ? "page" : undefined}>
              {c.name}
            </Link>
          ))}
        </div>
      )}
    </nav>
  );
}

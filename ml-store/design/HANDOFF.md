# The Value Case: landing page redesign handoff

Implement the redesigned landing page shown in `design/Main.dc.html` in this Next.js site.
The design file is a self-contained HTML mockup (a "Design Component"). Treat it as the visual and behavioural spec, not as code to paste in:
its `{{holes}}`, `<sc-for>` loops and `class Component extends DCLogic` script map onto React state and components.

Before changing anything, explore the repo: find the landing page, the shared layout/header/nav, the case data, and how styles are done (CSS modules, Tailwind, globals). Follow the existing conventions.

## Positioning (keep the tone)

- Thesis: **the deeper an organisation understands its value pools, and the mechanisms that drive them, the more ML and AI can lift performance.**
- Story on every page: value pool (where the opportunity sits) → core mechanism (what drives the value, what needs to improve) → ML improves it → measured against a control → outcome data compounds into a data moat.
- Tone: understated, plain, Australian/British English. No loud marketing language.
- "Levers" becomes "value pools" in the copy. If routes are renamed (e.g. `/levers` → `/value-pools`), add redirects so existing links keep working.

## Visual system

- Fonts: Bricolage Grotesque 800 for headings and the big A$ figures; Inter for body. Load with `next/font/google`.
- Colours: ink `#23261f`, card cream `#fbfaf0`, page mint `#e4eee2` with a dot grid (`radial-gradient(#c3d3c0 1.2px, transparent 1.2px)`, 20px), accent orange `#c2410c`, accent text `#a63c0c`, tint `#fde6d6`, muted text `#3d4138` / `#4a4e44`.
- Cards: 2px ink border, 14–16px radius, hard offset shadow `4px 4px 0 #23261f`.
- Max content width 1160px.

## Sections, top to bottom

1. Header and nav (as now; nav label "1 · Value pools").
2. Hero, two columns:
   - Left: H1 "ML lifts what you understand", the thesis paragraph, primary button "Start with the {case} case →" (follows the current selection), secondary "See the eight levers", a small illustrative-data note.
   - Right: **the value map** (see Behaviour).
3. "Six mechanisms, sized by the value they unlock": a bento grid where tile size follows annual value (Trip times 2×2, Pricing 2×1, then Marketing, Forecasting, Lifetime value, Upsell at 1×1, plus a 2×1 "Every case reads in three steps: Frame, Act, Measure" tile). Each tile, in order: mechanism label, business question (large), A$ value (count-up), baseline line, payback + build/run cost, owner · industry · technique (small), "Open … →" button.
4. "From value pool to mechanism": three steps (Find the value pool / Name the core mechanism / Improve it, and measure), each ending with "What builds up: …".
5. Footer note (values aren't additive; synthetic data except Trip times).

## Behaviour

**Value map.** Three columns: Value pool (8) → Core mechanism (6) → Worked case (6), plus a role picker above it: Commercial, Finance, Marketing, Customer, Operations (default Commercial).
- Hovering, focusing or tapping a pool, or clicking a role, selects a set of cases. Their pools are marked on, their mechanisms and cases are highlighted, the rest fade, and the matching bento tiles get an orange outline while the others fade.
- A caption under the map reads: pools → mechanisms → "improved with" patterns → cases with value and payback.
- Pools with no case (Win customers, Cost to serve, Cost of risk) have a dashed border, and the caption says no worked case yet.

**Motion.** All of it is off under `prefers-reduced-motion`.
- Press effect on buttons and tiles: lift on hover (`translate(-2px,-2px)`, shadow 6px), sink on active (`translate(4px,4px)`, shadow 0).
- A$ figures count up with ease-out cubic over about 1.5s **when the bento scrolls into view** (IntersectionObserver).
- Sections rise in on scroll: CSS `animation-timeline: view()` with a plain fade fallback. Animate `translate`, not `transform`, so it doesn't fight the press effect.
- Arrows in the map headers pulse gently.

**Mobile.** Under about 820px the map columns, bento and steps stack into one column.

## Data (from the live case pages; keep it in one place, e.g. `lib/cases.ts`)

| Case | Pool | Mechanism | Patterns | A$/yr | Payback | Build | Run/yr | Baseline | Owner |
|---|---|---|---|---|---|---|---|---|---|
| Trip times | Cost to operate | How much journey time varies | range, plan ahead | 5.4m | 3 mo | 150k | 50k | last month's median time for the route | Head of Rider Product |
| Pricing | Price | How demand responds to price | prove it worked, optimise | 3.7m | 3 mo | 110k | 25k | cost-plus pricing | Chief Commercial Officer |
| Marketing | Cost of marketing | What marketing spend actually adds | prove it worked | 1.4m | 4 mo | 60k | 20k | last-click reporting | CMO |
| Forecasting | Cost to operate | What drives bookings and margin | plan ahead, optimise | 767k | 5 mo | 120k | 30k | last year plus growth | CFO and CMO |
| Lifetime value | Keep customers | Why customers leave, and what they are worth | what a customer is worth, score and rank | 517k | 5 mo | 100k | 25k | an untargeted offer | Chief Customer Officer |
| Upsell | Grow customers | Who a sales call will actually change | uplift, score and rank | 247k | 8 mo | 90k | 20k | the usual propensity list | Head of Business Sales |

Roles: Commercial = Pricing + Upsell, Finance = Forecasting + Pricing, Marketing = Marketing + Forecasting, Customer = Lifetime value + Upsell, Operations = Trip times + Forecasting.

## Done when

- The page matches the design at 1280px and works at 375px.
- Keyboard: every pool and role is a real `<button>`, focus shows, and Tab moves through the map.
- Body text contrast is at least 4.5:1.
- Reduced motion turns off all animation, and the figures show their final values.
- `npm run build` and the lint step pass. Show screenshots or a preview URL before merging.

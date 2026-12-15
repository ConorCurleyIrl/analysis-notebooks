# The Value Case: machine learning that moves business measures

**Conor Curley · AI & Data Leader · ex-Head of Data & Analytics** · [LinkedIn](https://www.linkedin.com/in/ccurleyds)

I've seen plenty of ML projects deliver a good model and very little value, usually because the work wasn't tied
to a lever that drives profit, or nobody measured whether it changed anything. The Value Case works through both
steps:

1. **Aligning to value levers.** Every business has a handful of levers (win, keep and grow customers, price,
   and the costs of serving, operating, marketing and risk), and they weigh differently by industry. Choose
   the few problems where a better decision moves one of them, with an owner, a baseline and a way to prove it.
2. **Improving the levers with data and ML.** Eight ML patterns come up again and again, each with its own
   question, decision and trap. Six are worked end to end here with scikit-learn 1.10.

![The Value Case, Start here](docs/value-case.jpg)

## How it reads

- **Start here:** the two problems and the six cases, each with its lever, value and owner.
- **1 · Value levers:** the lever tree (profit = win + keep + grow + price − serve − operate − market − risk),
  weighted for travel, health insurance, logistics, grocery or ride-hailing; six questions to ask before any
  data is pulled; built and declined ideas by value and effort; and six common traps.
- **2 · ML patterns:** eight patterns against eight levers, each with the decision it supports, how it is
  measured, its classic trap and the scikit-learn behind it, linked to the worked cases.
- **Cases:** six cases. Each opens with a **Value at stake** strip (value a year, measure, baseline, payback,
  owner) and a view switch: **Executive** (Frame → Act → Measure) or **Practitioner** (Frame, the eight build
  steps below, then Measure). Every step opens with a **Key finding**; terms such as uplift, hold-out and P90
  have hover definitions.
- **Under the hood:** the scikit-learn toolkit by case, a glossary, how the app runs, the environment and data
  sources.

## The cases

| Case | Question | Lever | ML pattern | Value at stake a year | Owner |
|---|---|---|---|---|---|
| **Upsell** | Who should we call, based on who the call will actually change? | Grow value per customer | Who to treat (uplift) | A$247k over the usual propensity list | Head of Business Sales |
| **Lifetime value** | Which customers are worth keeping, and who is about to leave? | Keep customers | Score and rank | A$517k over an untargeted retention offer | Chief Customer Officer |
| **Pricing** | How far can a price move before customers walk? | Price and margin | What a lever is worth (double ML) | A$3.7m from one regular-price review, against cost-plus pricing | Chief Commercial Officer |
| **Marketing** | How much does brand search add, compared with what the dashboard shows? | Marketing efficiency | Prove it worked (geo test, synthetic control) | A$1.4m a year from cutting brand search to defensive cover | Chief Marketing Officer |
| **Forecasting** | What will our flight bookings and margin be next financial year, and what drives them? | Plan and operate | Plan ahead (driver-based forecast) | A$767k more contribution from the same marketing budget; the bigger value is the plan others build on | CFO and CMO |
| **Trip times** | How long will a trip take, with a range you can plan staff around? | Plan and operate | A number with a range (quantiles) | A$5.4m in fewer badly late rides than a lookup-table quote | Head of Rider Product |

The data is illustrative, built to show the method so you can click through and see how each choice changes the
answer. Trip times uses real NYC TLC taxi records; the other five use synthetic data generated in this repo, with
the true effects known so every estimate can be compared with the known answer. None of it is based on any
employer's data. Values are worked out from each model's own estimate, use illustrative costs that each case
shows, include a three-month rollout in payback, and are not additive across cases.

**Frame** is the brief agreed before any data is pulled: the decision, its owner, the measure, the baseline,
and the judgment calls (why this problem, what was said no to, what a non-ML answer would be, why not an LLM,
the risks). **Measure** is how the value is proven after launch: the hold-out or A/B design (with the sample
size it needs), the benefit KPI, the leading signal, model health, the review cadence and the point at which
the model is switched off. For the health fund it adds the governance a regulated insurer needs: what the
scores may and may not be used for under community rating, and a fairness check by age band.

## The build steps (Practitioner view)

1. **Data:** what is known, when, and what the outcome is.
2. **Explore:** the patterns a model should find, before any model. Aggregated by DuckDB straight from parquet.
3. **Features:** the leakage rule, then feature engineering inside scikit-learn pipelines: periodic
   `SplineTransformer` seasonality, adstock and ratio targets, `TargetEncoder` with cross-fitting and its
   shrinkage, one-hot encoding and imputation, `mutual_info_classif` screening, `get_feature_names_out`.
4. **Model:** model development. A `DummyRegressor`/`DummyClassifier` floor, candidates compared on the same
   folds with `cross_validate`, `RandomizedSearchCV` (with several metrics, refit on one), a
   `learning_curve`, and S-learner vs T-learner designs for uplift.
5. **Evaluate:** held-out data used the way the model would be: time-series backtests and a later test
   period, next-month tests, `calibration_curve` and Brier score, `mean_pinball_loss`, conformal coverage,
   residuals by weekday, uplift by decile against the truth.
6. **Predict:** describe a case and re-score live.
7. **Act:** turn scores into a decision: a price list, a budget, a plan, a quoting rule, a retention list, a call list.
8. **Deploy:** the versioned joblib artefact, its load time and request latency, a model card, the input
   contract a service should enforce, a population-stability (PSI) drift monitor with a "simulate drift"
   switch, and a minimal FastAPI service to copy.

## Look and feel

The app uses the PathSense design system: a sage field, cream cards with olive outlines and solid offset
shadows, Pixelify Sans for numbers and titles, Inter for reading, and one traffic-cone orange accent for
actions and "your pick". The theme lives in `.streamlit/config.toml`; component styles are in `app.py`.

## The synthetic data

Public data does not exist for bookings, member value or campaign outcomes, so five datasets are generated by
`make_synthetic_data.py` and committed as parquet in `data/synthetic/` (about 3 MB, seeded so they rebuild
identically). Each tab that uses one says so at the top. Company names are fictional and no real company's or
customer's data is used.

- **travelbooker_daily.parquet:** daily flight bookings at TravelBooker, a fictional Australian online travel
  agent, for FY22 to FY26 plus the FY27 plan inputs: bookings by new, returning and recovered customers; paid
  search, brand and discount spend; airfares; route openings and closures; the active customer base; a launched
  capability; last-click attribution counts; hotel, insurance and car hire attachments; and the FY26 plan as set
  in June 2025.
- **health_members.parquet:** private health insurance policies at 30 June 2025, following the Australian
  market design (hospital tiers, extras, excess, Lifetime Health Cover loading, the income-tested rebate);
  about 8% of members lapse a year and claims run at about 80% of premium.
- **parcel_shippers.parquet:** small-business accounts of a parcel carrier, half called at random with a
  contract offer; each account's true uplift is stored so the model can be checked against it.
- **grocery_prices.parquet:** two years of weekly sales for 48 products in 40 stores of Harvest Lane, a
  fictional grocery chain. Prices follow the pricing team's rules (discount into peaks, higher in affluent
  stores, pass on costs), so price is confounded with demand; each product's true elasticity is stored.
- **travelbooker_geo.parquet:** daily bookings in 40 Australian regions with an eight-week test in which
  brand-keyword search was switched off in 12 regions chosen at random within size bands; the true effect
  (1.5% of bookings) is known.

Every effect that drives the outcomes is written out in the generator, so the models' explanations can be
checked against the truth.

## Run it

Requires Python 3.12 or later (scikit-learn 1.10 needs it).

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
python app.py           # starts Streamlit from this folder, with the PathSense theme
```

`streamlit run app.py` also works when run from this folder, so `.streamlit/config.toml` is read.

**First run.** The Trip times case downloads two months of NYC taxi data into `data/raw` (about 120 MB). Each tab
trains its models once, including its hyperparameter search and learning curve, and saves them to
`data/cache` with joblib: about two minutes for Trip times and Marketing (placebo tests), a minute or so
for Forecasting, Lifetime value and Pricing, seconds for Upsell. After that every tab opens in seconds and every control re-scores in well under a
second. `data/raw` is git-ignored. The trained models in `data/cache` are committed, so a fresh deployment
loads them instead of retraining; they match the pinned versions in `requirements.txt`, and if one fails to
load the app retrains it. **Under the hood** lists what is cached.

## Files

- `app.py`: the Streamlit app (layout, charts, models).
- `content.py`: every case brief, assumption, lever, pattern and declined idea, as plain Python data with no
  Streamlit, so other tools (such as a static site's export script) read the same source.
- `make_synthetic_data.py`: rebuilds the synthetic datasets.
- `export_data.py`: writes everything the site reads, using the same models and content as the app: JSON for
  text and small numbers in `web/data` (`site.json`, one file per case, `manifest.json`), and parquet for rows in
  `web/public/data` (`raw/` datasets, `model/<case>/` scores on every row, `grid/<case>` Predict lookups). Run
  `python export_data.py` (or `--only upsell`) after changing either, and commit both folders. Importing `app.py`
  draws nothing (the page is drawn in `main()`, which only Streamlit runs), so the export can reuse its models.
- `web/`: the site (Next.js), described below.

## The site (`web/`)

The overview, the levers and patterns pages, and each case in two views: **Executive** (Frame → Act → Measure)
and, for cases whose lab is ported, **Practitioner** (Frame, the eight build steps, Measure). It is a static export
(no server, no Python at run time), so Vercel serves it from its CDN.

The practitioner lab runs **DuckDB-WASM in the browser**: every chart is a SQL query on the parquet files, fetched
over HTTP range requests, so a query reads only the columns and row groups it needs. The engine (about 7 MB
compressed) loads only when a practitioner step opens; the executive view never downloads it. Predict looks up
the trained models' scores over a grid of inputs (`grid/<case>.parquet`), so it answers in tens of milliseconds
without a model server.

```bash
cd web
npm install
npm run dev        # http://localhost:3000 (copies DuckDB-WASM into public/duckdb first)
npm run build      # writes the static site to web/out
npm start          # serves web/out
```

- `lib/data.ts`: reads `data/`, and formats money and glossary hovers the same way as the app.
- `lib/duckdb.ts`, `lib/useQuery.ts`: the in-browser engine (lazy, one per page) and a React hook that runs SQL.
- `lib/psi.ts`: the drift monitor's population stability index, ported from `psi()` in `app.py`.
- `app/`: one file per page: `page.tsx` (start), `levers/`, `patterns/`, `cases/[slug]/` (one page per case).
- `components/`: shared pieces. `CaseViews.tsx` switches view and step (`?view=practitioner&step=predict`).
- `components/charts/`: the ECharts wrapper and the PathSense chart theme.
- `components/lab/`: the lab's building blocks and the Deploy step every case shares.
- `components/cases/<case>/Lab.tsx`: a case's practitioner steps (Upsell so far; the others still link out).
- `components/act/`: the Act step of each case (Upsell on ECharts, the rest on Recharts until ported). Upsell and Marketing recompute in the
  browser (their profit formulas are a few lines, ported from `app.py`), so their sliders are live. Pricing reads
  one of 19 precomputed guardrail plans, Forecasting offers six precomputed scenarios, and Lifetime value and Trip times
  are fixed. Anything that needs a trained model stays in the practitioner lab.

On Vercel, set the root directory to `ml-store/web` and `NEXT_PUBLIC_LAB_URL` to this app's address. The
"See the full build" links stay hidden until it is set.

## Links into the app

Any view can be opened directly, and the address bar follows what is on screen:

- `?page=start`, `?page=levers`, `?page=patterns`, `?page=cases`, `?page=hood`
- `?case=upsell`, `lifetime-value`, `pricing`, `incrementality`, `forecasting` or `trips`, with
  `&view=executive` or `&view=practitioner`

## Data sources and licences

| Tab | Source | Licence |
|---|---|---|
| Trip times | [NYC TLC trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | NYC open data |
| Upsell, Lifetime value, Pricing, Marketing, Forecasting | Synthetic, generated by `make_synthetic_data.py` in this repo | Synthetic |

## Notes

- Results on the synthetic tabs describe the synthetic data. They show the method, not any company's numbers.
- Downloads use the `certifi` certificate bundle, so they work on machines with an out-of-date system store.

## Credits

The tab layout and original choice of use cases were inspired by Plotly's article
[scikit-learn Demo: Machine Learning in Python](https://plotly.com/blog/scikit-learn/). This is an
independent implementation in Streamlit.

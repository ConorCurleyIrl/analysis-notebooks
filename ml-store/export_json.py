"""Write the data behind the static Value Case site (Next.js, in ./web) as JSON.

Python does the maths once; the site only reads these files. Run it after any change to the models or to
content.py, then commit web/data:

    python export_json.py

It uses the same code and trained models as the Streamlit app (data/cache), so the site and the app always agree.
Outputs, in web/data/:
    site.json              text and assumptions from content.py, the portfolio, levers, patterns and glossary
    cases/<slug>.json      one per case: brief, value at stake, and the numbers its Act step needs
"""
from __future__ import annotations

import ast
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.getLogger("streamlit").setLevel(logging.ERROR)  # "no runtime" notices: expected outside `streamlit run`

import app  # noqa: E402  (the models; importing it draws nothing, see app.main)
import content as C  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "web" / "data"
SLUG = {n: n.lower().replace(" ", "-") for n in C.CASE_ORDER}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def r(x, nd=0):
    """Round for JSON: whole dollars and counts by default, more places for rates."""
    if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
        return [r(v, nd) for v in list(x)]
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    v = round(float(x), nd)
    return int(v) if nd <= 0 else v


def write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  {path.relative_to(HERE)}  {path.stat().st_size / 1024:,.0f} KB")


def step_blurbs() -> dict:
    """The one-line description of each step, read from the stepper() calls in app.py (all plain strings)."""
    out = {}
    for node in ast.walk(ast.parse((HERE / "app.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "stepper":
            out[node.args[0].value] = ast.literal_eval(node.args[2])
    return out


def value_at_stake(name: str, v: dict) -> dict:
    """The value strip: the same sums as app.value_strip, without drawing it."""
    build, run = C.BUILD_COST[name], C.RUN_COST[name]
    months = C.payback_months(build, run, v["value"])
    fx = C.AUD_PER_USD if v["cur"] == "US$" else 1
    return dict(value=r(v["value"], -3), cur=v["cur"], value_aud=r(v["value"] * fx, -3),
                value_sub=v["value_sub"], measure_sub=v["measure_sub"], note=v.get("note"),
                assumptions=v["assumptions"], build=build, run=run, weeks=C.BUILD_WEEKS[name],
                payback_months=r(months, 1))


# --------------------------------------------------------------------------
# The Act step of each case: what the page draws, and what its controls need
# --------------------------------------------------------------------------
def act_upsell(D) -> dict:
    """Profit = extra contracts × margin − calls × cost per call. The site does this sum live from the curves."""
    curves = {k: dict(share=r(x, 4), calls=r(kk), extra=r(extra, 2)) for k, (x, kk, extra) in D["curves"].items()}
    return dict(kind="upsell", curves=curves, uplift="Uplift model (T-learner)", response="Response model",
                n_test=int(D["n_test"]), n_all=int(len(D["d"])),
                controls=dict(margin=dict(min=100, max=3000, step=50, value=app.UP_MARGIN),
                              call=dict(min=10, max=200, step=5, value=app.UP_CALL)),
                campaigns=app.CAMPAIGNS)


def act_pricing(D) -> dict:
    """Every guardrail the slider offers (2–20%) is precomputed: 19 small price lists."""
    prod, base = D["prod"], D["base"]
    plans = {}
    for guard in range(2, 21):
        plan = app.price_plan(base, prod[app.DML_E], guard)
        gain = app.margin_gain(plan)
        naive = app.margin_gain(app.price_plan(base, prod[app.NAIVE_E], guard))
        by = pd.DataFrame({"dml": gain.groupby(plan["category"]).sum(),
                           "naive": naive.groupby(plan["category"]).sum()}).reindex(app.PR_CATS)
        units = (plan["units"] * (plan["new_price"] / plan["price"]) ** plan["truth"]).sum() / plan["units"].sum() - 1
        t = plan.assign(product=plan.index).sort_values("change", key=np.abs, ascending=False)
        plans[str(guard)] = dict(
            margin=r(gain.sum()), margin_naive=r(naive.sum()),
            up=int((plan["change"] > 0.001).sum()), down=int((plan["change"] < -0.001).sum()), units=r(units, 4),
            by_category=[dict(category=c, dml=r(by.loc[c, "dml"]), naive=r(by.loc[c, "naive"])) for c in app.PR_CATS],
            prices=[dict(product=str(p.product), category=str(p.category), today=r(p.price, 2),
                         new=r(p.new_price, 2), change=r(p.change, 4)) for p in t.itertuples()])
    return dict(kind="pricing", default_guard=app.PR_GUARD, plans=plans)


def act_incrementality(D) -> dict:
    """brand_case() is five lines of arithmetic, so the site ports it and the sliders stay live."""
    lo, hi = D["ci"]
    return dict(kind="incrementality", lift=r(D["M"]["lift"], 5), lo=r(lo, 5), hi=r(hi, 5),
                nat_day=r(D["nat_day"], 1), spend_yr=r(D["spend_yr"]), claimed=r(D["claimed"], 5),
                controls=dict(keep=dict(min=0, max=100, step=10, value=int(app.DEFENSIVE_SHARE * 100)),
                              margin=dict(min=20, max=80, step=1, value=app.MARGIN_PER_BOOKING)))


def act_trips(D) -> dict:
    y, rules = D["y_test"], D["quotes"]
    return dict(kind="trips", n_test=int(len(y)), late_min=app.LATE_MIN, trips_a_year=int(app.TRIPS_A_YEAR),
                rules=[dict(rule=k, late=r(np.mean(y > q), 4), over_min=r(np.mean(np.maximum(q - y, 0)), 2))
                       for k, q in rules.items()])


def act_lifetime_value(D) -> dict:
    """3,000 held-out members for the scatter (as the app draws), and the playbook for each group."""
    te = D["te"]
    vx, vy = np.asarray(D["p"]["Gradient boosting"]), np.asarray(D["v"]["mean"])
    quad = np.array([app.QUADRANTS[(v >= D["v_thr"], q >= D["r_thr"])][0] for v, q in zip(vy, vx)])
    s = np.random.default_rng(0).choice(len(te), 3000, replace=False)
    t = pd.DataFrame({"group": quad, "lapsed": te["lapsed_12m"].to_numpy(), "value": te["clv_3y"].to_numpy()})
    agg = t.groupby("group").agg(members=("value", "size"), lapsed=("lapsed", "mean"), value=("value", "mean"))
    groups = [dict(name=n, action=a, colour=c, members=int(agg.loc[n, "members"]), lapsed=r(agg.loc[n, "lapsed"], 4),
                   value=r(agg.loc[n, "value"])) for n, a, c in app.QUADRANTS.values()]
    return dict(kind="lifetime-value", r_thr=r(D["r_thr"], 4), v_thr=r(D["v_thr"]), n_test=int(len(te)),
                n_all=int(len(D["d"])), protect_share=r((quad == "Protect").mean(), 4), groups=groups,
                points=dict(risk=r(vx[s], 4), value=r(vy[s]), group=quad[s].tolist()))


FC_PRESETS = [  # name, scenario arguments; the first is the FY27 plan as the app opens it
    ("The FY27 plan", {}),
    ("Best budget split", None),  # filled from the optimiser
    ("Cut brand by half", dict(brand=-50)),
    ("Airfares 5 points higher", dict(fare=5)),
    ("No route changes", dict(routes=False)),
    ("No fare alerts launch", dict(init=False)),
]


def act_forecasting(D) -> dict:
    """Seven sliders and toggles become six presets, each with its own bridge and headline figures."""
    M, d, plan, opt = D["M"], D["d"], D["plan"], D["opt"]
    base_args = dict(search=0, brand=0, discount=0, fare=0, routes=True, init=True, init_size=2.0)
    presets = []
    for name, args in FC_PRESETS:
        if args is None:
            args = dict(search=opt["search"], brand=opt["brand"], discount=opt["discount"])
        a = {**base_args, **args}
        sc = app.scenario(M, d, a["search"], a["brand"], a["discount"], a["fare"], a["routes"], a["init"],
                          a["init_size"])
        tot = {k: float(sc["dec"][k].sum()) for k in app.BRIDGE}
        presets.append(dict(name=name, args={k: (bool(v) if isinstance(v, bool) else r(v, 1)) for k, v in a.items()},
                            bookings=r(sc["bookings"]), margin=r(sc["margin_total"]), spend=r(sc["spend"].sum()),
                            contribution=r(sc["contribution"]),
                            bridge=[dict(step=k, bookings=r(tot[k])) for k in app.BRIDGE]))

    # What the plan hands to other teams, worked out for the FY27 plan (the app's default settings)
    sc = app.scenario(M, d, 0, 0, 0, 0, True, True, 2.0)
    X, dec = sc["X"], sc["dec"]
    m = app.fy_months(dec["Forecast"], X["date"])
    bump = app.scenario(M, d, 0, 0, 0, 1, True, True, 2.0)
    base_pred = sum(app.seg_predict(M["models"], X).values()).sum()
    mroi = []
    for mth in range(1, 13):
        Xb = X.assign(paid_search_k=np.where(X["date"].dt.month == mth, X["paid_search_k"] + 1, X["paid_search_k"]))
        mroi.append((sum(app.seg_predict(M["models"], Xb).values()).sum() - base_pred) / (X["date"].dt.month == mth).sum())
    tot = {k: float(dec[k].sum()) for k in app.BRIDGE}
    handoffs = dict(
        peak_month=str(m.idxmax()), peak_agent_hours=r(m.max() * app.CONTACT_RATE * app.HANDLE_MIN / 60),
        quiet_agent_hours=r(m.min() * app.CONTACT_RATE * app.HANDLE_MIN / 60),
        bookings_per_fare_point=r(sc["bookings"] - bump["bookings"]),
        margin_total=r(sc["margin_total"]),
        best_search_months=[pd.Timestamp(2000, i + 1, 1).strftime("%b") for i in np.argsort(mroi)[::-1][:3]],
        targets=dict(paid_search=r(tot["Paid search"]), discounts=r(tot["Discounts"]), brand=r(tot["Brand"])),
        months=[dict(month=str(k), bookings=r(v)) for k, v in m.items()])
    return dict(kind="forecasting", plan=dict(bookings=r(plan["bookings"]), contribution=r(plan["contribution"])),
                optimised=dict(search=r(opt["search"]), brand=r(opt["brand"]), discount=r(opt["discount"]),
                               gain=r(opt["gain"])),
                presets=presets, handoffs=handoffs)


CASES = {  # name: (train or load, value at stake, Act data)
    "Upsell": (app.fit_upsell, app.up_value, act_upsell),
    "Lifetime value": (app.fit_clv, app.lv_value, act_lifetime_value),
    "Pricing": (app.fit_pricing, app.pr_value, act_pricing),
    "Marketing": (app.fit_incrementality, app.in_value, act_incrementality),
    "Forecasting": (app.fit_forecast, app.fc_value, act_forecasting),
    "Trip times": (app.fit_trips, app.tr_value, act_trips),
}
MEMBER_FIELDS = ["industry", "task", "question", "why", "data", "synthetic", "public", "practice"]


def main():
    print(f"Exporting to {OUT.relative_to(HERE)} (models from data/cache; a missing model is trained first)")
    blurbs = step_blurbs()
    values = {}
    for name in C.CASE_ORDER:
        fit, value_fn, act_fn = CASES[name]
        D = fit()
        v = value_at_stake(name, value_fn(D))
        values[name] = v
        meta = C.USE_CASES[name]
        write(OUT / "cases" / f"{SLUG[name]}.json", dict(
            slug=SLUG[name], name=name, **{k: meta.get(k) for k in MEMBER_FIELDS}, brief=C.BRIEF[name],
            value=v, steps=dict(blurbs.get(name, {}), **app.LENS_BLURBS), act=act_fn(D)))

    portfolio = [dict(name=n, slug=SLUG[n], status="Built", lever=C.BRIEF[n]["lever"], value_aud=values[n]["value_aud"],
                      weeks=C.BUILD_WEEKS[n], payback_months=values[n]["payback_months"], why=C.BRIEF[n]["chosen"])
                 for n in C.CASE_ORDER]
    portfolio += [dict(name=x["name"], slug=None, status="Declined", lever=x["lever"], value_aud=x["value"] or None,
                       weeks=x["weeks"], payback_months=None, why=x["why"]) for x in C.DECLINED]
    write(OUT / "site.json", dict(
        title="The Value Case", pages=C.PAGES,
        cases=[dict(slug=SLUG[n], name=n, industry=C.USE_CASES[n]["industry"], task=C.USE_CASES[n]["task"],
                    question=C.USE_CASES[n]["question"], lever=C.BRIEF[n]["lever"], decision=C.BRIEF[n]["decision"],
                    owner=C.BRIEF[n]["owner"], baseline=C.BRIEF[n]["baseline"], value=values[n]["value"],
                    cur=values[n]["cur"], value_aud=values[n]["value_aud"]) for n in C.CASE_ORDER],
        portfolio=portfolio, aud_per_usd=C.AUD_PER_USD,
        industries=C.INDUSTRIES,
        levers=[dict(key=k, group=g, name=n, decisions=dec, cases=cs, weights=dict(zip(C.INDUSTRIES, w)), why=why)
                for k, g, n, dec, cs, w, why in C.LEVER_TREE],
        rubric=[dict(test=a, question=b, why=c) for a, b, c in C.RUBRIC],
        traps=[dict(trap=a, detail=b, shown_in=c) for a, b, c in C.TRAPS],
        patterns=[dict(name=k, question=q, decision=dec, measured_by=mb, trap=t, sklearn=sk, cases=cs)
                  for k, (q, dec, mb, t, sk, cs) in C.PATTERNS.items()],
        matrix=dict(columns=C.MATRIX_COLS,
                    cells=[dict(pattern=p, column=c, example=e, case=SLUG.get(e)) for (p, c), e in C.MATRIX.items()]),
        method_notes=C.METHOD_NOTES, glossary=C.GLOSSARY))
    print("Done. Commit web/data so the site builds from it.")


if __name__ == "__main__":
    main()

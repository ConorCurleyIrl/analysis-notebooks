"""Write the data behind the Value Case site (Next.js, in ./web): JSON for text and small numbers, parquet for rows.

Python does the training and scoring once, offline; the site reads these files and queries the parquet in the
browser with DuckDB-WASM, so Vercel never runs Python. Run it after any change to the models, the data or
content.py, then commit web/data and web/public/data:

    python export_data.py                 # every case
    python export_data.py --only upsell   # one case (the site and manifest still list every file on disk)

It uses the same code and trained models as the Streamlit app (data/cache), so the site and the app always agree.
Outputs:
    web/data/site.json             text and assumptions from content.py, the portfolio, levers, patterns and glossary
    web/data/cases/<slug>.json     one per case: brief, value at stake, the Act step's numbers and the lab's small numbers
    web/data/manifest.json         every parquet file the browser may query, with a content hash for cache-busting
    web/public/data/raw/           the datasets, as the app reads them (Explore and Data query them live)
    web/public/data/model/<slug>/  row-level model output: scores on every row, for Evaluate and Deploy
    web/public/data/grid/<slug>    Predict: the model scored over a grid of inputs, looked up by the controls
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import logging
import shutil
import time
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
PUB = HERE / "web" / "public" / "data"  # served as /data/... and queried by DuckDB-WASM over HTTP range requests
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
# Parquet for the browser
# --------------------------------------------------------------------------
def write_parquet(rel: str, df: pd.DataFrame, row_group_size: int | None = None):
    """Columnar, zstd-compressed. Sorted keys plus small row groups let DuckDB-WASM fetch only what a query needs."""
    path = PUB / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression="zstd", row_group_size=row_group_size)
    print(f"  {path.relative_to(HERE)}  {path.stat().st_size / 1024:,.0f} KB  ({len(df):,} rows)")


def copy_raw():
    """The synthetic datasets, byte for byte: the Data and Explore steps query them as the app does."""
    for src in sorted((HERE / "data" / "synthetic").glob("*.parquet")):
        dst = PUB / "raw" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        print(f"  {dst.relative_to(HERE)}  {dst.stat().st_size / 1024:,.0f} KB")


def write_manifest():
    """Every parquet file under public/data. The browser registers each under the name SQL uses: a dataset by its
    file name (FROM 'parcel_shippers.parquet'), model output by its path (FROM 'grid/upsell.parquet'). The hash in
    the URL lets the CDN cache every file for good."""
    files = []
    for p in sorted(PUB.rglob("*.parquet")):
        rel = p.relative_to(PUB).as_posix()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:10]
        files.append(dict(name=rel.removeprefix("raw/"), url=f"/data/{rel}?v={digest}", bytes=p.stat().st_size))
    write(OUT / "manifest.json", dict(files=files))


def deploy_info(cache_name: str, score, X_ref: pd.DataFrame, X_cur: pd.DataFrame, card, sim_label: str, call: str):
    """What app.deploy_step measures and shows, as numbers and text. Drift is worked out live in the browser."""
    size_mb, load_s = app.artefact_stats(cache_name)
    lat = []
    for i in range(25):
        row = X_cur.iloc[[i * 7 % len(X_cur)]]
        t0 = time.perf_counter()
        score(row)
        lat.append((time.perf_counter() - t0) * 1000)
    batch = pd.concat([X_cur] * (10_000 // len(X_cur) + 1)).iloc[:10_000]
    t0 = time.perf_counter()
    score(batch)
    rows_s = 10_000 / (time.perf_counter() - t0)
    contract = app.input_contract(cache_name, X_ref)
    return dict(size_mb=r(size_mb, 2), load_ms=r(load_s * 1000), latency_ms=r(np.median(lat), 1), rows_s=r(rows_s, -2),
                sk_version=app.SK_VERSION, card=[list(x) for x in card], sim_label=sim_label,
                contract=contract.to_dict("records"), serving=app.serving_code(cache_name, X_ref, call))


def walk(name: str) -> dict:
    """The practitioner extras from content.py: the five design steps, the core code, the tools and what to try."""
    m = C.USE_CASES[name]
    return dict(steps=[list(s) for s in m["steps"]], code=m["code"], tools=[list(t) for t in m["tools"]],
                try_this=m["try_this"])


# --------------------------------------------------------------------------
# The practitioner lab of each case: small numbers to JSON, rows to parquet
# --------------------------------------------------------------------------
UP_GRID = dict(  # Predict snaps each control to these values; parcels is the chart's x axis, so it is finer
    parcels=[int(x) for x in np.unique(np.round(np.geomspace(5, 800, 36) / 5) * 5)],
    growth=[-30, 0, 20, 60], express=[0, 10, 25, 50], late=[0, 4, 10, 20], tickets=[0, 1, 3, 6], integrated=[0, 1])


def lab_upsell(D) -> dict:
    M, d, tr, te = D["M"], D["d"], D["tr"], D["te"]
    F = app.U_FEATS

    def arms(X):
        return M["not_called"].predict_proba(X[F])[:, 1], M["called"].predict_proba(X[F])[:, 1]

    def sim(X):  # the Deploy step's simulated drift, as app.tab_upsell defines it
        return X.assign(parcels_per_month=(X["parcels_per_month"] * 1.3).round(),
                        support_tickets_90d=X["support_tickets_90d"] + 1)

    # Every account scored, with its split and (for test rows) its position, so SQL can rank exactly as numpy did
    p0, p1 = arms(d)
    s_up = (M["s_learner"].predict_proba(d[F].assign(offered=1))[:, 1]
            - M["s_learner"].predict_proba(d[F].assign(offered=0))[:, 1])
    sp0, sp1 = arms(sim(te[F]))
    pos = pd.Series(np.arange(len(te)), index=te.index)
    scores = pd.DataFrame({
        "account_id": d["account_id"].to_numpy(), "split": np.where(d.index.isin(te.index), "test", "train"),
        "ord": pos.reindex(d.index).to_numpy(), "p0": p0.astype("float32"), "p1": p1.astype("float32"),
        "s_uplift": s_up.astype("float32"),
        "p0_sim": pd.Series(sp0, index=te.index).reindex(d.index).astype("float32").to_numpy(),
        "p1_sim": pd.Series(sp1, index=te.index).reindex(d.index).astype("float32").to_numpy()})
    scores["ord"] = scores["ord"].astype("Int32")
    write_parquet("model/upsell/scores.parquet", scores)

    # Predict: a typical account (medians and most common values, as app.upsell_account) over the control grid
    base = {c: (d[c].mode().iat[0] if isinstance(d[c].dtype, pd.CategoricalDtype) else float(d[c].median())) for c in F}
    inds, plats = list(d["industry"].cat.categories), list(d["platform"].cat.categories)
    G = UP_GRID
    keys = pd.DataFrame(list(itertools.product(range(len(inds)), range(len(plats)), G["integrated"], G["tickets"],
                                               G["late"], G["express"], G["growth"], G["parcels"])),
                        columns=["industry", "platform", "integrated", "tickets", "late", "express", "growth",
                                 "parcels"])
    X = pd.DataFrame({c: np.repeat(base[c], len(keys)) for c in F})
    for c in F:
        if isinstance(d[c].dtype, pd.CategoricalDtype):
            X[c] = pd.Categorical(X[c], categories=d[c].cat.categories)
    X["industry"] = pd.Categorical.from_codes(keys["industry"], categories=d["industry"].cat.categories)
    X["platform"] = pd.Categorical.from_codes(keys["platform"], categories=d["platform"].cat.categories)
    X = X.assign(parcels_per_month=keys["parcels"], growth_yoy=keys["growth"] / 100,
                 express_share=keys["express"] / 100, late_delivery_rate=keys["late"] / 100,
                 support_tickets_90d=keys["tickets"], integrated=keys["integrated"])
    X["spend_12m"] = app.shipper_spend(X["parcels_per_month"], base["avg_weight_kg"], X["express_share"],
                                       base["international_share"])
    t0 = time.perf_counter()
    g0, g1 = arms(X)
    grid_secs = time.perf_counter() - t0
    grid = keys.astype("int16").assign(p0=np.round(g0 * 10000).astype("uint16"), p1=np.round(g1 * 10000).astype("uint16"))
    # Sorted by every control but parcels: one lookup is one run of len(parcels) rows inside a single row group
    write_parquet("grid/upsell.parquet", grid, row_group_size=len(G["parcels"]) * 4 ** 4 * 2)

    # Model step: the learner comparison and each arm's cross-validated AUC
    L = D["learners"]
    roles = [dict(feature=c, type="category" if isinstance(d[c].dtype, pd.CategoricalDtype) else "number",
                  how=("native categories (categorical_features='from_dtype')"
                       if isinstance(d[c].dtype, pd.CategoricalDtype) else "used as is: trees need no scaling"),
                  distinct=int(d[c].nunique())) for c in F]
    roles.append(dict(feature="offered", type="flag", how="S-learner feature; T-learner splits the data on it",
                      distinct=2))

    # Measure: the hold-out the proof needs (as app.tab_upsell's Measure step)
    e0, e1 = arms(te)
    top = (e1 - e0) >= np.quantile(e1 - e0, 0.7)
    t, yy = te["offered"].to_numpy() == 1, te["converted_90d"].to_numpy() == 1
    m1, m0 = float(yy[top & t].mean()), float(yy[top & ~t].mean())
    hold = 1.96 ** 2 * (m1 * (1 - m1) + m0 * (1 - m0)) / 0.03 ** 2

    called, not_called = M["called"], M["not_called"]
    deploy = deploy_info(
        "upsell", lambda X: called.predict_proba(X[F])[:, 1] - not_called.predict_proba(X[F])[:, 1], tr[F], te[F],
        [("Purpose", "Rank accounts by how much a sales call changes their chance of signing"),
         ("Model", "T-learner: two HistGradientBoostingClassifiers, one per arm of a randomised campaign"),
         ("Output", "Uplift in the probability of signing within 90 days (can be negative)"),
         ("Trained on", f"{len(tr):,} synthetic accounts from the Q4 2025 campaign"),
         ("Performance", f"Top 30% by uplift: {L['T-learner (two models)']:,.0f} extra contracts vs "
                         f"{L['Response model']:,.0f} for the response list"),
         ("Limits", "Valid only for the offer that was tested; a new offer needs a new randomised test"),
         ("Retrain", "After every campaign, keeping a random hold-out group so uplift stays measurable")],
        "30% more parcels and one more support ticket per account",
        "artefact['called'].predict_proba(X)[:, 1] - artefact['not_called'].predict_proba(X)[:, 1]")

    return dict(
        kind="upsell", features=F, n_all=len(d), n_train=len(tr), n_test=len(te),
        ate=r(D["ate"], 5), true_ate=r(D["true_ate"], 5),
        arm_auc={k: dict(mean=r(v.mean(), 4), std=r(v.std(), 4)) for k, v in M["arm_auc"].items()},
        learners=[dict(name=k, extra=r(v, 1)) for k, v in L.items()], roles=roles,
        segments=list(app.U_SEGMENTS),
        grid=dict(axes=dict(G, industry=inds, platform=plats), secs=r(grid_secs, 2), rows=len(grid),
                  defaults=dict(parcels=90, growth=20, express=10, late=4, tickets=1, integrated=1,
                                industry=0, platform=0)),
        measure=dict(called=r(m1, 4), not_called=r(m0, 4), holdout=r(hold), list_size=r(0.3 * len(d))),
        deploy=deploy, walk=walk("Upsell"))


def lab_marketing(D) -> dict:
    d, W, M, pre, T_, C_ = D["d"], D["W"], D["M"], D["pre"], D["T"], D["C"]
    model = M["model"]

    # Model and Predict: the treated regions' actual and counterfactual bookings, day by day
    write_parquet("model/marketing/daily.parquet", pd.DataFrame({
        "date": W.index, "actual": np.asarray(M["act"], float), "cf": np.asarray(M["cf"], float), "pre": pre}))
    # Evaluate and Measure: every placebo test, for each number of fake-treated regions
    write_parquet("model/marketing/placebo.parquet", pd.concat(
        [pd.DataFrame({"regions": k, "lift": v}) for k, v in M["placebo"].items()], ignore_index=True))

    # Deploy: the counterfactual model's inputs (control regions, one column each) and its output
    score = lambda X: np.exp(model.predict(np.log(X)))  # noqa: E731
    X = W[C_]
    dep = X.reset_index(drop=True).assign(split=np.where(pre, "train", "test"), out=score(X))
    dep["out_sim"] = np.where(pre, np.nan, score(X * 1.04))
    write_parquet("model/marketing/deploy.parquet", dep)

    pre_err = float(np.mean(np.abs(M["cf"][pre] / M["act"][pre] - 1)))
    coef = pd.Series(model.coef_, index=C_).sort_values(ascending=False)
    claimed_t = float(d[(d["period"] == "Before") & (d["treated"] == 1)]["brand_search_last_click"].sum()
                      / int(pre.sum()) * D["days"])
    lo, hi = D["ci"]
    deploy = deploy_info(
        "geo-test", score, W.loc[pre, C_], W.loc[~pre, C_],
        [("Purpose", "The bookings the treated regions would have had: the counterfactual for any test of a "
                     "lever switched off by region"),
         ("Model", f"RidgeCV on log bookings of {len(C_)} control regions, alpha={model.alpha_:.2g}, "
                   "chosen on TimeSeriesSplit"),
         ("Output", "Treated regions' expected bookings a day"),
         ("Trained on", f"{int(pre.sum())} days before the test"),
         ("Performance", f"Placebo spread ±{D['sd']:.1%} for 12 regions over {D['days'] // 7} weeks"),
         ("Limits", "Assumes control regions are untouched by the test (no spill-over) and that the "
                    "relationship holds through the test"),
         ("Retrain", "For every new test, on its own before-period")],
        "a promotion in control regions only", "np.exp(artefact['model'].predict(np.log(X)))")
    return dict(
        kind="marketing", treated=T_, controls=C_, days=D["days"], pre_days=int(pre.sum()),
        lift=r(M["lift"], 5), did=r(M["did"], 5), naive=r(M["naive"], 5), pre_err=r(pre_err, 5),
        sd=r(D["sd"], 5), p=r(D["p"], 4), lo=r(lo, 5), hi=r(hi, 5), known=app.IN_KNOWN,
        spend_yr=r(D["spend_yr"]), claimed=r(D["claimed"], 4), claimed_treated=r(claimed_t),
        alpha=r(model.alpha_, 4), coef=[dict(region=k, coef=r(v, 4)) for k, v in coef.items()],
        placebo_sd={str(k): r(v.std(), 5) for k, v in M["placebo"].items()},
        test_start="2026-03-02", test_end="2026-04-26", deploy=deploy, walk=walk("Marketing"))


LV_GRID = dict(  # Predict snaps each control to these values; age is the chart's x axis, so every age is scored
    age=list(range(18, 86)), tenure=[1, 6, 15], rise=[0.0, 3.7, 8.0], extras=[0, 8, 25], adm=[0, 2], compl=[0, 2])


def lab_lifetime_value(D) -> dict:
    M, d, tr, te = D["M"], D["d"], D["tr"], D["te"]
    F = app.H_FEATS
    lapse, lapse_lr, value = M["lapse"], M["lapse_lr"], M["value"]

    def sim(X):  # the Deploy step's simulated drift, as app.tab_clv defines it
        return X.assign(price_increase_pct=X["price_increase_pct"] + 3, app_logins_90d=(X["app_logins_90d"] / 2).round())

    # Every member scored by all five models, with the split, for Evaluate, Act, Deploy and the fairness check
    X = d[F]
    p_sim = pd.Series(lapse.predict_proba(sim(te[F]))[:, 1], index=te.index).reindex(d.index)
    write_parquet("model/lifetime-value/scores.parquet", pd.DataFrame({
        "member_id": d["member_id"].to_numpy(), "split": np.where(d.index.isin(te.index), "test", "train"),
        "p": lapse.predict_proba(X)[:, 1].astype("float32"), "p_lr": lapse_lr.predict_proba(X)[:, 1].astype("float32"),
        "v": value["mean"].predict(X).astype("float32"), "v10": value[0.1].predict(X).astype("float32"),
        "v90": value[0.9].predict(X).astype("float32"), "p_sim": p_sim.astype("float32").to_numpy()}))

    # Predict: one real member per cover and membership (the one closest to age 52), varied over the control grid,
    # as app.clv_member does for the member the controls describe
    G = LV_GRID
    tiers, membs, chans = ["Gold", "Silver", "Bronze", "Basic", "None"], ["Single", "Couple", "Family", "Single parent"], \
        list(d["channel"].cat.categories)
    bases, rules = [], {}
    for t, m in itertools.product(tiers, membs):
        pool = d[(d["hospital_tier"] == t) & (d["membership"] == m)]
        row = pool.iloc[[int(np.argmin(np.abs(pool["age"].to_numpy() - 52)))]][F]
        bases.append(row)
        rules[f"{t}|{m}"] = r(float(row["premium_monthly"].iloc[0]) * 36 * D["margin"])
    keys = pd.DataFrame(list(itertools.product(range(len(tiers)), range(len(membs)), range(len(chans)), G["tenure"],
                                               G["rise"], G["extras"], G["adm"], G["compl"], G["age"])),
                        columns=["tier", "memb", "channel", "tenure", "rise", "extras", "adm", "compl", "age"])
    Xg = pd.concat(bases, ignore_index=True).iloc[keys["tier"] * len(membs) + keys["memb"]].reset_index(drop=True)
    for c in F:
        if isinstance(d[c].dtype, pd.CategoricalDtype):
            Xg[c] = pd.Categorical(Xg[c].astype(str), categories=d[c].cat.categories)
    Xg["channel"] = pd.Categorical.from_codes(keys["channel"], categories=d["channel"].cat.categories)
    Xg["life_event_12m"] = pd.Categorical(["None"] * len(Xg), categories=d["life_event_12m"].cat.categories)
    Xg = Xg.assign(age=keys["age"], tenure_years=np.minimum(keys["tenure"], keys["age"] - 18),
                   price_increase_pct=keys["rise"], extras_claims_12m=keys["extras"],
                   extras_benefits_12m=keys["extras"] * D["per_extra"], hospital_admissions_12m=keys["adm"],
                   hospital_benefits_12m=keys["adm"] * D["per_adm"], complaints_12m=keys["compl"], nps=np.nan)
    t0 = time.perf_counter()
    out = dict(v=value["mean"].predict(Xg), v10=value[0.1].predict(Xg), v90=value[0.9].predict(Xg),
               p=lapse.predict_proba(Xg)[:, 1], p_lr=lapse_lr.predict_proba(Xg)[:, 1])
    grid_secs = time.perf_counter() - t0
    grid = keys.assign(rise=(keys["rise"] * 10).round()).astype("int16").assign(
        **{k: np.round(out[k] / 10).astype("int16") for k in ("v", "v10", "v90")},  # A$10 units
        **{k: np.round(out[k] * 10000).astype("uint16") for k in ("p", "p_lr")})
    per_group = len(G["age"]) * 3 * 3 * 3 * 2 * 2
    write_parquet("grid/lifetime-value.parquet", grid, row_group_size=per_group)

    # Features: the screen and what the baseline pipeline builds
    names = lapse_lr[0].get_feature_names_out()
    counts = {c: int(sum(n.split("__", 1)[1] == c or n.split("__", 1)[1].startswith(c + "_") for n in names)) for c in F}
    built = [dict(input=c, out=counts[c],
                  step="OneHotEncoder" if isinstance(d[c].dtype, pd.CategoricalDtype) else "SimpleImputer → StandardScaler",
                  missing=r(d[c].isna().mean(), 4)) for c in sorted(F, key=lambda c: -counts[c])]
    cands = {k: dict(auc=r(v[0].mean(), 4), auc_sd=r(v[0].std(), 4), ap=r(v[1].mean(), 4), ap_sd=r(v[1].std(), 4))
             for k, v in M["cands"].items()}
    y = te["clv_3y"].to_numpy()
    deploy = deploy_info(
        "lifetime-value", lambda X: lapse.predict_proba(X[F])[:, 1], tr[F], te[F],
        [("Purpose", "Rank members by risk of lapsing in the next 12 months, for retention"),
         ("Model", "HistGradientBoostingClassifier on raw categories, tuned with RandomizedSearchCV"),
         ("Output", "Probability of lapse; pairs with the three-year value model for the value-risk grid"),
         ("Trained on", f"{len(tr):,} synthetic members at 30 June 2025"),
         ("Performance", f"Held-out ROC AUC {D['auc']['Gradient boosting']:.3f} vs "
                         f"{D['auc']['Logistic regression']:.3f} for logistic; Brier {D['brier']['Gradient boosting']:.4f}"),
         ("Limits", "Synthetic data; scores are for prioritising contact, not for pricing or eligibility"),
         ("Retrain", "Each renewal cycle, or when price rises or the channel mix move the inputs")],
        "a 3-point bigger price rise and half the app logins", "artefact['lapse'].predict_proba(X)[:, 1]")
    return dict(
        kind="lifetime-value", features=F, n_all=len(d), n_train=len(tr), n_test=len(te),
        n_cat=int(len(d[F].select_dtypes("category").columns)), base_rate=r(D["base_rate"], 4),
        cands=cands, names=dict(dummy=app.LV_DUMMY, lr=app.LV_LR, hgb=app.LV_HGB),
        search=M["search"].to_dict("records"), n_configs=int(M["n_configs"]),
        mi=sorted([dict(feature=c, mi=r(v, 5)) for c, v in zip(F, M["mi"])], key=lambda x: -x["mi"]),
        built=built, n_out=len(names),
        auc={k: r(v, 4) for k, v in D["auc"].items()}, brier={k: r(v, 5) for k, v in D["brier"].items()},
        r2=r(D["r2"], 4), r2_rule=r(D["r2_rule"], 4), cover=r(D["cover"], 4),
        mae=r(np.mean(np.abs(y - D["v"]["mean"]))), mae_rule=r(np.mean(np.abs(y - te["premium_monthly"] * 36 * D["margin"]))),
        imp_value=sorted([dict(feature=c, imp=r(v, 5)) for c, v in zip(F, M["imp_value"])], key=lambda x: -x["imp"]),
        imp_lapse=sorted([dict(feature=c, imp=r(v, 5)) for c, v in zip(F, M["imp_lapse"])], key=lambda x: -x["imp"]),
        v_thr=r(D["v_thr"]), r_thr=r(D["r_thr"], 5), margin=r(D["margin"], 5),
        quadrants=[dict(name=n, action=a, colour=c) for n, a, c in app.QUADRANTS.values()],
        grid=dict(axes=dict(G, tier=tiers, memb=membs, channel=chans), rules=rules, secs=r(grid_secs, 2), rows=len(grid),
                  defaults=dict(age=52, tenure=6, rise=3.7, extras=8, adm=0, compl=0, tier=0, memb=1,
                                channel=chans.index("Online"))),
        deploy=deploy, walk=walk("Lifetime value"))


def lab_pricing(D) -> dict:
    g, M, cat, prod, base = D["g"], D["M"], D["cat"], D["prod"], D["base"]
    E = [app.NAIVE_E, app.PRED_E, app.DML_E]

    # Features: what is left of units and price once the controls have explained what they can (a sample)
    write_parquet("model/pricing/resid.parquet", M["resid"].reset_index(drop=True).astype({"rp": "float32", "ry": "float32"}))

    # Deploy: the served demand function, on the same samples app.drift_table draws (50,000 reference rows, and
    # the last 13 weeks), with its output on the simulated change
    q, m, theta = M["q"], M["m"], cat[app.DML_E]

    def demand(X):
        e = theta.reindex(X["category"].astype(str)).to_numpy()
        return np.expm1(q.predict(X[app.PR_CONTROLS]) + e * (np.log(X["price"]) - m.predict(X[app.PR_CONTROLS])))

    cols = [*app.PR_CONTROLS, "price"]
    recent = g["week"] >= g["week"].max() - pd.Timedelta(weeks=12)
    ref = g.loc[~recent, cols].sample(min((~recent).sum(), 50_000), random_state=0)
    cur = g.loc[recent, cols].sample(min(recent.sum(), 50_000), random_state=0)
    simc = cur.assign(competitor_index=cur["competitor_index"] * .95)
    dep = pd.concat([ref.assign(split="train", out=demand(ref), out_sim=np.nan),
                     cur.assign(split="test", out=demand(cur), out_sim=demand(simc))], ignore_index=True)
    dep = dep.astype({c: str for c in ("store", "product", "category")}).astype({"out": "float32", "out_sim": "float32"})
    write_parquet("model/pricing/deploy.parquet", dep)
    deploy = deploy_info(
        "pricing", demand, g.loc[~recent, cols], g.loc[recent, cols],
        [("Purpose", "Units a store sells in a week at a given price; drives regular-price reviews"),
         ("Model", "Two HistGradientBoostingRegressor nuisance models (units, price) and an elasticity per "
                   "category from cross-fitted residuals (double machine learning)"),
         ("Output", "Expected units at the price given"),
         ("Trained on", f"{len(g):,} product-store-weeks, July 2024 to June 2026"),
         ("Performance", f"Category elasticities within {np.mean(np.abs(cat[app.DML_E] - cat['truth'])):.2f} of "
                         "the truth (synthetic)"),
         ("Limits", "Regular-price moves within the range seen; no cross-product effects (a cut on one snack "
                    "steals from another)"),
         ("Retrain", "Each quarter, and after every store price test")],
        "competitor prices down 5%", "artefact['q'].predict(X) + theta * (np.log(X['price']) - artefact['m'].predict(X))")

    est = lambda t: [dict(key=k, category=str(row["category"]), truth=r(row["truth"], 4), se=r(row["se"], 4),  # noqa: E731
                          **{e: r(row[e], 4) for e in E}) for k, row in t.iterrows()]
    resid_sd = float(M["resid"]["ry"].std())
    se_test = resid_sd / (np.sqrt(20 * 8 * 48 / 6) * .05)
    return dict(
        kind="pricing", estimators=dict(naive=app.NAIVE_E, pred=app.PRED_E, dml=app.DML_E), cats=app.PR_CATS,
        controls=app.PR_CONTROLS, features=cols, n_rows=len(g), r2={k: r(v, 3) for k, v in M["r2"].items()},
        cat=est(cat), prod=est(prod),
        base=[dict(product=k, category=row["category"], price=r(row["price"], 3), cost=r(row["cost"], 3),
                   units=r(row["units"]), truth=r(row["truth"], 4)) for k, row in base.iterrows()],
        guard=app.PR_GUARD, se_test=r(se_test, 4), deploy=deploy, walk=walk("Pricing"))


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


def fc_parts(M: dict, d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The FY27 plan taken apart so a browser can rebuild any scenario exactly.

    Each customer type's model is a Poisson GLM: log bookings = the rest + c_s log1p(search) + c_d log1p(discount)
    + c_b brand adstock + c_f log(fare index) + c_r log(route index). Adstock is an exponentially weighted mean,
    which is linear, so a brand change of b% is a_hist + (1 + b/100) a_plan. The attach-rate Ridge models are linear
    in the new-customer share and log1p(discount), so each rate is a per-day base plus two slopes.
    """
    X = app.plan_inputs(d)
    p = d["fy"] == app.FY_PLAN
    mask = d["brand_k"].where(p, 0.0)
    a_plan = mask.ewm(halflife=10).mean()[p].to_numpy()
    a_hist = (d["brand_k"].where(~p, 0.0)).ewm(halflife=10).mean()[p].to_numpy()
    assert np.allclose(a_hist + a_plan, X["brand_adstock"].to_numpy())
    rows = pd.DataFrame({
        "date": X["date"].dt.strftime("%Y-%m-%d"), "month": X["date"].dt.strftime("%b %y"),
        "m": X["date"].dt.month.astype("int8"),
        "search": X["paid_search_k"], "discount": X["discount_k"], "brand": X["brand_k"],
        "a_hist": a_hist, "a_plan": a_plan, "fare": X["fare_index"], "route": X["route_index"],
        "ramp": np.clip((X["date"] - pd.Timestamp("2026-10-01")).dt.days.to_numpy() / 60, 0, 1)})
    coef = {}
    for s in app.SEGMENTS:
        pipe = M["models"][s]
        prep, glm = pipe[0], pipe[-1]
        w = dict(zip(prep.get_feature_names_out(), glm.coef_))
        c = dict(search=w["spend__paid_search_k"], discount=w["spend__discount_k"],
                 brand=w["brand__brand_adstock"] / prep.named_transformers_["brand"].scale_[0],
                 fare=w["market__fare_index"], route=w["market__route_index"])
        eta = np.log(pipe.predict(X[app.FC_FEATS]))
        rows[f"rest_{s}"] = eta - (c["search"] * np.log1p(X["paid_search_k"]) + c["discount"] * np.log1p(X["discount_k"])
                                   + c["brand"] * X["brand_adstock"] + c["fare"] * np.log(X["fare_index"])
                                   + c["route"] * np.log(X["route_index"])).to_numpy()
        coef[s] = c
    att = {}
    F0 = pd.DataFrame({"doy": X["doy"].to_numpy(), "new_share": 0.0, "disc": 0.0})
    for col, m in M["attach"].items():
        base = m.predict(F0)
        rows[f"att_{col.split('_')[0]}"] = base
        att[col] = dict(name=app.ATTACH[col][0], margin=app.ATTACH[col][1],
                        new_share=float(m.predict(F0.assign(new_share=1.0))[0] - base[0]),
                        disc=float(m.predict(F0.assign(disc=1.0))[0] - base[0]))
    prev = d.loc[d["fy"] == app.FY_PLAN - 1, "route_index"].iloc[-1]
    return rows, dict(coef=coef, attach=att, route_prev=float(prev), ref=M["ref"])


def fc_rebuild(rows: pd.DataFrame, k: dict, search=0.0, brand=0.0, discount=0.0, fare=0.0, routes=True,
               init=True, init_size=2.0) -> dict:
    """The browser's scenario, in numpy: checked against app.scenario before anything is written."""
    S, Dc = rows["search"] * (1 + search / 100), rows["discount"] * (1 + discount / 100)
    A, Fi = rows["a_hist"] + (1 + brand / 100) * rows["a_plan"], rows["fare"] + fare
    R = rows["route"] if routes else pd.Series(k["route_prev"], index=rows.index)
    up = init_size / 100 * rows["ramp"] if init else 0.0
    seg = {}
    for s, c in k["coef"].items():
        eta = (rows[f"rest_{s}"] + c["search"] * np.log1p(S) + c["discount"] * np.log1p(Dc) + c["brand"] * A
               + c["fare"] * np.log(Fi) + c["route"] * np.log(R))
        seg[s] = np.exp(eta) * (1 + up)
    tot = sum(seg.values())
    share = seg["new"] / tot
    att = sum(np.clip(rows[f"att_{col.split('_')[0]}"] + a["new_share"] * share + a["disc"] * np.log1p(Dc), 0, 1)
              * tot * a["margin"] for col, a in k["attach"].items())
    margin = tot * (3.2 * Fi * app.COMMISSION + app.BOOKING_FEE) + att
    spend = (S + rows["brand"] * (1 + brand / 100) + Dc).sum() * 1000
    return dict(bookings=float(tot.sum()), margin=float(margin.sum()), contribution=float(margin.sum() - spend))


def lab_forecasting(D) -> dict:
    M, d, hist, plan, opt = D["M"], D["d"], D["hist"], D["plan"], D["opt"]
    S = app.SEGMENTS
    fy26 = hist[hist["fy"] == 2026]

    # Predict and Act: the plan, taken apart, and a check that it rebuilds app.scenario exactly
    rows, k = fc_parts(M, d)
    for args in [{}, dict(search=-30, brand=-50, discount=40, fare=3, routes=False, init=True, init_size=4.5),
                 dict(search=opt["search"], brand=opt["brand"], discount=opt["discount"], init=False)]:
        a, b = fc_rebuild(rows, k, **args), app.scenario(M, d, **args)
        for key, key2 in (("bookings", "bookings"), ("margin", "margin_total"), ("contribution", "contribution")):
            assert abs(a[key] / b[key2] - 1) < 1e-9, (args, key, a[key], b[key2])
    write_parquet("model/forecasting/plan.parquet", rows)

    # Features: each extra dollar of paid search buys less (a typical FY26 day)
    day = fy26.iloc[[100]]
    g = np.arange(0, 81, 4.0)
    tot = sum(app.seg_predict(M["models"], pd.concat([day] * len(g)).assign(paid_search_k=g)).values())

    # Model: what each customer type responds to (+10% on each driver, FY26 average day)
    resp = []
    for lbl, col in [("Paid search", "paid_search_k"), ("Discounts", "discount_k"), ("Brand", "brand_adstock"),
                     ("Airfares", "fare_index")]:
        p0, p1 = app.seg_predict(M["models"], fy26), app.seg_predict(M["models"], fy26.assign(**{col: fy26[col] * 1.1}))
        resp.append(dict(driver=lbl, **{S[s]: r(p1[s].sum() / p0[s].sum() - 1, 4) for s in S}))

    # Evaluate: FY26 planned a year ahead, and what the FY25 model says discounts and search added
    bt = M["backtests"][2026]
    order = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
    dec26 = app.decompose(M["backtests"]["fy26_models"]["models"], fy26, M["ref"])
    lo, hi = D["month_band"]
    inside = float(np.mean((D["ratios"] >= lo) & (D["ratios"] <= hi)))

    # Measure: FY26 from the plan set in June 2025 to what happened, one input at a time
    B26 = M["backtests"]["fy26_models"]["models"]
    planX = fy26.assign(paid_search_k=fy26["plan_paid_search_k"], discount_k=fy26["plan_discount_k"],
                        fare_index=fy26["plan_fare_index"], route_index=fy26["plan_route_index"])
    cur, prev = planX.copy(), sum(app.seg_predict(B26, planX).values()).sum()
    var = [dict(step="FY26 plan", bookings=r(prev))]
    for lbl, col in [("Paid search spend", "paid_search_k"), ("Discount spend", "discount_k"),
                     ("Airfares", "fare_index"), ("Route timing", "route_index")]:
        cur = cur.assign(**{col: fy26[col]})
        now = sum(app.seg_predict(B26, cur).values()).sum()
        var.append(dict(step=lbl, bookings=r(now - prev)))
        prev = now
    var.append(dict(step="Demand not explained", bookings=r(fy26["bookings"].sum() - prev)))

    # Deploy: the served driver models on FY26 (reference) and the FY27 plan inputs, with paid search cut 30%
    models = M["models"]
    score = lambda X: sum(models[s].predict(X[app.FC_FEATS]) for s in S)  # noqa: E731
    ref, cur = fy26[app.FC_FEATS].copy(), plan["X"][app.FC_FEATS].copy()
    simc = cur.assign(paid_search_k=cur["paid_search_k"] * .7)
    dep = pd.concat([ref.assign(split="train", out=score(ref), out_sim=np.nan),
                     cur.assign(split="test", out=score(cur), out_sim=score(simc))], ignore_index=True)
    dep = dep.astype({"dow": str, "sale": str, "out": "float32", "out_sim": "float32"})
    write_parquet("model/forecasting/deploy.parquet", dep)
    e = D["fy_err"]
    deploy = deploy_info(
        "fy-plan", score, fy26[app.FC_FEATS], plan["X"][app.FC_FEATS],
        [("Purpose", "FY27 flight bookings by day and customer type, split by driver, for planning and targets"),
         ("Model", f"Three PoissonRegressor pipelines (new, returning, recovered), alpha={M['alpha']:g}; "
                   "periodic splines, log spend, fare and route elasticities"),
         ("Output", "Bookings a day per customer type; attachments and margin are computed from them"),
         ("Trained on", f"{len(hist):,} days, FY22 to FY26"),
         ("Performance", f"12-month total error {np.mean(np.abs(e[app.GLM])):.1%} over three backtest years; "
                         f"monthly {D['mon_err'][app.GLM]:.1%}"),
         ("Limits", "Synthetic data; lever effects estimated from history, to be confirmed by spend hold-outs; "
                    "initiatives are assumptions"),
         ("Retrain", "Monthly with actuals; re-plan when fares, routes or budgets move")],
        "paid search cut by 30%", "sum(artefact['models'][s].predict(X) for s in ('new', 'returning', 'recovered'))")

    cv = M["search"]
    return dict(
        kind="forecasting", glm=app.GLM, boost=app.BOOST, naive=app.NAIVE, segments=list(S.values()),
        bridge=app.BRIDGE, features=app.FC_FEATS, n_days=len(hist), alpha=M["alpha"],
        consts=dict(commission=app.COMMISSION, fee=app.BOOKING_FEE, contact=app.CONTACT_RATE, handle=app.HANDLE_MIN),
        model=dict(coef={S[s]: {kk: r(v, 8) for kk, v in c.items()} for s, c in k["coef"].items()},
                   attach=[dict(col=col.split("_")[0], name=a["name"], margin=a["margin"], new_share=r(a["new_share"], 8),
                                disc=r(a["disc"], 8)) for col, a in k["attach"].items()],
                   route_prev=r(k["route_prev"], 6), ref={kk: r(v, 6) for kk, v in k["ref"].items()}),
        plan=dict(bookings=r(plan["bookings"]), margin=r(plan["margin_total"]), contribution=r(plan["contribution"])),
        optimised=dict(search=r(opt["search"]), brand=r(opt["brand"]), discount=r(opt["discount"]), gain=r(opt["gain"])),
        curve=dict(spend=g.tolist(), extra=[r(x, 1) for x in tot - tot[0]], fy26_mean=r(fy26["paid_search_k"].mean(), 2)),
        fy_err={kk: [r(x, 4) for x in v] for kk, v in e.items()},
        mon_err={kk: r(v, 4) for kk, v in D["mon_err"].items()},
        cv=[dict(alpha=float(a), score=r(s_, 4), sd=r(sd, 4)) for a, s_, sd in cv.itertuples(index=False)],
        response=resp,
        backtest=[dict(month=pd.Timestamp(2000, m, 1).strftime("%b"), actual=r(bt.loc[m, "actual"]),
                       glm=r(bt.loc[m, app.GLM]), naive=r(bt.loc[m, app.NAIVE])) for m in order],
        band=[r(lo, 4), r(hi, 4)], inside=r(inside, 3),
        added=dict(discounts=r(dec26["Discounts"].sum()), search=r(dec26["Paid search"].sum())),
        fy_range=[r(x) for x in D["fy_range"]], fy26_actual=r(D["fy26_actual"]),
        variance=var, deploy=deploy, walk=walk("Forecasting"))


TR_ROUTES = 2500   # Predict covers the busiest January routes; every other route falls back to a lookup message
TR_SAMPLE = 150_000


def half_mask(n: int) -> np.ndarray:
    """Which rows the 'half of trips move to a Saturday' drift moves: a hash the browser computes the same way."""
    return ((np.arange(n, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)) / 2**32 < 0.5


def lab_trips(D) -> dict:
    jan, feb, zones, models = D["jan"], D["feb"], D["zones"], D["models"]
    F = app.TRIP_FEATS
    # zone ids as small ints; the dropoff is dz in the browser files ("do" is an SQL keyword)
    ints = lambda df: df.assign(pu=df["pu"].astype("int16"), dz=df["do"].astype("int16")).drop(columns="do")  # noqa: E731

    # Data and Explore: a January sample (of the 800,000 the models trained on), every route's January count, and
    # the zone names, so the browser can join them
    s = jan.sample(TR_SAMPLE, random_state=0)
    write_parquet("model/trips/jan.parquet", ints(s[["pu", "do", "hour", "dow", "minutes"]]).astype(
        {"hour": "int8", "dow": "int8", "minutes": "float32"}).assign(minutes=lambda x: x["minutes"].round(1))
        .reset_index(drop=True))
    cnt = D["jan_counts"].rename_axis("pair").reset_index(name="n")
    cnt[["pu", "dz"]] = cnt["pair"].str.split("-", expand=True).astype("int16")
    write_parquet("model/trips/routes.parquet", cnt[["pu", "dz", "n"]].astype({"n": "int32"}))
    write_parquet("model/trips/zones.parquet", pd.DataFrame({
        "id": zones["LocationID"].astype("int16"), "zone": zones["Zone"].astype(str), "borough": zones["Borough"].astype(str)}))

    # Features: the encoder's shrinkage, route by route
    sh = D["shrink"].reset_index(drop=True).rename(columns={"size": "n"})
    write_parquet("model/trips/shrink.parquet", sh.astype({"mean": "float32", "encoded": "float32", "n": "int32"}))
    name = {str(int(r.LocationID)): f"{r.Zone} ({r.Borough})" for r in zones.itertuples()}
    pm = D["pu_means"]
    pu_means = [dict(zone=name.get(k, k), minutes=r(v, 2)) for k, v in pd.concat([pm.nlargest(7), pm.nsmallest(7)]).items()]

    # Predict: the busiest routes × 7 days × 24 hours, three quantiles, and January's median for the route, day
    # type and hour where it saw at least 5 trips. Sorted by route, so a lookup reads one small row group.
    top = cnt.nlargest(TR_ROUTES, "n")
    g = pd.DataFrame([(p, dw, h) for p in top["pair"] for dw in range(7) for h in range(24)], columns=["pair", "dow", "hour"])
    g[["pu", "do"]] = g["pair"].str.split("-", expand=True)
    for q, m in models.items():
        g[f"p{int(q * 100)}"] = np.round(m.predict(g[F]) * 10).clip(0, 65535).astype("uint16")
    obs = (jan[jan["pair"].isin(top["pair"])].assign(wk=lambda x: x["dow"] >= 5)
           .groupby(["pair", "wk", "hour"])["minutes"].agg(["median", "size"]))
    obs = obs[obs["size"] >= 5]["median"]
    key = pd.MultiIndex.from_arrays([g["pair"], g["dow"] >= 5, g["hour"]])
    g["obs"] = pd.array(np.round(obs.reindex(key).to_numpy() * 10), dtype="UInt16")
    g = ints(g).astype({"dow": "int8", "hour": "int8"}).sort_values(["pu", "dz", "dow", "hour"])
    write_parquet("grid/trips.parquet", g[["pu", "dz", "dow", "hour", "p10", "p50", "p90", "obs"]].reset_index(drop=True),
                  row_group_size=168 * 16)  # 16 routes a row group: a lookup reads about 12 KB
    covered = float(top["n"].sum() / cnt["n"].sum())

    # Deploy: the served P50 pipeline on January (reference) and February samples; half the February trips moved to
    # a Saturday for the simulated drift, by the same hash the browser uses
    p50 = models[0.5]
    ref, cur = jan[F].sample(20_000, random_state=0), feb[F].sample(20_000, random_state=0)
    simc = cur.assign(dow=np.where(half_mask(len(cur)), 5, cur["dow"]))
    dep = pd.concat([ref.assign(split="train", out=p50.predict(ref), out_sim=np.nan),
                     cur.assign(split="test", out=p50.predict(cur), out_sim=p50.predict(simc))], ignore_index=True)
    write_parquet("model/trips/deploy.parquet", dep.astype({"out": "float32", "out_sim": "float32"}))
    deploy = deploy_info(
        "trips", lambda X: p50.predict(X[F]), jan[F], feb[F],
        [("Purpose", "Quote a ride time, and its 80% range, before pickup"),
         ("Model", "TargetEncoder on zones and routes + HistGradientBoostingRegressor(loss='quantile'), "
                   "one pipeline per quantile"),
         ("Output", "Minutes; P10, P50 and P90 from three pipelines"),
         ("Trained on", f"{len(jan):,} January 2025 trips (NYC TLC)"),
         ("Performance", f"February MAE {D['mae']:.1f} min vs {D['mae_base']:.1f} for the route median; "
                         f"{D['coverage']:.0%} of trips inside the range"),
         ("Limits", "No traffic, weather or event data; new zones fall back to the overall mean"),
         ("Retrain", "Monthly on the latest month, as tested here")],
        "half of trips move to a Saturday", "artefact['models'][0.5].predict(X)")

    # Measure: the rider test, sized on the February rates
    y, qt = D["y_test"], D["quotes"]
    late_m = float(np.mean(y > qt["Model median (P50)"] + app.LATE_MIN))
    late_b = float(np.mean(y > qt["January route median"] + app.LATE_MIN))
    n_arm = app.ab_size(late_b, late_m)
    sizes, tr_mae, va_mae = D["lc"]
    c = D["cands"]
    return dict(
        kind="trips", features=F, dummy=app.TR_DUMMY, lin=app.TR_LIN, hgb=app.TR_HGB, dows=app.DOW,
        n_jan=len(jan), n_feb=len(feb), n_zones=len(zones), n_pairs=D["n_pairs"], n_sample=TR_SAMPLE,
        n_routes=TR_ROUTES, covered=r(covered, 3), default=dict(pu=161, do=132, dow=1, hour=16),
        pu_means=pu_means,
        cands=[dict(name=k, mean=r(c[k][0].mean(), 3), sd=r(c[k][0].std(), 3)) for k in (app.TR_DUMMY, app.TR_LIN, app.TR_HGB)],
        lc=dict(sizes=[int(x) for x in sizes], train=[r(x, 3) for x in tr_mae.mean(1)], valid=[r(x, 3) for x in va_mae.mean(1)]),
        mae=r(D["mae"], 3), mae_base=r(D["mae_base"], 3), coverage=r(D["coverage"], 4),
        pinball=[r(D["pinball"][q], 2) for q in app.QS],
        by_hour=[dict(hour=int(h), model=r(x["model"], 3), base=r(x["base"], 3)) for h, x in D["by_hour"].iterrows()],
        cover_hour=[r(x, 4) for x in D["cover_hour"].to_numpy()],
        measure=dict(late_base=r(late_b, 4), late_model=r(late_m, 4), n_arm=r(n_arm),
                     days=int(max(1, np.ceil(2 * n_arm / (app.TRIPS_A_YEAR / 365))))),
        late_min=app.LATE_MIN, deploy=deploy, walk=walk("Trip times"))


CASES = {  # name: (train or load, value at stake, Act data, practitioner lab or None while not yet ported)
    "Upsell": (app.fit_upsell, app.up_value, act_upsell, lab_upsell),
    "Lifetime value": (app.fit_clv, app.lv_value, act_lifetime_value, lab_lifetime_value),
    "Pricing": (app.fit_pricing, app.pr_value, act_pricing, lab_pricing),
    "Marketing": (app.fit_incrementality, app.in_value, act_incrementality, lab_marketing),
    "Forecasting": (app.fit_forecast, app.fc_value, act_forecasting, lab_forecasting),
    "Trip times": (app.fit_trips, app.tr_value, act_trips, lab_trips),
}
MEMBER_FIELDS = ["industry", "task", "question", "why", "data", "synthetic", "public", "practice"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", metavar="SLUG", help="export these cases only, and skip site.json")
    only = ap.parse_args().only
    print(f"Exporting to {OUT.relative_to(HERE)} and {PUB.relative_to(HERE)} "
          "(models from data/cache; a missing model is trained first)")
    blurbs = step_blurbs()
    copy_raw()
    values = {}
    for name in C.CASE_ORDER:
        if only and SLUG[name] not in only:
            continue
        fit, value_fn, act_fn, lab_fn = CASES[name]
        D = fit()
        v = value_at_stake(name, value_fn(D))
        values[name] = v
        meta = C.USE_CASES[name]
        write(OUT / "cases" / f"{SLUG[name]}.json", dict(
            slug=SLUG[name], name=name, **{k: meta.get(k) for k in MEMBER_FIELDS}, brief=C.BRIEF[name],
            value=v, steps=dict(blurbs.get(name, {}), **app.LENS_BLURBS), act=act_fn(D),
            lab=lab_fn(D) if lab_fn else None))
    write_manifest()
    if only:
        print("Done (site.json not rewritten). Commit web/data and web/public/data.")
        return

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
    print("Done. Commit web/data and web/public/data so the site builds from them.")


if __name__ == "__main__":
    main()

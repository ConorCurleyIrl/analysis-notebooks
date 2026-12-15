"""The models behind The Value Case: data loading, the six cases' pipelines, scenarios and value at stake.

export_data.py imports this module, trains or loads each case's models (saved to ./data/cache with joblib, so a
second run is quick) and writes what the Next.js site shows: JSON for the numbers and text, parquet for the rows
DuckDB-WASM queries in the browser. Nothing here runs on Vercel.

The Trip times data is downloaded on first use into ./data/raw (about 120 MB); the synthetic datasets are committed
in ./data/synthetic (make_synthetic_data.py). Needs Python 3.12+ and scikit-learn 1.10+.

Sources: NYC TLC trip records. Synthetic: data/synthetic/*.parquet from make_synthetic_data.py.
"""

from __future__ import annotations

import functools
import inspect
import os
import ssl
import time
import urllib.request
from pathlib import Path

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())  # current CA roots for downloads

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer, make_column_selector, make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge, RidgeCV
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_pinball_loss, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, RandomizedSearchCV, ShuffleSplit, StratifiedKFold, TimeSeriesSplit, cross_val_predict, cross_validate, learning_curve, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler, TargetEncoder

from content import AUD_PER_USD


def memo(fn):
    """Compute once per set of arguments, as the app's Streamlit caches did. Arguments named with a leading
    underscore (data frames) are left out of the key, as Streamlit leaves them out of its hash."""
    sig = inspect.signature(fn)
    store: dict = {}

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        key = tuple((k, v) for k, v in bound.arguments.items() if not k.startswith("_"))
        if key not in store:
            store[key] = fn(*args, **kwargs)
        return store[key]

    return wrapper


# --------------------------------------------------------------------------
# Paths, versions, downloads and the model cache
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
CACHE = HERE / "data" / "cache"
RAW.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

SK_VERSION = sklearn.__version__
SSL_CTX = ssl.create_default_context(cafile=certifi.where())

SOURCES = {
    "yellow_tripdata_2025-01.parquet": "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet",
    "yellow_tripdata_2025-02.parquet": "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-02.parquet",
    "taxi_zone_lookup.csv": "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv",
}


def ensure(name: str) -> Path:
    """Download a raw file once, with a progress bar, and return its path."""
    path = RAW / name
    if path.exists():
        return path
    print(f"Downloading {name}…", flush=True)
    with urllib.request.urlopen(SOURCES[name], timeout=600, context=SSL_CTX) as r, open(f"{path}.part", "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f} of {total / 1e6:.0f} MB", end="", flush=True)
    os.replace(f"{path}.part", path)
    print()
    return path


def disk_cached(name: str, build):
    """Train once, save with joblib, load on later runs (the article's 'train offline, load at start')."""
    path = CACHE / f"{name}-sklearn-{SK_VERSION}.joblib"
    if path.exists():
        try:
            return joblib.load(path)
        except Exception:  # committed artefact from another numpy/pandas build: retrain rather than fail
            pass
    t0 = time.perf_counter()
    obj = build()
    obj["fit_secs"] = time.perf_counter() - t0
    joblib.dump(obj, path, compress=3)
    return obj

MODEL = "#3a7bd5"         # the model being shown (data hue)

GOOD, BAD = "#3fb44f", "#e8483c"


@memo
def fit_log() -> dict:
    """Rows, fit times and data notes for every model loaded in this server process."""
    return {}


def money(x: float, cur: str = "A$") -> str:
    sign = "−" if x < 0 else ""
    x = abs(x)
    return f"{sign}{cur}{x / 1e6:.1f}m" if x >= 1e6 else f"{sign}{cur}{x / 1e3:,.0f}k"


# ==========================================================================
# FORECASTING: TravelBooker (synthetic) FY27 bookings and margin plan, built from its drivers
# ==========================================================================
FY_PLAN = 2027                     # the financial year being planned (July 2026 to June 2027)
SEGMENTS = {"new": "New", "returning": "Returning", "recovered": "Recovered"}
FC_FEATS = ["doy", "dow", "sale", "public_holiday", "school_holidays", "t", "pay_later", "active_customers_k",
            "paid_search_k", "brand_adstock", "discount_k", "fare_index", "route_index"]
LEVERS = ["paid_search_k", "brand_k", "discount_k"]
ATTACH = {"hotel_attach": ("Hotel", 40), "insurance_attach": ("Insurance", 22), "car_attach": ("Car hire", 15)}
COMMISSION, BOOKING_FEE = 0.07, 12          # margin on a flight booking: commission on the fare plus a fee
CONTACT_RATE, HANDLE_MIN = 0.3, 8           # contact centre: contacts per booking, minutes per contact
GLM, BOOST, NAIVE = "Additive model (Poisson)", "Additive + boosting on residuals", "Last year plus growth"
BRIDGE = ["Base", "Paid search", "Discounts", "Search and discount together", "Brand", "Price pressure",
          "Route changes", "New initiatives"]


def fc_pipeline(alpha: float = 1e-4):
    """One additive model on the log scale: every driver is a separate, readable term."""
    prep = ColumnTransformer([
        ("season", SplineTransformer(n_knots=13, degree=3, extrapolation="periodic"), ["doy"]),
        ("calendar", OneHotEncoder(drop="first", sparse_output=False), ["dow", "sale"]),
        ("events", "passthrough", ["public_holiday", "school_holidays", "t", "pay_later"]),
        ("customers", FunctionTransformer(np.log, feature_names_out="one-to-one"), ["active_customers_k"]),
        ("spend", FunctionTransformer(np.log1p, feature_names_out="one-to-one"),  # diminishing returns
         ["paid_search_k", "discount_k"]),
        ("brand", StandardScaler(with_mean=False), ["brand_adstock"]),
        ("market", FunctionTransformer(np.log, feature_names_out="one-to-one"), ["fare_index", "route_index"]),
    ])
    return make_pipeline(prep, PoissonRegressor(alpha=alpha, solver="newton-cholesky", max_iter=500))


def fc_features(d: pd.DataFrame) -> pd.DataFrame:
    X = d.copy()
    X["doy"], X["dow"] = X["date"].dt.day_of_year, X["date"].dt.day_of_week.astype(str).astype("category")
    X["t"] = (X["date"] - pd.Timestamp("2021-07-01")).dt.days / 365.25
    X["brand_adstock"] = X["brand_k"].ewm(halflife=10).mean()
    return X


def fc_frame() -> pd.DataFrame:
    return fc_features(load_synthetic("travelbooker_daily"))


def seg_predict(models: dict, X: pd.DataFrame) -> dict:
    return {s: models[s].predict(X[FC_FEATS]) for s in SEGMENTS}


def decompose(models: dict, X: pd.DataFrame, ref: dict, init_uplift: np.ndarray | None = None) -> pd.DataFrame:
    """Daily bookings split into the bridge: base, each lever, price, routes and initiatives.

    The model is additive on the log scale, so each driver's effect against a reference value is exact. The gap
    between the forecast and the base is shared out in proportion to each driver's size on the log scale. Paid
    search and discounts are then split three ways: bookings only search would win, bookings only discounts would
    win, and bookings either would win on its own (the overlap, which last-click attribution counts twice).
    """
    def eta(Xc):
        return {s: np.log(v) for s, v in seg_predict(models, Xc).items()}

    full = eta(X)
    no_s, no_d = eta(X.assign(paid_search_k=0.0)), eta(X.assign(discount_k=0.0))
    no_b = eta(X.assign(brand_adstock=0.0))
    no_p = eta(X.assign(fare_index=ref["fare_index"]))
    no_r = eta(X.assign(route_index=ref["route_index"]))
    out = {k: np.zeros(len(X)) for k in BRIDGE}
    for s in SEGMENTS:
        f = full[s]
        a, b = f - no_s[s], f - no_d[s]
        parts = {"levers": a + b, "Brand": f - no_b[s], "Price pressure": f - no_p[s], "Route changes": f - no_r[s]}
        total_log = sum(parts.values())
        pred = np.exp(f)
        base = pred * np.exp(-total_log)
        share = np.divide(pred - base, total_log, out=np.zeros_like(pred), where=np.abs(total_log) > 1e-9)
        out["Base"] += base
        for k in ("Brand", "Price pressure", "Route changes"):
            out[k] += parts[k] * share
        lev = parts["levers"] * share
        r_s, r_d, r_sd = 1 - np.exp(-a), 1 - np.exp(-b), 1 - np.exp(-a - b)   # lost if switched off
        w = np.divide(1, r_sd, out=np.zeros_like(r_sd), where=r_sd > 1e-9)
        out["Paid search"] += lev * (r_sd - r_d) * w
        out["Discounts"] += lev * (r_sd - r_s) * w
        out["Search and discount together"] += lev * (r_s + r_d - r_sd) * w
    pred_total = sum(np.exp(full[s]) for s in SEGMENTS)
    up = init_uplift if init_uplift is not None else np.zeros(len(X))
    out["New initiatives"] = pred_total * up
    df = pd.DataFrame(out, index=X["date"].to_numpy())
    df["Forecast"] = df[BRIDGE].sum(axis=1)
    for s in SEGMENTS:
        df[SEGMENTS[s]] = np.exp(full[s]) * (1 + up)
    return df


def attach_feats(X: pd.DataFrame, sp: dict) -> pd.DataFrame:
    tot = sum(sp.values())
    return pd.DataFrame({"doy": X["doy"].to_numpy(), "new_share": sp["new"] / tot,
                         "disc": np.log1p(X["discount_k"].to_numpy())})


def fit_attach(train: pd.DataFrame, seg_pred: dict) -> dict:
    """Attach rate per product: Ridge on season, customer mix and discounting, weighted by bookings."""
    F = attach_feats(train, seg_pred)
    models = {}
    for col in ATTACH:
        m = make_pipeline(ColumnTransformer([("season", SplineTransformer(n_knots=7, extrapolation="periodic"),
                                              ["doy"])], remainder="passthrough"), Ridge(alpha=1.0))
        m.fit(F, train[col] / train["bookings"], ridge__sample_weight=train["bookings"])
        models[col] = m
    return models


def margin_of(X: pd.DataFrame, bookings: np.ndarray, attach: dict) -> np.ndarray:
    flight = bookings * (X["avg_fare_aud"].to_numpy() * COMMISSION + BOOKING_FEE)
    return flight + sum(attach[c] * ATTACH[c][1] for c in ATTACH)


def plan_inputs(d: pd.DataFrame, search=0.0, brand=0.0, discount=0.0, fare=0.0, routes=True) -> pd.DataFrame:
    """FY27 plan rows with scenario changes: budgets in %, fares in index points on top of the plan."""
    X = d.copy()
    p = X["fy"] == FY_PLAN
    X.loc[p, "paid_search_k"] *= 1 + search / 100
    X.loc[p, "brand_k"] *= 1 + brand / 100
    X.loc[p, "discount_k"] *= 1 + discount / 100
    X.loc[p, "fare_index"] += fare
    X.loc[p, "avg_fare_aud"] = 320 * X.loc[p, "fare_index"] / 100
    if not routes:
        X.loc[p, "route_index"] = X.loc[X["fy"] == FY_PLAN - 1, "route_index"].iloc[-1]
    X["brand_adstock"] = X["brand_k"].ewm(halflife=10).mean()
    return X[p].reset_index(drop=True)


def initiative_uplift(dates: pd.Series, on: bool, size: float) -> np.ndarray:
    """Fare alerts, launching 1 October 2026: the A/B test result, ramping in over 60 days. An assumption."""
    if not on:
        return np.zeros(len(dates))
    return size / 100 * np.clip((pd.to_datetime(dates) - pd.Timestamp("2026-10-01")).dt.days.to_numpy() / 60, 0, 1)


def scenario(M: dict, d: pd.DataFrame, search=0.0, brand=0.0, discount=0.0, fare=0.0, routes=True,
             init=True, init_size=2.0) -> dict:
    X = plan_inputs(d, search, brand, discount, fare, routes)
    up = initiative_uplift(X["date"], init, init_size)
    dec = decompose(M["models"], X, M["ref"], up)
    sp = {s: dec[SEGMENTS[s]].to_numpy() for s in SEGMENTS}
    A = M["attach"]
    F = attach_feats(X, sp)
    rates = {c: np.clip(m.predict(F), 0, 1) for c, m in A.items()}
    att = {c: rates[c] * dec["Forecast"].to_numpy() for c in ATTACH}
    margin = margin_of(X, dec["Forecast"].to_numpy(), att)
    spend = (X["paid_search_k"] + X["brand_k"] + X["discount_k"]).to_numpy() * 1000
    return dict(X=X, dec=dec, attach=att, margin=margin, spend=spend,
                bookings=float(dec["Forecast"].sum()), margin_total=float(margin.sum()),
                contribution=float(margin.sum() - spend.sum()))


def optimise_budget(M: dict, d: pd.DataFrame) -> dict:
    """Same total marketing and discount budget, split differently: which split earns the most contribution?"""
    X0 = plan_inputs(d)
    S, B, Dc = (float(X0[c].sum()) for c in LEVERS)
    base = scenario(M, d, init=False)
    best = (base["contribution"], 0.0, 0.0, 0.0)
    for s in np.arange(-50, 51, 10):      # each lever moves at most 50%: beyond that, history is silent
        for b in np.arange(-50, 51, 10):
            rest = S + B + Dc - S * (1 + s / 100) - B * (1 + b / 100)
            dd = (rest / Dc - 1) * 100
            if not -50 <= dd <= 50:
                continue
            r = scenario(M, d, s, b, dd, init=False)
            if r["contribution"] > best[0]:
                best = (r["contribution"], s, b, dd)
    return dict(gain=best[0] - base["contribution"], search=best[1], brand=best[2], discount=best[3],
                plan_contribution=base["contribution"])


def fit_forecast():
    d = fc_frame()
    hist = d[d["bookings"].notna()].reset_index(drop=True)

    def train(upto_fy: int, alpha: float) -> dict:
        tr = hist[hist["fy"] <= upto_fy]
        models = {s: fc_pipeline(alpha).fit(tr[FC_FEATS], tr[f"{s}_bookings"]) for s in SEGMENTS}
        resid = make_pipeline(
            ColumnTransformer([("cal", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                ["dow", "sale"])], remainder="passthrough"),
            HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0))
        fitted = sum(seg_predict(models, tr).values())
        cols = ["dow", "sale", "doy", "public_holiday", "school_holidays", "paid_search_k", "discount_k",
                "brand_adstock", "fare_index"]
        resid.fit(tr[cols], tr["bookings"] / fitted)
        att = fit_attach(tr, seg_predict(models, tr))
        return dict(models=models, resid=resid, resid_cols=cols, attach=att)

    def build():
        # the penalty, chosen on yearly time folds (each fold tests one financial year)
        fy = hist["fy"].to_numpy()
        folds = [(np.flatnonzero(fy < y), np.flatnonzero(fy == y)) for y in (2024, 2025, 2026)]
        search = GridSearchCV(fc_pipeline(), {"poissonregressor__alpha": [1e-6, 1e-4, 1e-2, 1e-1]}, cv=folds,
                              scoring="neg_mean_absolute_percentage_error").fit(hist[FC_FEATS], hist["bookings"])
        alpha = search.best_params_["poissonregressor__alpha"]
        # rolling-origin backtests: plan each year with everything known before it, using that year's inputs
        backtests = {}
        for y in (2024, 2025, 2026):
            B = train(y - 1, alpha)
            te = hist[hist["fy"] == y]
            glm = sum(seg_predict(B["models"], te).values())
            boost = glm * np.clip(B["resid"].predict(te[B["resid_cols"]]), .7, 1.3)
            prev, prev2 = hist[hist["fy"] == y - 1], hist[hist["fy"] == y - 2]
            growth = prev["bookings"].sum() / prev2["bookings"].sum()
            ly = prev.groupby(prev["date"].dt.month)["bookings"].sum() * growth
            m = te.groupby(te["date"].dt.month)
            backtests[y] = pd.DataFrame({
                "actual": m["bookings"].sum(), GLM: pd.Series(glm, index=te.index).groupby(te["date"].dt.month).sum(),
                BOOST: pd.Series(boost, index=te.index).groupby(te["date"].dt.month).sum(), NAIVE: ly})
            if y == 2026:
                backtests["fy26_models"] = B
        final = train(2026, alpha)
        cv = pd.DataFrame(search.cv_results_)[["param_poissonregressor__alpha", "mean_test_score", "std_test_score"]]
        return dict(**final, alpha=alpha, search=cv, backtests=backtests)

    M = disk_cached("fy-plan", build)
    fy26 = hist[hist["fy"] == 2026]
    M["ref"] = dict(fare_index=float(fy26["fare_index"].mean()), route_index=float(fy26["route_index"].mean()))
    bt = {y: M["backtests"][y] for y in (2024, 2025, 2026)}
    ratios = np.concatenate([(b["actual"] / b[GLM]).to_numpy() for b in bt.values()])
    fy_err = {k: [b[k].sum() / b["actual"].sum() - 1 for b in bt.values()] for k in (GLM, BOOST, NAIVE)}
    mon_err = {k: float(np.mean([np.mean(np.abs(b[k] / b["actual"] - 1)) for b in bt.values()]))
               for k in (GLM, BOOST, NAIVE)}
    plan = scenario(M, d)
    # FY range: the 12-month error seen in the backtests, as a normal spread (80% = 1.28 standard deviations)
    rms = float(np.sqrt(np.mean(np.square(fy_err[GLM]))))
    fit_log()["Forecasting"] = (len(hist), M["fit_secs"], "Synthetic TravelBooker FY22–FY26 (this repo)")
    return dict(M=M, d=d, hist=hist, plan=plan, ratios=ratios, fy_err=fy_err, mon_err=mon_err,
                fy_range=(plan["bookings"] * (1 - 1.28 * rms), plan["bookings"] * (1 + 1.28 * rms)),
                month_band=(np.quantile(ratios, .1), np.quantile(ratios, .9)),
                fy26_actual=float(hist.loc[hist["fy"] == 2026, "bookings"].sum()),
                opt=cached_optimise(M, d))


_OPT: dict = {}


def cached_optimise(M, d):
    if "opt" not in _OPT:
        path = CACHE / f"fy-plan-optimiser-sklearn-{SK_VERSION}.joblib"
        try:
            _OPT["opt"] = joblib.load(path)
        except Exception:  # missing, or saved by another numpy/pandas build
            _OPT["opt"] = optimise_budget(M, d)
            joblib.dump(_OPT["opt"], path)
    return _OPT["opt"]


def fy_months(series: pd.Series, dates: pd.Series) -> pd.Series:
    """Daily values summed by month, in financial-year order (July first)."""
    s = pd.Series(np.asarray(series), index=pd.to_datetime(dates).to_numpy()).resample("MS").sum()
    s.index = s.index.strftime("%b %y")
    return s


def fc_value(D) -> dict:
    opt, plan = D["opt"], D["plan"]
    e = np.mean(np.abs(D["fy_err"][GLM]))
    return dict(
        note="The reallocation alone pays for the model, but it is not why it is built. This forecast is an input "
             "to other decisions: contact-centre rosters, pricing, budgets and targets, the marketing calendar, "
             "reacting to market changes, and what each lever is expected to deliver. Get it wrong and every plan "
             "built on it inherits the error.",
        value=opt["gain"], cur="A$", value_sub="more contribution from the same marketing and discount budget",
        measure_sub=f"{e:.1%} average error over three backtest years",
        assumptions=[f"Flight margin: {COMMISSION:.0%} commission on the fare plus a A${BOOKING_FEE} fee",
                     "Attachment margin: " + ", ".join(f"{n} A${v}" for n, v in ATTACH.values()),
                     f"Total FY27 marketing and discount budget held at {aud(plan['spend'].sum())}",
                     "Lever effects from five years of history; confirm with a spend hold-out before moving money"])


# ==========================================================================
# PRICING: Harvest Lane (synthetic) grocery price elasticity with double machine learning
# ==========================================================================
PR_CONTROLS = ["store", "product", "category", "woy", "holiday", "display", "cost_index", "competitor_index",
               "store_affluence", "store_size"]
PR_GUARD = 5            # the most a regular price may move in one review, %
PR_CATS = ["Staples", "Dairy", "Produce", "Drinks", "Snacks", "Premium"]
NAIVE_E, PRED_E, DML_E = "Naive (within product)", "Predictive boosting", "Double ML"


def pr_frame() -> pd.DataFrame:
    g = load_synthetic("grocery_prices")
    g["ly"], g["lp"] = np.log1p(g["units"]), np.log(g["price"])
    g["woy"] = g["week"].dt.isocalendar().week.astype(int)
    for c in ("store", "product", "category"):
        g[c] = g[c].astype("category")
    return g


def pr_hgb():
    return HistGradientBoostingRegressor(categorical_features="from_dtype", max_iter=300, learning_rate=0.1,
                                         max_leaf_nodes=63, random_state=0)


def _slope(x, y) -> tuple[float, float]:
    """Least-squares slope through the origin, with a heteroskedasticity-robust standard error."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = float(x @ y / (x @ x))
    se = float(np.sqrt(np.sum((x * (y - b * x)) ** 2)) / (x @ x))
    return b, se


def fit_pricing():
    g = pr_frame()

    def build():
        X = g[PR_CONTROLS]
        cv = GroupKFold(n_splits=3)   # whole weeks held out together, so a fold never sees its own week
        q_hat = cross_val_predict(pr_hgb(), X, g["ly"], cv=cv, groups=g["week"])
        m_hat = cross_val_predict(pr_hgb(), X, g["lp"], cv=cv, groups=g["week"])
        demean = lambda s: s - s.groupby(g["product"], observed=True).transform("mean")  # noqa: E731
        ry, rp, dy, dp = g["ly"] - q_hat, g["lp"] - m_hat, demean(g["ly"]), demean(g["lp"])
        Xp = X.assign(lp=g["lp"])
        pred = pr_hgb().fit(Xp, g["ly"])
        rows = []
        for level, key in (("category", PR_CATS), ("product", list(g["product"].cat.categories))):
            for k in key:
                m = (g[level] == k).to_numpy()
                d_b, d_se = _slope(rp[m], ry[m])
                n_b, _ = _slope(dp[m], dy[m])
                bump = Xp[m].assign(lp=Xp["lp"][m] + np.log(1.05))
                p_b = float((pred.predict(bump) - pred.predict(Xp[m])).mean() / np.log(1.05))
                rows.append(dict(level=level, key=k, category=g.loc[m, "category"].iloc[0],
                                 truth=float(g.loc[m, "true_elasticity"].mean()),
                                 **{NAIVE_E: n_b, PRED_E: p_b, DML_E: d_b}, se=d_se))
        r2 = dict(units=1 - np.var(ry) / np.var(g["ly"]), price=1 - np.var(rp) / np.var(g["lp"]))
        # full-sample nuisance models: the served demand function is q(X) + theta * (log price - m(X))
        q_full, m_full = pr_hgb().fit(X, g["ly"]), pr_hgb().fit(X, g["lp"])
        return dict(est=pd.DataFrame(rows), r2=r2, q=q_full, m=m_full, pred=pred,
                    resid=pd.DataFrame({"category": g["category"].to_numpy(), "rp": rp, "ry": ry}).sample(
                        6000, random_state=0))

    M = disk_cached("pricing", build)
    est = M["est"]
    cat = est[est["level"] == "category"].set_index("key")
    prod = est[est["level"] == "product"].set_index("key")
    # the pricing decision, per product: regular price, cost and a year of regular-price units
    last = g[g["week"] >= g["week"].max() - pd.Timedelta(weeks=12)]
    reg = g[g["promo"] == 0]
    base = pd.DataFrame({
        "category": last.groupby("product", observed=True)["category"].first().astype(str),
        "price": last.groupby("product", observed=True)["regular_price"].mean(),
        "cost": last.groupby("product", observed=True)["unit_cost"].mean(),
        "units": reg.groupby("product", observed=True)["units"].sum() / 2,
        "truth": prod["truth"]})
    fit_log()["Pricing"] = (len(g), M["fit_secs"], "Synthetic Harvest Lane grocery prices (this repo)")
    return dict(g=g, M=M, cat=cat, prod=prod, base=base)


def price_plan(base: pd.DataFrame, elasticity: pd.Series, guard: float) -> pd.DataFrame:
    """Margin-maximising regular price per product for a given elasticity, inside the guardrail."""
    p0, c, e = base["price"], base["cost"], elasticity.reindex(base.index)
    grid = np.linspace(1 - guard / 100, 1 + guard / 100, 41)
    best = np.array([grid[np.argmax([(p * k - cc) * k ** ee for k in grid])] for p, cc, ee in zip(p0, c, e)])
    out = base.copy()
    out["est"] = e
    out["change"] = best - 1
    out["new_price"] = p0 * best
    return out


def margin_gain(plan: pd.DataFrame, judge: str = "truth") -> pd.Series:
    """Margin a year from the plan: judged with the true elasticity (known only because the data is synthetic),
    or with judge="est", the elasticity the plan was built on, as it would be outside a synthetic dataset."""
    k = plan["new_price"] / plan["price"]
    before = (plan["price"] - plan["cost"]) * plan["units"]
    after = (plan["new_price"] - plan["cost"]) * plan["units"] * k ** plan[judge]
    return after - before


def pr_value(D) -> dict:
    plan = price_plan(D["base"], D["prod"][DML_E], PR_GUARD)
    est, true = float(margin_gain(plan, "est").sum()), float(margin_gain(plan).sum())
    return dict(
        value=est * PR_RANGE_SCALE, cur="A$",
        value_sub=f"{aud(est)} on 48 products, about {aud(est * PR_RANGE_SCALE)} across the core range",
        measure_sub=f"judged against the known elasticities: {aud(true)} on the 48 products",
        assumptions=[f"Regular prices move at most ±{PR_GUARD}% in a review",
                     f"48 modelled products are about a tenth of the core range priced this way ({PR_RANGE_SCALE:.0f}×)",
                     f"Valued on the double ML elasticities; the known elasticities give {aud(true * PR_RANGE_SCALE)} "
                     "across the range",
                     "Promotional prices and cross-product effects are out of scope"])


PR_RANGE_SCALE = 10


# ==========================================================================
# INCREMENTALITY: TravelBooker (synthetic) regional hold-out of brand-keyword search
# ==========================================================================
MARGIN_PER_BOOKING = 47        # flight commission and fee plus attachments, from the Forecasting case
DEFENSIVE_SHARE = 0.2          # brand bidding kept where competitors bid on our name
IN_KNOWN = -0.015              # the effect make_synthetic_data.py builds in: brand search off costs 1.5% of bookings


def geo_frame() -> pd.DataFrame:
    return load_synthetic("travelbooker_geo")


def synth_control(W: pd.DataFrame, treated: list, controls: list, pre: np.ndarray):
    """Predict the treated regions' total from the control regions, learned on the weeks before the test."""
    y, X = np.log(W[treated].sum(axis=1)), np.log(W[controls])
    model = RidgeCV(alphas=np.logspace(-2, 3, 20), cv=TimeSeriesSplit(n_splits=5)).fit(X[pre], y[pre])
    cf = np.exp(model.predict(X))
    return model, cf, np.exp(y)


def fit_incrementality():
    d = geo_frame()
    W = d.pivot(index="date", columns="region", values="bookings")
    tr = d.groupby("region")["treated"].first()
    T, C = list(tr[tr == 1].index), list(tr[tr == 0].index)
    pre = (d.groupby("date")["period"].first() == "Before").to_numpy()

    def build():
        model, cf, act = synth_control(W, T, C, pre)
        lift = act[~pre].sum() / cf[~pre].sum() - 1
        rng = np.random.default_rng(0)
        placebo = {}
        for k in (6, 12, 18):  # fake tests among control regions: what noise alone produces
            out = []
            for _ in range(120):
                fake = list(rng.choice(C, min(k, len(C) - 6), replace=False))
                rest = [c for c in C if c not in fake]
                _, cf_p, act_p = synth_control(W, fake, rest, pre)
                out.append(act_p[~pre].sum() / cf_p[~pre].sum() - 1)
            placebo[k] = np.array(out)
        b = d.groupby(["treated", "period"])["bookings"].sum().unstack()
        did = (b.loc[1, "Test"] / b.loc[1, "Before"]) / (b.loc[0, "Test"] / b.loc[0, "Before"]) - 1
        naive = d[d["period"] == "Test"].groupby("treated")["bookings"].mean()
        return dict(model=model, cf=cf, act=act, lift=float(lift), placebo=placebo, did=float(did),
                    naive=float(naive[1] / naive[0] - 1))

    M = disk_cached("geo-test", build)
    sd = float(M["placebo"][12].std())
    days = int((~pre).sum())
    test = d[d["period"] == "Test"]
    before = d[d["period"] == "Before"]
    nat_day = float(d.groupby("date")["bookings"].sum().mean())
    spend_yr = float(before.groupby("date")["brand_search_spend_k"].sum().mean() * 365 * 1000)
    claimed = float(before["brand_search_last_click"].sum() / before["bookings"].sum())
    fit_log()["Marketing"] = (len(d), M["fit_secs"], "Synthetic TravelBooker regional test (this repo)")
    return dict(d=d, W=W, T=T, C=C, pre=pre, M=M, sd=sd, days=days, test=test, nat_day=nat_day,
                spend_yr=spend_yr, claimed=claimed,
                p=float(np.mean(np.abs(M["placebo"][12]) >= abs(M["lift"]))),
                ci=(M["lift"] - 1.96 * sd, M["lift"] + 1.96 * sd))


def brand_case(D, lift: float, keep_share: float = DEFENSIVE_SHARE, margin: float = MARGIN_PER_BOOKING) -> dict:
    """A year of cutting brand-keyword search to the defensive share, at a given incremental effect."""
    bookings_yr = D["nat_day"] * 365
    lost = abs(lift) * bookings_yr * (1 - keep_share)
    saved = D["spend_yr"] * (1 - keep_share)
    return dict(saved=saved, lost_bookings=lost, lost_margin=lost * margin, net=saved - lost * margin,
                iroas=abs(lift) * bookings_yr * margin / D["spend_yr"],
                roas_claimed=D["claimed"] * bookings_yr * margin / D["spend_yr"])


def in_value(D) -> dict:
    cs = brand_case(D, D["M"]["lift"])
    lo, hi = D["ci"]
    return dict(
        value=cs["net"], cur="A$", value_sub="a year from cutting brand-keyword search to defensive cover",
        measure_sub=f"estimated effect {D['M']['lift']:+.1%} of bookings (95% {lo:+.1%} to {hi:+.1%}); "
                    f"known effect {IN_KNOWN:+.1%}",
        assumptions=[f"Valued on the test's estimate; the known effect gives {aud(brand_case(D, IN_KNOWN)['net'])} "
                     "a year",
                     f"Margin per booking A${MARGIN_PER_BOOKING} (flights and attachments, Forecasting case)",
                     f"{DEFENSIVE_SHARE:.0%} of brand bidding kept where competitors bid on the name",
                     f"Brand search spend {aud(D['spend_yr'])} a year; effect scales linearly with the cut",
                     "No spill-over between regions; national bookings as in the test period"])


# ==========================================================================
# TRIPS: NYC taxi ETA with TargetEncoder and quantile boosting
# ==========================================================================
TRIP_FEATS = ["pu", "do", "pair", "hour", "dow"]

QS = (0.1, 0.5, 0.9)


def load_trips(name, n, seed=0):
    d = pd.read_parquet(ensure(name), columns=["tpep_pickup_datetime", "tpep_dropoff_datetime",
                                               "PULocationID", "DOLocationID"])
    d["minutes"] = (d["tpep_dropoff_datetime"] - d["tpep_pickup_datetime"]).dt.total_seconds() / 60
    month = int(name[-10:-8])
    d = d[d["minutes"].between(1, 180) & (d["tpep_pickup_datetime"].dt.month == month)
          & (d["PULocationID"] < 264) & (d["DOLocationID"] < 264)]
    counts = (d["PULocationID"].astype(str) + "-" + d["DOLocationID"].astype(str)).value_counts()
    d = d.sample(n, random_state=seed)
    return pd.DataFrame(dict(
        pu=d["PULocationID"].astype(str), do=d["DOLocationID"].astype(str),
        pair=d["PULocationID"].astype(str) + "-" + d["DOLocationID"].astype(str),
        hour=d["tpep_pickup_datetime"].dt.hour, dow=d["tpep_pickup_datetime"].dt.day_of_week,
        minutes=d["minutes"])), counts


TR_DUMMY, TR_LIN, TR_HGB = "Overall median (DummyRegressor)", "TargetEncoder + ridge", "TargetEncoder + boosting"


def _route_encoder():
    return TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=0))


def _trip_pipe(q, iters=300):
    return make_pipeline(
        ColumnTransformer([("route", _route_encoder(), ["pu", "do", "pair"])], remainder="passthrough",
                          verbose_feature_names_out=False),
        HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=iters, random_state=0))


def _trip_linear():
    return make_pipeline(
        ColumnTransformer([("route", _route_encoder(), ["pu", "do", "pair"]),
                           ("time", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["hour", "dow"])],
                          verbose_feature_names_out=False),
        RidgeCV(alphas=np.logspace(-2, 3, 6)))


@memo
def fit_trips():
    zones = pd.read_csv(ensure("taxi_zone_lookup.csv"))
    zones = zones[zones["LocationID"] < 264]
    jan, jan_counts = load_trips("yellow_tripdata_2025-01.parquet", 800_000)
    feb, _ = load_trips("yellow_tripdata_2025-02.parquet", 300_000)

    def build():
        X, y = jan[TRIP_FEATS], jan["minutes"]
        models = {q: _trip_pipe(q).fit(X, y) for q in QS}
        hold = ShuffleSplit(n_splits=2, test_size=100_000, random_state=0)
        sizes, tr_s, va_s = learning_curve(_trip_pipe(0.5, 150), X, y, cv=hold, scoring="neg_mean_absolute_error",
                                           train_sizes=[10_000, 40_000, 160_000, 400_000])
        cands = {nm: (-cross_validate(m, X, y, cv=hold, scoring="neg_mean_absolute_error")["test_score"],)
                 for nm, m in {TR_DUMMY: DummyRegressor(strategy="median"), TR_LIN: _trip_linear()}.items()}
        cands[TR_HGB] = (-va_s[-1],)
        return dict(models=models, lc=(sizes, -tr_s, -va_s), cands=cands)

    M = disk_cached("trips", build)
    preds = {q: m.predict(feb[TRIP_FEATS]) for q, m in M["models"].items()}
    pair_med = jan.groupby("pair")["minutes"].median()
    base = feb["pair"].map(pair_med).fillna(jan["minutes"].median()).to_numpy()
    y = feb["minutes"].to_numpy()
    by_hour = pd.DataFrame({"hour": feb["hour"], "model": np.abs(preds[0.5] - y), "base": np.abs(base - y)}) \
        .groupby("hour").mean()
    enc = M["models"][0.5][0].named_transformers_["route"]
    pu_means = pd.Series(enc.encodings_[0], index=enc.categories_[0])
    raw = jan.groupby("pair")["minutes"].agg(["mean", "size"])
    shrink = raw.join(pd.Series(enc.encodings_[2], index=enc.categories_[2], name="encoded"), how="inner")
    shrink = shrink.sample(min(len(shrink), 6000), random_state=0)
    inside = (y >= preds[0.1]) & (y <= preds[0.9])
    fit_log()["Trip times"] = (len(jan) + len(feb), M["fit_secs"], "NYC TLC yellow taxi, Jan 2025 train, Feb 2025 test")
    return dict(models=M["models"], zones=zones, jan=jan, jan_counts=jan_counts, by_hour=by_hour,
                mae=mean_absolute_error(y, preds[0.5]), mae_base=mean_absolute_error(y, base),
                coverage=float(inside.mean()), pu_means=pu_means,
                n_pairs=int(jan_counts.size), y_test=y, feb=feb, lc=M["lc"], cands=M["cands"], shrink=shrink,
                cover_hour=pd.Series(inside).groupby(feb["hour"].to_numpy()).mean(),
                pinball={q: mean_pinball_loss(y, preds[q], alpha=q) for q in QS},
                quotes={"January route median": base, "Model median (P50)": preds[0.5], "Model P90": preds[0.9]})


# ==========================================================================
# LIFETIME VALUE: synthetic health fund, lapse risk and three-year value
# ==========================================================================
SYN = HERE / "data" / "synthetic"
H_FEATS = ["age", "state", "metro", "membership", "hospital_tier", "extras_tier", "excess", "tenure_years",
           "lhc_loading_pct", "rebate_tier", "channel", "payment_frequency", "premium_monthly",
           "net_premium_monthly", "price_increase_pct", "hospital_admissions_12m", "hospital_benefits_12m",
           "extras_claims_12m", "extras_benefits_12m", "app_registered", "app_logins_90d", "complaints_12m", "nps",
           "life_event_12m"]
HGB_CAT = dict(categorical_features="from_dtype", random_state=0)
LV_DUMMY, LV_LR, LV_HGB = "Base rate (DummyClassifier)", "Logistic regression", "Gradient boosting, tuned"
QUADRANTS = {
    (True, True): ("Protect", "valuable and at risk: a retention call or a cover review", BAD),
    (True, False): ("Reward", "valuable and settled: loyalty benefits, not discounts", MODEL),
    (False, True): ("Watch", "at risk but low margin: low-cost digital nudges", "#f08a2c"),
    (False, False): ("Maintain", "settled, low margin: business as usual", "#9aa08c"),
}


@memo
def load_synthetic(name: str) -> pd.DataFrame:
    """Parquet files committed in data/synthetic, regenerated by make_synthetic_data.py if missing."""
    path = SYN / f"{name}.parquet"
    if not path.exists():
        import make_synthetic_data

        make_synthetic_data.main()
    d = pd.read_parquet(path)
    return d.astype({c: "int8" for c in d.select_dtypes(bool).columns})  # imputers and scalers want numbers


def aud(x: float) -> str:
    """Dollars as people say them: exact below A$10k, then A$767k or A$2.6m."""
    return money(x) if abs(x) >= 10_000 else ("−A$" if x < 0 else "A$") + f"{abs(x):,.0f}"


@memo
def fit_clv():
    d = load_synthetic("health_members")
    tr, te = train_test_split(d, test_size=0.25, random_state=0, stratify=d["lapsed_12m"])
    X_tr, X_te = tr[H_FEATS], te[H_FEATS]

    def build():
        y_l = tr["lapsed_12m"]
        folds = StratifiedKFold(3, shuffle=True, random_state=0)
        metrics = {"auc": "roc_auc", "ap": "average_precision"}
        search = RandomizedSearchCV(
            HistGradientBoostingClassifier(max_iter=300, **HGB_CAT),
            {"learning_rate": [0.03, 0.05, 0.1], "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [20, 50, 100],
             "l2_regularization": [0.0, 1.0, 5.0]},
            n_iter=8, cv=folds, scoring=metrics, refit="auc", random_state=0).fit(X_tr, y_l)
        lapse = search.best_estimator_
        encode = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_include="category")),
            (make_pipeline(SimpleImputer(), StandardScaler()), make_column_selector(dtype_exclude="category")))
        lapse_lr = make_pipeline(encode, LogisticRegression(max_iter=3000)).fit(X_tr, y_l)
        cands = {}
        for nm, m in {LV_DUMMY: DummyClassifier(strategy="prior"), LV_LR: clone(lapse_lr)}.items():
            cv = cross_validate(m, X_tr, y_l, cv=folds, scoring=metrics)
            cands[nm] = (cv["test_auc"], cv["test_ap"])
        r, b = search.cv_results_, search.best_index_
        cands[LV_HGB] = tuple(np.array([r[f"split{i}_test_{k}"][b] for i in range(3)]) for k in ("auc", "ap"))
        smp = X_tr.sample(10_000, random_state=0)
        cat = [isinstance(smp[c].dtype, pd.CategoricalDtype) for c in H_FEATS]
        Xm = smp.apply(lambda col: col.cat.codes if isinstance(col.dtype, pd.CategoricalDtype) else col)
        mi = mutual_info_classif(Xm.fillna(Xm.median()), y_l.loc[smp.index], discrete_features=cat, random_state=0)
        value = {"mean": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, **HGB_CAT),
                 **{q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=400, learning_rate=0.05,
                                                     **HGB_CAT) for q in (0.1, 0.9)}}
        for m in value.values():
            m.fit(X_tr, tr["clv_3y"])
        s = te.sample(5000, random_state=0)
        imp_value = permutation_importance(value["mean"], s[H_FEATS], s["clv_3y"], scoring="r2", n_repeats=5,
                                           random_state=0).importances_mean
        imp_lapse = permutation_importance(lapse, s[H_FEATS], s["lapsed_12m"], scoring="roc_auc", n_repeats=5,
                                           random_state=0).importances_mean
        return dict(lapse=lapse, lapse_lr=lapse_lr, value=value, imp_value=imp_value, imp_lapse=imp_lapse,
                    cands=cands, mi=mi, search=search_table(r, metric="auc"), n_configs=len(r["params"]))

    M = disk_cached("lifetime-value", build)
    y = te["clv_3y"].to_numpy()
    v = {k: m.predict(X_te) for k, m in M["value"].items()}
    p = {"Gradient boosting": M["lapse"].predict_proba(X_te)[:, 1],
         "Logistic regression": M["lapse_lr"].predict_proba(X_te)[:, 1]}
    margin = tr["clv_3y"].sum() / (tr["premium_monthly"].sum() * 36)  # finance's rule of thumb
    fit_log()["Lifetime value"] = (len(d), M["fit_secs"], "Synthetic health fund (this repo)")
    return dict(
        M=M, d=d, tr=tr, te=te, v=v, p=p, margin=margin, base_rate=float(d["lapsed_12m"].mean()),
        cal={k: calibration_curve(te["lapsed_12m"], s, n_bins=10, strategy="quantile") for k, s in p.items()},
        brier={k: brier_score_loss(te["lapsed_12m"], s) for k, s in p.items()},
        auc={k: roc_auc_score(te["lapsed_12m"], s) for k, s in p.items()},
        r2=r2_score(y, v["mean"]), r2_rule=r2_score(y, te["premium_monthly"] * 36 * margin),
        cover=float(np.mean((y >= v[0.1]) & (y <= v[0.9]))),
        v_thr=float(np.median(v["mean"])), r_thr=2 * float(d["lapsed_12m"].mean()),
        per_adm=d["hospital_benefits_12m"].sum() / d["hospital_admissions_12m"].sum(),
        per_extra=d["extras_benefits_12m"].sum() / d["extras_claims_12m"].sum(),
    )

LATE_MIN, LATE_COST_USD, TRIPS_A_YEAR = 5, 3.0, 40e6


def tr_value(D) -> dict:
    y, q = D["y_test"], D["quotes"]
    late = {k: float(np.mean(y > v + LATE_MIN)) for k, v in q.items()}
    m, b = late["Model median (P50)"], late["January route median"]
    return dict(
        value=(b - m) * TRIPS_A_YEAR * LATE_COST_USD * AUD_PER_USD, cur="A$",
        value_sub="fewer badly late rides than the lookup table",
        measure=f"Rides {LATE_MIN}+ min late", measure_sub=f"{m:.1%} with the model vs {b:.1%}",
        baseline="Last month's route median", baseline_sub="the lookup-table quote",
        assumptions=[f"A ride {LATE_MIN}+ minutes later than promised costs US${LATE_COST_USD:.0f}, about "
                     f"A${LATE_COST_USD * AUD_PER_USD:.2f} at {AUD_PER_USD} (support, credits, riders who switch)",
                     f"{TRIPS_A_YEAR / 1e6:.0f} million yellow-taxi rides a year",
                     f"Late-ride rates measured on {len(y):,} February 2025 test trips"])


SAVE_RATE, OFFER_AUD = 0.2, 150


def lv_value(D) -> dict:
    te, p, v = D["te"], D["p"]["Gradient boosting"], np.maximum(D["v"]["mean"], 0)
    lapsed = te["lapsed_12m"].to_numpy()
    target = (D["v"]["mean"] >= D["v_thr"]) & (p >= D["r_thr"])
    n = int(target.sum())
    kept = float((lapsed[target] * v[target]).sum()) * SAVE_RATE - OFFER_AUD * n
    untargeted = float((lapsed * v).mean()) * n * SAVE_RATE - OFFER_AUD * n
    scale = len(D["d"]) / len(te)
    return dict(
        value=(kept - untargeted) * scale, cur="A$", value_sub="more value kept than an untargeted offer",
        measure="Value-weighted retention", measure_sub=f"{n * scale:,.0f} members on the Protect list",
        baseline="Same-size untargeted offer", baseline_sub="a retention budget spread evenly",
        assumptions=[f"Retention call and cover review: A${OFFER_AUD} each",
                     f"Keeps {SAVE_RATE:.0%} of members who would otherwise leave (the hold-out confirms it)",
                     "Value kept: each saved member's three-year value",
                     f"{len(te):,} test members scaled to the fund's {len(D['d']):,}"])


UP_MARGIN, UP_CALL, CAMPAIGNS = 900, 60, 2


def up_value(D) -> dict:
    prof = {k: float(np.max(extra * UP_MARGIN - kk * UP_CALL)) for k, (_, kk, extra) in D["curves"].items()}
    scale = len(D["d"]) / D["n_test"]
    up, resp = prof["Uplift model (T-learner)"], prof["Response model"]
    return dict(
        value=(up - resp) * scale * CAMPAIGNS, cur="A$", value_sub="more campaign profit than the usual propensity list",
        measure_sub=f"whole base: {money(up * scale)} vs {money(resp * scale)} profit a campaign",
        baseline="Propensity (response) list", baseline_sub="call who is most likely to buy",
        assumptions=[f"Margin per signed contract: A${UP_MARGIN}", f"Cost per call: A${UP_CALL}",
                     f"{CAMPAIGNS} campaigns a year, each list cut at its most profitable size",
                     f"{D['n_test']:,} test accounts scaled to all {len(D['d']):,}"])


def ab_size(p1: float, p2: float) -> float:
    """Units per arm to detect p1 against p2 with a two-sided 5% test and 80% power."""
    return (1.96 + 0.8416) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / max((p1 - p2) ** 2, 1e-12)


# --------------------------------------------------------------------------
# Model development, evaluation and deployment helpers shared by every tab
# --------------------------------------------------------------------------
def search_table(cv_results: dict, metric: str = "score", sign: float = 1.0, fmt: str = "{:.3f}", top: int = 8):
    """The best configurations a RandomizedSearchCV tried, as a readable table."""
    r = pd.DataFrame(cv_results).sort_values(f"rank_test_{metric}").head(top)
    out = r[[c for c in r if c.startswith("param_")]].rename(columns=lambda c: c[6:].replace("_", " "))
    out.insert(0, "Rank", r[f"rank_test_{metric}"].to_numpy())
    out["CV score"] = [fmt.format(sign * m) + " ± " + fmt.format(s) for m, s in
                       zip(r[f"mean_test_{metric}"], r[f"std_test_{metric}"])]
    out["Fit time"] = [f"{t:.1f} s" for t in r["mean_fit_time"]]
    return out.astype(str)


@memo
def input_contract(name: str, _X: pd.DataFrame) -> pd.DataFrame:
    """The schema a scoring service should enforce, read from the training data."""
    rows = []
    for c in _X.columns:
        s = _X[c]
        if not pd.api.types.is_numeric_dtype(s):
            vals = s.astype(str).value_counts()
            rows.append((c, "category", f"{len(vals):,} known values, e.g. " + ", ".join(vals.index[:3]),
                         f"{s.isna().mean():.1%}"))
        else:
            kind = "integer" if pd.api.types.is_integer_dtype(s) else "number"
            rows.append((c, kind, f"{s.min():,.4g} to {s.max():,.4g}", f"{s.isna().mean():.1%}"))
    return pd.DataFrame(rows, columns=["Feature", "Type", "Accepted values (from training)", "Missing"])


@memo
def artefact_stats(cache_name: str) -> tuple[float, float]:
    path = CACHE / f"{cache_name}-sklearn-{SK_VERSION}.joblib"
    t0 = time.perf_counter()
    joblib.load(path)
    return path.stat().st_size / 1e6, time.perf_counter() - t0


def serving_code(cache_name: str, X: pd.DataFrame, call: str) -> str:
    py = {"category": "str", "integer": "int", "number": "float"}
    schema = input_contract(cache_name, X)
    fields = "\n".join(f"    {r.Feature}: {py[r.Type]}" + (" | None = None" if r.Missing != "0.0%" else "")
                       for r in schema.itertuples())
    return f'''\
# serve.py: load once at start-up, validate every request, score
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

artefact = joblib.load("{cache_name}-sklearn-{SK_VERSION}.joblib")   # trained offline; pin scikit-learn=={SK_VERSION}
app = FastAPI()

class Row(BaseModel):                       # the input contract, enforced by pydantic
{fields}

@app.post("/score")
def score(rows: list[Row]) -> list[float]:
    X = pd.DataFrame([r.model_dump() for r in rows])
    return {call}.tolist()'''


# ==========================================================================
# UPSELL: synthetic parcel shippers, uplift modelling on a randomised campaign
# ==========================================================================
U_FEATS = ["industry", "state", "metro", "platform", "integrated", "account_age_months", "parcels_per_month",
           "growth_yoy", "avg_weight_kg", "express_share", "international_share", "returns_rate", "regional_share",
           "late_delivery_rate", "support_tickets_90d", "spend_12m"]
U_PARAMS = dict(categorical_features="from_dtype", max_leaf_nodes=15, min_samples_leaf=100, learning_rate=0.05,
                max_iter=300, random_state=0)
U_SEGMENTS = {"Persuadable": MODEL, "Sure thing": GOOD, "Lost cause": "#9aa08c", "Sleeping dog": BAD}


def upsell_segment(p0, uplift):
    return np.select([uplift < 0, uplift >= 0.05, p0 >= 0.2], ["Sleeping dog", "Persuadable", "Sure thing"],
                     "Lost cause")


def uplift_curve(score, treated, y, points=101):
    """Extra signings if the top x% by score were called, measured on a randomised test set."""
    o = np.argsort(-score, kind="stable")
    t, yy = treated[o], y[o]
    nt, nc = np.cumsum(t), np.cumsum(~t)
    lift = np.where((nt >= 20) & (nc >= 20),
                    np.cumsum(yy & t) / np.maximum(nt, 1) - np.cumsum(yy & ~t) / np.maximum(nc, 1), 0)
    extra = np.r_[0, lift * np.arange(1, len(o) + 1)]
    x = np.linspace(0, 1, points)
    k = (x * len(o)).astype(int)
    return x, k, extra[k]


def shipper_spend(parcels, weight, express, intl):
    return parcels * 12 * (10.5 + 2.8 * weight + 9 * express + 28 * intl)


@memo
def fit_upsell():
    d = load_synthetic("parcel_shippers")
    tr, te = train_test_split(d, test_size=0.3, random_state=0,
                              stratify=d["offered"].astype(str) + d["converted_90d"].astype(str))

    def build():
        t = tr["offered"] == 1
        called = HistGradientBoostingClassifier(**U_PARAMS).fit(tr.loc[t, U_FEATS], tr.loc[t, "converted_90d"])
        not_called = clone(called).fit(tr.loc[~t, U_FEATS], tr.loc[~t, "converted_90d"])
        s_learner = HistGradientBoostingClassifier(**U_PARAMS).fit(tr[U_FEATS].assign(offered=tr["offered"]),
                                                                   tr["converted_90d"])
        folds = StratifiedKFold(3, shuffle=True, random_state=0)
        arm_auc = {nm: cross_validate(HistGradientBoostingClassifier(**U_PARAMS), tr.loc[m, U_FEATS],
                                      tr.loc[m, "converted_90d"], cv=folds, scoring="roc_auc")["test_score"]
                   for nm, m in {"Called": t, "Not called": ~t}.items()}
        return dict(called=called, not_called=not_called, s_learner=s_learner, arm_auc=arm_auc)

    M = disk_cached("upsell", build)
    X = te[U_FEATS]
    p1, p0 = M["called"].predict_proba(X)[:, 1], M["not_called"].predict_proba(X)[:, 1]
    treated, y = te["offered"].to_numpy() == 1, te["converted_90d"].to_numpy() == 1
    scores = {"Uplift model (T-learner)": p1 - p0, "Response model": p1,
              "True uplift (known: synthetic)": te["true_uplift"].to_numpy()}
    curves = {k: uplift_curve(s, treated, y) for k, s in scores.items()}
    s_up = M["s_learner"].predict_proba(X.assign(offered=1))[:, 1] - M["s_learner"].predict_proba(
        X.assign(offered=0))[:, 1]
    k30 = 30
    learners = {"Random": curves["Uplift model (T-learner)"][2][-1] * 0.3,
                "Response model": curves["Response model"][2][k30],
                "S-learner (one model)": uplift_curve(s_up, treated, y)[2][k30],
                "T-learner (two models)": curves["Uplift model (T-learner)"][2][k30],
                "True uplift (synthetic)": curves["True uplift (known: synthetic)"][2][k30]}
    grp = pd.qcut(pd.Series(p1 - p0).rank(method="first", ascending=False), 10, labels=range(1, 11))
    f = pd.DataFrame({"g": grp, "u": p1 - p0, "t": treated, "y": y})
    deciles = pd.DataFrame({"predicted": f.groupby("g", observed=True)["u"].mean(),
                            "observed": f[f.t].groupby("g", observed=True)["y"].mean()
                            - f[~f.t].groupby("g", observed=True)["y"].mean()})
    seg = upsell_segment(p0, p1 - p0)
    seg_tab = pd.DataFrame({"segment": seg, "true": te["true_uplift"].to_numpy()}).groupby("segment")["true"] \
        .agg(["mean", "size"]).reindex(list(U_SEGMENTS))
    fit_log()["Upsell"] = (len(d), M["fit_secs"], "Synthetic parcel shippers (this repo)")
    return dict(M=M, d=d, tr=tr, te=te, curves=curves, seg_tab=seg_tab, n_test=len(te), learners=learners,
                deciles=deciles,
                ate=float(y[treated].mean() - y[~treated].mean()), true_ate=float(te["true_uplift"].mean()))


# ==========================================================================
# START HERE and VERSIONS
# ==========================================================================
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


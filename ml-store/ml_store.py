"""ML Store: a guided tour of applied machine learning with scikit-learn.

Four industry problems in one Streamlit file, each told in eight steps (data, explore,
features, model, evaluate, predict, act, deploy): one on real public data and three on realistic
synthetic data generated in this repo (company names are fictional). Each tab
frames a business question, fits a baseline and a stronger model, evaluates
them the way they would be used (time splits, next-month tests, a held-out
calibration period), explains what they learned, and re-scores live as you move the
controls. A walkthrough under every tab shows how it is built, with the
scikit-learn code.

Run with:  python ml_store.py
     (starts Streamlit from this folder, so .streamlit/config.toml applies the
      PathSense theme), or  cd here && streamlit run ml_store.py

The Trips data is downloaded on first use into ./data/raw (about 120 MB); the
synthetic datasets are committed in ./data/synthetic. Models are trained once and
saved to ./data/cache with joblib, so the second visit to a tab is instant.
Needs Python 3.12+ and scikit-learn 1.10+.

Sources: NYC TLC trip records. Synthetic: data/synthetic/*.parquet from
make_synthetic_data.py.
"""

from __future__ import annotations

import os
import platform
import re
import ssl
import sys
import time
import urllib.request
from pathlib import Path

if __name__ == "__main__":
    from streamlit import runtime

    if not runtime.exists():  # plain `python ml_store.py`: relaunch under Streamlit with the theme
        from streamlit.web import cli

        os.chdir(Path(__file__).resolve().parent)  # .streamlit/config.toml holds the theme
        sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
        sys.exit(cli.main())

import certifi
import duckdb

os.environ.setdefault("SSL_CERT_FILE", certifi.where())  # current CA roots for downloads

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn
import streamlit as st
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import (
    ColumnTransformer,
    TransformedTargetRegressor,
    make_column_selector,
    make_column_transformer,
)
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    mean_pinball_loss,
    mean_absolute_percentage_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    ShuffleSplit,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)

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
    bar = st.progress(0.0, text=f"Downloading {name}…")
    with urllib.request.urlopen(SOURCES[name], timeout=600, context=SSL_CTX) as r, open(f"{path}.part", "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                bar.progress(min(done / total, 1.0), text=f"Downloading {name}: {done / 1e6:.0f} of {total / 1e6:.0f} MB")
    os.replace(f"{path}.part", path)
    bar.empty()
    return path


def disk_cached(name: str, build):
    """Train once, save with joblib, load on later runs (the article's 'train offline, load at start')."""
    path = CACHE / f"{name}-sklearn-{SK_VERSION}.joblib"
    if path.exists():
        return joblib.load(path)
    t0 = time.perf_counter()
    obj = build()
    obj["fit_secs"] = time.perf_counter() - t0
    joblib.dump(obj, path, compress=3)
    return obj


# --------------------------------------------------------------------------
# DuckDB: chart aggregations run as SQL straight on the parquet files
# --------------------------------------------------------------------------
@st.cache_resource
def duck() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()  # in-memory; every query reads parquet directly, no copy into pandas first


def pq(name: str) -> str:
    """A parquet source for SQL: a committed synthetic file, or a downloaded raw file."""
    path = HERE / "data" / "synthetic" / f"{name}.parquet"
    return f"read_parquet('{(path if path.exists() else ensure(name)).as_posix()}')"


@st.cache_data(show_spinner=False)
def sql(query: str) -> pd.DataFrame:
    """Run an aggregation in DuckDB (one cursor per call, so Streamlit threads don't share state); cached by query."""
    t0 = time.perf_counter()
    out = duck().cursor().execute(query).df()
    out.attrs["ms"] = (time.perf_counter() - t0) * 1000
    out.attrs["rows"] = None
    return out


def duck_note(df: pd.DataFrame, source: str):
    st.markdown(f'<div class="duck">Aggregated by DuckDB from {source} in {df.attrs.get("ms", 0):.0f} ms '
                '(cached after the first run).</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Page setup and look
# --------------------------------------------------------------------------
st.set_page_config(page_title="ML Store", page_icon="🟧", layout="wide", initial_sidebar_state="collapsed")

# PathSense palette: a sage field, cream cards, olive ink and one traffic-cone orange accent.
# Orange marks actions, focus and "your pick"; every other saturated colour encodes data.
CONE = "#f54e00"          # marks and fills that carry no text
ACCENT = "#c73f00"        # orange that carries text (AA on white and sage)
BLUSH = "#fde4d6"
SAGE, CREAM, OAT, PAPER = "#edf5e9", "#fbfbf2", "#f2f2e2", "#ffffff"
INK, MOSS, GREY = "#2f3527", "#5b6350", "#6d7460"
OUTLINE, REED, SHADOW = "#3a4030", "#e2e4cc", "#cdd4bb"
MODEL = "#3a7bd5"         # the model being shown (data hue)
ALT = "#9a5cd6"           # a second model
GOOD, BAD = "#3fb44f", "#e8483c"
SEGMENT_COLORS = [MODEL, ALT, GOOD, "#f08a2c", "#2fb8c8", "#a8642c"]

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {{ font-family: Inter, "Segoe UI", system-ui, sans-serif; }}
.block-container {{ padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1500px; }}
:focus-visible {{ outline: 2.5px solid {CONE} !important; outline-offset: 2px; }}
.px {{ font-family: "Pixelify Sans", system-ui, sans-serif; }}

/* top bar: cream, olive outline, die-cut lift */
.brand {{ display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;
          background:{CREAM}; border:2px solid {OUTLINE}; border-radius:12px; box-shadow:4px 4px 0 {SHADOW};
          padding:.85rem 1.2rem; margin-bottom:1.1rem; }}
.brand-left {{ display:flex; align-items:center; gap:.85rem; }}
.brand-tile {{ width:40px; height:40px; background:{CONE}; border:2px solid {OUTLINE}; border-radius:9px;
          box-shadow:2px 2px 0 {OUTLINE}; display:flex; align-items:center; justify-content:center;
          font-family:"Pixelify Sans",sans-serif; font-weight:700; color:white; font-size:1.05rem; }}
.brand-word {{ font-family:"Pixelify Sans",sans-serif; font-weight:700; font-size:1.65rem; color:{INK};
          line-height:1; }}
.brand-sub {{ font-size:.86rem; color:{MOSS}; margin-top:.2rem; }}
.brand-right {{ display:flex; align-items:center; gap:.9rem; flex-wrap:wrap; }}
.brand-name {{ font-weight:700; color:{INK}; font-size:1rem; text-align:right; }}
.brand-role {{ font-size:.82rem; color:{GREY}; text-align:right; }}
.brand-links a {{ color:{INK} !important; text-decoration:none !important; background:{PAPER};
          border:2px solid {OUTLINE}; border-radius:9px; box-shadow:0 3px 0 {OUTLINE}; padding:.3rem .8rem;
          margin-left:.4rem; font-size:.86rem; font-weight:600; display:inline-block; }}
.brand-links a:hover {{ background:{OAT}; }}
.brand-links a:active {{ transform:translateY(2px); box-shadow:0 1px 0 {OUTLINE}; }}
.badge {{ display:inline-flex; align-items:center; gap:.45rem; background:{BLUSH}; color:{ACCENT};
          font-size:11.5px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; border-radius:999px;
          padding:5px 12px; }}
.badge::before {{ content:""; width:7px; height:7px; border-radius:50%; background:{CONE};
          animation:pulse 1.8s ease-in-out infinite; }}
@keyframes pulse {{ 50% {{ opacity:.35; }} }}
@media (prefers-reduced-motion: reduce) {{ .badge::before {{ animation:none; }} }}
.position {{ font-size:1.02rem; color:{MOSS}; max-width:640px; margin:.55rem 0 .2rem 0; line-height:1.55; }}

/* page nav: a bordered track, the current page filled olive ink */
.stTabs [role="tablist"] {{ display:flex; gap:4px; border:2px solid {OUTLINE}; background:{CREAM};
          border-radius:12px; padding:4px; box-shadow:4px 4px 0 {SHADOW}; }}
.stTabs [role="tab"] {{ flex:1 1 0; display:flex; align-items:center; justify-content:center; height:46px;
          margin:0; padding:0; border-radius:8px; }}
.stTabs [role="tab"] p {{ font-size:1rem; font-weight:600; color:{MOSS}; }}
.stTabs [role="tab"]:hover {{ background:{REED}; }}
.stTabs [role="tab"][aria-selected="true"] {{ background:{INK}; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color:white; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}

/* cards: cream, 2px olive outline, solid offset shadow (no blur) */
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {{ background:{CREAM};
          border:2px solid {OUTLINE} !important; border-radius:12px; box-shadow:4px 4px 0 {SHADOW}; }}
/* step control: paper track, olive outline, active option filled orange (strong) */
[data-testid="stButtonGroup"] {{ background:{PAPER}; border:2px solid {OUTLINE}; border-radius:9px; padding:3px; }}
[data-testid="stButtonGroup"] button {{ border:none !important; border-radius:6px !important; font-weight:600;
          color:{MOSS}; background:transparent; box-shadow:none !important; }}
[data-testid="stButtonGroup"] button:hover {{ background:{REED}; color:{INK}; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{ background:{ACCENT} !important; color:white !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] p {{ color:white !important; }}

/* stat tiles: paper white, pale-reed border, pixel numbers */
.kpi {{ border:2px solid {REED}; border-radius:10px; padding:.7rem .9rem; background:{PAPER}; height:100%; }}
.kpi-label {{ font-size:12.5px; font-weight:600; color:{GREY}; }}
.kpi-value {{ font-family:"Pixelify Sans",system-ui,sans-serif; font-size:26px; font-weight:600; color:{INK};
          letter-spacing:.02em; line-height:1.3; }}
.kpi-sub {{ font-size:12.5px; color:{GREY}; }}
.card-title {{ font-size:15px; font-weight:650; color:{INK}; margin-bottom:.1rem; }}
.card-cap {{ font-size:12.8px; color:{GREY}; margin-bottom:.45rem; }}
.eyebrow {{ font-size:11.5px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:{ACCENT}; }}
.story-q {{ font-size:19px; font-weight:700; color:{INK}; line-height:1.3; margin:.3rem 0 .35rem 0; }}
.story-why {{ font-size:14px; color:{MOSS}; margin-bottom:.5rem; max-width:640px; }}
.story-data {{ font-size:13px; color:{GREY}; margin-bottom:.6rem; max-width:640px; }}
.chip {{ display:inline-block; border:2px solid {REED}; background:{PAPER}; border-radius:999px;
        padding:.12rem .62rem; margin:0 .3rem .38rem 0; font-size:13px; text-decoration:none !important; }}
.chip code {{ background:none; color:{GREY}; padding:0; font-size:12.5px; font-weight:600; }}
.chip:hover {{ border-color:{OUTLINE}; }}
.chip:hover code {{ color:{INK}; }}
.task {{ display:inline-block; font-size:12px; font-weight:600; color:{INK}; background:{CREAM};
        border:2px solid {OUTLINE}; border-radius:7px; padding:0 .45rem; margin-left:.5rem; vertical-align:middle;
        letter-spacing:0; text-transform:none; }}
.try li {{ margin-bottom:.35rem; font-size:13.5px; color:{MOSS}; }}
.step {{ display:flex; gap:.75rem; margin-bottom:.8rem; }}
.step-n {{ flex:0 0 1.75rem; height:1.75rem; border-radius:7px; background:{CONE}; border:2px solid {OUTLINE};
          color:white; font-family:"Pixelify Sans",sans-serif; font-weight:700; display:flex; align-items:center;
          justify-content:center; font-size:.92rem; }}
.step b {{ color:{INK}; }}
.step span {{ color:{MOSS}; font-size:13.5px; }}
.hero {{ font-family:"Pixelify Sans",system-ui,sans-serif; font-size:34px; font-weight:700; color:{INK};
        line-height:1.2; margin-top:.3rem; }}
.hero-sub {{ font-size:17px; color:{MOSS}; max-width:640px; line-height:1.6; margin:.5rem 0 .9rem 0; }}
.step-blurb {{ color:{MOSS}; font-size:14px; margin:.25rem 0 .8rem .2rem; }}
.synth {{ background:{BLUSH}; color:{INK}; border-radius:9px; padding:.55rem .9rem; margin-bottom:.8rem;
          font-size:13.5px; }}
.synth b {{ color:{ACCENT}; }}
.practice {{ font-size:13px; color:{MOSS}; background:{OAT}; border-radius:9px; padding:.45rem .7rem;
          margin:.15rem 0 .6rem 0; max-width:640px; }}
.valbox {{ border:2px solid {OUTLINE}; border-radius:9px; text-align:center; font-size:1.25rem;
          font-family:"Pixelify Sans",sans-serif; font-weight:600; padding:.25rem 0; margin-top:1.55rem;
          background:{PAPER}; }}
.card-row {{ display:flex; gap:.8rem; padding:.42rem 0; border-bottom:2px solid {REED}; font-size:13.5px; }}
.card-row:last-child {{ border-bottom:none; }}
.card-row b {{ flex:0 0 6.5rem; color:{INK}; }}
.card-row span {{ color:{MOSS}; }}
.duck {{ font-size:12px; color:{GREY}; margin-top:-.2rem; }}
code {{ color:{INK}; }}

/* buttons: tactile keys */
.stButton button {{ background:{PAPER}; color:{INK}; border:2px solid {OUTLINE}; border-radius:9px;
          box-shadow:0 3px 0 {OUTLINE}; font-weight:600; transition:transform .05s; }}
.stButton button:hover {{ background:{OAT}; color:{INK}; border-color:{OUTLINE}; }}
.stButton button:active {{ transform:translateY(2px); box-shadow:0 1px 0 {OUTLINE}; }}
</style>
""",
    unsafe_allow_html=True,
)

PLOT_CFG = {"displayModeBar": False}
DOCS = "https://scikit-learn.org/stable/modules/generated/{}.html"


@st.cache_resource
def fit_log() -> dict:
    """Rows, fit times and data notes for every model loaded in this server process."""
    return {}


# --------------------------------------------------------------------------
# Small UI helpers
# --------------------------------------------------------------------------
def kpis(items):
    cols = st.columns(len(items))
    for col, (label, value, sub) in zip(cols, items):
        col.markdown(
            f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>',
            unsafe_allow_html=True,
        )


def card_head(title, caption=""):
    st.markdown(f'<div class="card-title">{title}</div><div class="card-cap">{caption}</div>',
                unsafe_allow_html=True)


def slider_box(label, lo, hi, value, key, step=1):
    """value=None takes the value already in session state."""
    c1, c2 = st.columns([7, 1])
    with c1:
        v = st.slider(label, lo, hi, value, step=step, key=key)
    c2.markdown(f'<div class="valbox">{v}</div>', unsafe_allow_html=True)
    return v


def style(fig, xtitle="", ytitle="", height=430, legend=True):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=INK),
        xaxis_title=xtitle,
        yaxis_title=ytitle,
        showlegend=legend,
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
        hoverlabel=dict(bgcolor="white", bordercolor=OUTLINE, font=dict(color=INK)),
    )
    fig.update_xaxes(gridcolor=REED, zeroline=False, linecolor=OUTLINE)
    fig.update_yaxes(gridcolor=REED, zeroline=False)
    return fig


def marker(x, y, name, size=13):
    return go.Scatter(x=[x], y=[y], mode="markers", name=name,
                      marker=dict(color=CONE, size=size, symbol="square", line=dict(color=OUTLINE, width=2)))


def plot(fig):
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000


def pipeline_diagram(est):
    """scikit-learn's interactive estimator diagram. st.html drops <style>, so its CSS goes in via markdown."""
    html = est._repr_html_()
    css = "".join(re.findall(r"<style>(.*?)</style>", html, flags=re.S))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    st.html(re.sub(r"<style>.*?</style>|<script.*?</script>", "", html, flags=re.S))


def chips(tools):
    st.markdown("".join(f'<a class="chip" href="{DOCS.format(p)}" target="_blank"><code>{label}</code></a>'
                        for p, label in tools), unsafe_allow_html=True)


# ==========================================================================
# Walkthrough content: one entry per use case
# ==========================================================================
def T(path, label=None):
    return path, label or path.rsplit(".", 1)[1]


USE_CASES = {
    "Forecasting": dict(
        industry="Travel",
        task="Time-series forecasting",
        question="Forecast TravelBooker's bookings four weeks ahead, with a range",
        why="Marketing budgets, contact-centre rosters and monthly targets are set weeks in advance. A forecast "
            "that quietly uses yesterday's bookings looks accurate in a notebook and fails in planning, and a "
            "single number hides the risk of a big day.",
        data="Four years of daily flight bookings at TravelBooker, a fictional Australian online travel agent: "
             "growth, a January planning peak, public and school holidays, planned sales (Boxing Day, Black "
             "Friday, mid-year, flash sales), a planned marketing budget by channel and a competitor price index.",
        synthetic="TravelBooker is a fictional online travel agent. Bookings are generated by "
                  "make_synthetic_data.py; they are not any company's data.",
        practice="Redesigned the 12-month booking forecast as Head of Data & Analytics at Webjet: domestic, "
                 "Trans-Tasman and international sub-models, adopted for FY27 budget planning at 2% MAPE.",
        tools=[T("sklearn.ensemble.HistGradientBoostingRegressor", "HistGradientBoostingRegressor(loss='poisson')"),
               T("sklearn.model_selection.TimeSeriesSplit"), T("sklearn.preprocessing.SplineTransformer"),
               T("sklearn.compose.TransformedTargetRegressor"), T("sklearn.linear_model.RidgeCV"),
               T("sklearn.model_selection.cross_validate"), T("sklearn.model_selection.RandomizedSearchCV"),
               T("sklearn.dummy.DummyRegressor"), T("sklearn.preprocessing.FunctionTransformer"),
               T("sklearn.metrics.mean_absolute_percentage_error")],
        try_this=[
            "On <b>Predict</b>, keep the 1 December forecast: Christmas dips and the Boxing Day sale spikes, and "
            "the models see it coming because sales are planned.",
            "Add a <b>flash sale</b> or raise <b>marketing</b> by 30% and watch the four-week total move.",
            "On <b>Act</b>, roster to the median with no buffer, then to P90: short-staffed days against spare "
            "agent-days.",
        ],
        steps=[
            ("Frame it", "On a Monday, forecast each of the next 28 days and give an 80% range. Error is MAPE, and "
                         "every feature must be known on that Monday."),
            ("Make it learnable", "The target is bookings ÷ the median of days 28 to 55 earlier. Ratios stay in a "
                                  "narrow range, so trees never extrapolate growth; last year's same day enters as a "
                                  "ratio to its own level. Yesterday's bookings and competitor prices are left out."),
            ("Two models", "<code>RidgeCV</code> on periodic <code>SplineTransformer</code> seasonality with a log "
                           "target (<code>TransformedTargetRegressor</code>), and "
                           "<code>HistGradientBoostingRegressor(loss='poisson')</code>, backtested with "
                           "<code>TimeSeriesSplit</code> and <code>cross_validate</code>."),
            ("Calibrate the band", "Quantile models at 0.1 and 0.9, then split conformal prediction: the last full "
                                   "year of training is held out, so every season is in it, and the band is "
                                   "widened by how far those days fell outside it."),
            ("Act", "Turn bookings into contact-centre agent hours, and compare rostering to the median plus a buffer "
                    "with rostering to P90."),
        ],
        code='''\
y = df.bookings / df.level_28            # ratio to a level known 28 days ahead
spline = SplineTransformer(knots=np.linspace(0, 367, 13).reshape(-1, 1), extrapolation="periodic")
ridge = TransformedTargetRegressor(
    make_pipeline(make_column_transformer((spline, ["doy"]),
                                          (OneHotEncoder(), ["dow", "sale"]), ...),
                  RidgeCV(alphas=np.logspace(-3, 2, 12))),
    func=np.log, inverse_func=np.exp)
boost = HistGradientBoostingRegressor(loss="poisson", categorical_features="from_dtype")
cross_validate(boost, X_train, y_train, cv=TimeSeriesSplit(n_splits=6, test_size=56),
               scoring="neg_mean_absolute_percentage_error")

# split conformal: widen the quantile band using weeks the models never saw
score = np.maximum(q10.predict(X_cal) - y_cal, y_cal - q90.predict(X_cal))
qhat = np.quantile(score, 0.8)
p10, p90 = (q10.predict(X) - qhat) * level, (q90.predict(X) + qhat) * level''',
    ),
    "Trips": dict(
        industry="Transportation",
        task="Regression with high-cardinality categories",
        question="Quote a New York taxi ride time before pickup",
        why="A ride-hailing quote is made before the trip, from the route and the clock alone. With 260 zones "
            "there are tens of thousands of routes, most with few trips: the classic case for target encoding.",
        data="NYC TLC yellow-taxi trip records: 800,000 January 2025 trips to train, 300,000 February trips to "
             "test, with the official taxi-zone lookup.",
        tools=[T("sklearn.preprocessing.TargetEncoder"), T("sklearn.compose.ColumnTransformer"),
               T("sklearn.ensemble.HistGradientBoostingRegressor", "HistGradientBoostingRegressor(loss='quantile')"),
               T("sklearn.model_selection.KFold"), T("sklearn.model_selection.learning_curve"),
               T("sklearn.model_selection.ShuffleSplit"), T("sklearn.dummy.DummyRegressor"),
               T("sklearn.linear_model.RidgeCV"), T("sklearn.metrics.mean_pinball_loss"),
               T("sklearn.metrics.mean_absolute_error")],
        try_this=[
            "Keep <b>Midtown Center → JFK Airport</b> and compare 4 a.m. with 4 p.m.: rush hour almost doubles "
            "the ride.",
            "Pick a rare route (two outer-borough zones): the January median has little data, the encoder borrows "
            "strength from each zone.",
            "Switch the day to Sunday and watch the afternoon peak flatten.",
        ],
        steps=[
            ("Frame it", "Predict minutes from pickup zone, dropoff zone, hour and weekday. Distance is left out "
                         "on purpose: at quote time it is not known exactly."),
            ("Encode the route", "<code>TargetEncoder(target_type='continuous')</code> replaces each zone and "
                                 "each zone pair with a shrunk mean duration, using internal "
                                 "<code>KFold</code> cross-fitting so a row never sees its own target."),
            ("Baseline", "January's median duration for the same zone pair, the obvious lookup table."),
            ("Range, not just a number", "Three <code>HistGradientBoostingRegressor(loss='quantile')</code> "
                                         "pipelines at 0.1, 0.5 and 0.9 give the quote and an 80% band."),
            ("Test on the next month", "Train on January, test on February, exactly how a model would be "
                                       "retrained and deployed."),
        ],
        code='''\
encode = ColumnTransformer(
    [("route", TargetEncoder(target_type="continuous",
                             cv=KFold(5, shuffle=True)), ["pu", "do", "pair"])],
    remainder="passthrough",                     # hour, weekday
)
models = {q: make_pipeline(encode, HistGradientBoostingRegressor(
                 loss="quantile", quantile=q, max_iter=300)).fit(X_jan, minutes_jan)
          for q in (0.1, 0.5, 0.9)}

baseline = X_feb.pair.map(jan.groupby("pair").minutes.median())
mean_absolute_error(minutes_feb, models[0.5].predict(X_feb))''',
    ),
    "Lifetime value": dict(
        industry="Health insurance",
        task="Customer lifetime value",
        question="Know what each member is worth, and who is about to leave",
        why="A health fund earns its margin over years. Retention budgets go furthest on members who are both "
            "valuable and at risk, and under community rating the most valuable members are rarely the oldest or "
            "the most covered.",
        data="60,000 synthetic private health insurance policies at 30 June 2025, generated in this repo to follow "
             "the Australian market: hospital tiers, extras, excess, Lifetime Health Cover loading, the "
             "income-tested rebate, about 8% of members lapsing a year and claims of about 80% of premium. No real "
             "member's data.",
        tools=[T("sklearn.ensemble.HistGradientBoostingRegressor", "HistGradientBoostingRegressor(loss='quantile')"),
               T("sklearn.ensemble.HistGradientBoostingClassifier"), T("sklearn.inspection.permutation_importance"),
               T("sklearn.linear_model.LogisticRegression"), T("sklearn.preprocessing.OneHotEncoder"),
               T("sklearn.impute.SimpleImputer"), T("sklearn.compose.make_column_selector"),
               T("sklearn.model_selection.RandomizedSearchCV"), T("sklearn.model_selection.StratifiedKFold"),
               T("sklearn.dummy.DummyClassifier"), T("sklearn.feature_selection.mutual_info_classif"),
               T("sklearn.calibration.calibration_curve"), T("sklearn.metrics.brier_score_loss"),
               T("sklearn.metrics.r2_score")],
        try_this=[
            "Drag <b>age</b> from 35 to 75 on a Gold couple: same premium, but three-year value falls below zero "
            "as expected claims rise. That is community rating.",
            "Set <b>joined through</b> to Comparison site and the <b>price increase</b> to 6%: lapse risk "
            "climbs and the member moves right on the grid.",
            "Add one <b>complaint</b> to a valuable member: they move into the Protect corner.",
        ],
        steps=[
            ("Frame it", "Two outcomes measured after the 30 June 2025 snapshot: did the member lapse within 12 "
                         "months, and what was their margin over three years (premium less claims and expenses, "
                         "discounted at 7% a year). No feature is measured after the snapshot."),
            ("Raw categories", "<code>HistGradientBoostingClassifier</code> and <code>Regressor</code> with "
                               "<code>categorical_features='from_dtype'</code> take cover tier, channel and state "
                               "as pandas categories, with no encoding step."),
            ("Baselines", "Lapse: <code>LogisticRegression</code> on <code>OneHotEncoder</code> categories, with "
                          "<code>SimpleImputer</code> for members who skipped the NPS survey. Value: finance's rule "
                          "of thumb, premium × 36 months × the portfolio margin."),
            ("A range for value", "Quantile models at 0.1 and 0.9 around the mean model. One hospital stay can "
                                  "wipe out years of margin, so a single number misleads."),
            ("Explain and act", "<code>permutation_importance</code> on held-out members shows what drives each "
                                "model; the value-risk grid turns two scores into four actions."),
        ],
        code='''\
lapse = HistGradientBoostingClassifier(categorical_features="from_dtype")
lapse.fit(X_train, lapsed_train)

baseline = make_pipeline(
    make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_include="category")),
        (make_pipeline(SimpleImputer(), StandardScaler()), make_column_selector(dtype_exclude="category"))),
    LogisticRegression(max_iter=3000)).fit(X_train, lapsed_train)

value = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                          categorical_features="from_dtype").fit(X_train, clv_train)
         for q in (0.1, 0.9)}
value["mean"] = HistGradientBoostingRegressor(categorical_features="from_dtype").fit(X_train, clv_train)

permutation_importance(value["mean"], X_test, clv_test, scoring="r2", n_repeats=5)''',
    ),
    "Upsell": dict(
        industry="Logistics",
        task="Uplift modelling",
        question="Call the shippers a sales call will actually change",
        why="Ranking accounts by who is likely to buy spends calls on customers who would have signed anyway, and "
            "some customers react badly to a sales call. Uplift modelling ranks by the change the call makes.",
        data="50,000 synthetic small-business accounts of a national parcel carrier, generated in this repo. In "
             "Q4 2025 half of them, chosen at random, were called and offered a contract with an Express bundle; "
             "the outcome is whether they signed within 90 days. Being synthetic, every account's true uplift is "
             "known.",
        tools=[T("sklearn.ensemble.HistGradientBoostingClassifier"), T("sklearn.base.clone"),
               T("sklearn.model_selection.train_test_split"), T("sklearn.model_selection.StratifiedKFold"),
               T("sklearn.model_selection.cross_validate")],
        try_this=[
            "Slide <b>parcels per month</b> from 10 to 500: the call matters most between about 50 and 150, big "
            "enough to care about price, small enough to have no contract yet.",
            "Raise <b>support tickets</b> to 4: the uplift turns negative, a sleeping dog best left alone.",
            "Raise the <b>cost per call</b>: the best campaign shrinks, and the response-model list loses money "
            "long before the uplift list does.",
        ],
        steps=[
            ("Frame it", "Not who will sign, but who will sign because we called. That is the difference between "
                         "two outcomes, and only one of them is ever seen for each account."),
            ("Use the experiment", "The call was randomised, so called and not-called accounts are comparable. "
                                   "Without randomisation, uplift cannot be estimated honestly."),
            ("Two models (T-learner)", "One <code>HistGradientBoostingClassifier</code> on called accounts and a "
                                       "<code>clone</code> on the rest. Uplift is the difference of their "
                                       "probabilities."),
            ("The usual approach", "A response model ranks by the chance of signing when called. It is exactly the "
                                   "first of those two models, and it finds the sure things, not the "
                                   "persuadables."),
            ("Evaluate as a campaign", "Uplift curves on held-out accounts: extra signings when the top x% are "
                                       "called, measured from the randomised split, then turned into profit with "
                                       "a margin per contract and a cost per call."),
        ],
        code='''\
params = dict(categorical_features="from_dtype", max_leaf_nodes=15,
              min_samples_leaf=100, learning_rate=0.05, max_iter=300)
called = HistGradientBoostingClassifier(**params).fit(X_tr[t_tr], y_tr[t_tr])
not_called = clone(called).fit(X_tr[~t_tr], y_tr[~t_tr])

uplift = called.predict_proba(X_te)[:, 1] - not_called.predict_proba(X_te)[:, 1]
response = called.predict_proba(X_te)[:, 1]          # the usual propensity list

# extra signings if the top k accounts by score were called (randomised test set)
o = np.argsort(-uplift)
rate_called = np.cumsum(y_te[o] & t_te[o]) / np.cumsum(t_te[o])
rate_not = np.cumsum(y_te[o] & ~t_te[o]) / np.cumsum(~t_te[o])
extra = (rate_called - rate_not) * np.arange(1, len(o) + 1)''',
    ),

}


for _name, _practice in {
    "Lifetime value": "Built Webjet's Customer 360: 4 million customers, 200+ indicators including lifecycle, RFM and "
                      "value metrics. Earlier, CLTV models across 1M+ customers at PTSB.",
    "Upsell": "Built upsell and churn propensity models at Sky Ireland, with a 20–30% sales lift in campaign periods.",
}.items():
    USE_CASES[_name]["practice"] = _practice
USE_CASES["Lifetime value"]["synthetic"] = ("Members are generated by make_synthetic_data.py to follow the Australian "
                                            "private health market. No real member's data.")
USE_CASES["Upsell"]["synthetic"] = ("The parcel carrier, its accounts and the campaign are generated by "
                                    "make_synthetic_data.py. No real customer's data.")


def story(name):
    meta = USE_CASES[name]
    if meta.get("synthetic"):
        st.markdown(f'<div class="synth"><b>Synthetic data.</b> {meta["synthetic"]}</div>', unsafe_allow_html=True)
    with st.container(border=True):
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown(
                f'<div class="eyebrow">{meta["industry"]}<span class="task">{meta["task"]}</span></div>'
                f'<div class="story-q">{meta["question"]}</div><div class="story-why">{meta["why"]}</div>'
                f'<div class="story-data"><b>Data.</b> {meta["data"]}</div>'
                + (f'<div class="practice"><b>From practice.</b> {meta["practice"]}</div>' if meta.get("practice")
                   else ""), unsafe_allow_html=True)
            chips(meta["tools"])
        with right:
            items = "".join(f"<li>{t}</li>" for t in meta["try_this"])
            st.markdown(f'<div class="card-title">Try this</div><ul class="try">{items}</ul>',
                        unsafe_allow_html=True)


def walkthrough(name, note=""):
    meta = USE_CASES[name]
    with st.container(border=True):
        card_head("How it's built", "The design in five steps, with the core scikit-learn code.")
        left, right = st.columns([1, 1], gap="large")
        with left:
            for i, (title, body) in enumerate(meta["steps"], 1):
                st.markdown(f'<div class="step"><div class="step-n">{i}</div><div><b>{title}</b><br>'
                            f'<span>{body}</span></div></div>', unsafe_allow_html=True)
        with right:
            st.markdown("**The scikit-learn code**")
            st.code(meta["code"], language="python")
        if note:
            st.caption(note)


# ==========================================================================
# FORECASTING: TravelBooker (synthetic) daily bookings, 28 days ahead, with a calibrated band
# ==========================================================================
F_H = 28
F_TEST = pd.Timestamp("2025-09-01")
F_CAL_WEEKS = 52  # a full year held out to calibrate the band (split conformal), so every season is in it
F_PLAN = ["search_spend_k", "social_spend_k", "tv_spend_k", "tv_adstock"]
F_FEATS = ["dow", "doy", "month", "public_holiday", "school_holidays", "sale", *F_PLAN, "ly_ratio"]
CONTACT_RATE, HANDLE_MIN = 0.3, 8  # contacts per booking (changes, refunds, questions), minutes per contact
HGB_F, RIDGE_F, NAIVE_F = "Gradient boosting (Poisson)", "Ridge on splines", "Last year, growth-adjusted"
DUMMY_F = "Median ratio (DummyRegressor)"


@st.cache_data(show_spinner="Building TravelBooker features…")
def forecast_frame() -> pd.DataFrame:
    d = load_synthetic("travelbooker_daily").copy()
    d["dow"], d["doy"], d["month"] = d["date"].dt.day_of_week, d["date"].dt.day_of_year, d["date"].dt.month
    d["tv_adstock"] = d["tv_spend_k"].ewm(halflife=6).mean()  # planned TV, with carry-over
    b = d["bookings"].astype(float)
    d["level_28"] = b.shift(28).rolling(28).median()  # the level known on the forecast date, robust to sale spikes
    d["ly_ratio"] = b.shift(364) / b.shift(392).rolling(28).median()  # same day last year, against its level
    d["last_year"] = b.shift(364) * b.shift(28).rolling(28).mean() / b.shift(392).rolling(28).mean()
    return d.dropna(subset=["last_year", "ly_ratio"]).reset_index(drop=True)


def _ridge_forecaster():
    pre = make_column_transformer(
        (SplineTransformer(knots=np.linspace(0, 367, 13).reshape(-1, 1), extrapolation="periodic"), ["doy"]),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["dow", "sale"]),
        ("passthrough", ["public_holiday", "school_holidays"]),
        (make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()),
         [*F_PLAN, "ly_ratio"]))
    return TransformedTargetRegressor(make_pipeline(pre, RidgeCV(alphas=np.logspace(-3, 2, 12))),
                                      func=np.log, inverse_func=np.exp)


def fc_predict(M, X, level):
    """Bookings and the calibrated P10–P90 band: every model predicts bookings ÷ level."""
    out = {k: m.predict(X) * level for k, m in M["models"].items()}
    out["P10"] = (M["quant"][0.1].predict(X) - M["qhat"]) * level
    out["P90"] = (M["quant"][0.9].predict(X) + M["qhat"]) * level
    return out


@st.cache_resource(show_spinner="Backtesting and training the TravelBooker forecasters…")
def fit_forecast():
    d = forecast_frame()
    tr, te = d[d["date"] < F_TEST], d[d["date"] >= F_TEST].reset_index(drop=True)

    def build():
        r = tr["bookings"] / tr["level_28"]
        tss = TimeSeriesSplit(n_splits=6, test_size=F_H * 2)
        mape_cv = "neg_mean_absolute_percentage_error"  # MAPE of the ratio equals MAPE of bookings
        search = RandomizedSearchCV(
            HistGradientBoostingRegressor(loss="poisson", max_iter=300, categorical_features="from_dtype",
                                          random_state=0),
            {"learning_rate": [0.03, 0.05, 0.1], "max_leaf_nodes": [7, 15, 31], "min_samples_leaf": [5, 10, 20, 40],
             "l2_regularization": [0.0, 0.1, 1.0]},
            n_iter=12, cv=tss, scoring=mape_cv, random_state=0).fit(tr[F_FEATS], r)
        models = {HGB_F: search.best_estimator_, RIDGE_F: _ridge_forecaster().fit(tr[F_FEATS], r)}
        cv = {HGB_F: -np.array([search.cv_results_[f"split{i}_test_score"][search.best_index_] for i in range(6)]),
              RIDGE_F: -cross_validate(_ridge_forecaster(), tr[F_FEATS], r, cv=tss, scoring=mape_cv)["test_score"],
              DUMMY_F: -cross_validate(DummyRegressor(strategy="median"), tr[F_FEATS], r, cv=tss,
                                       scoring=mape_cv)["test_score"]}
        cut = F_TEST - pd.Timedelta(weeks=F_CAL_WEEKS)
        fit, cal = tr["date"] < cut, tr["date"] >= cut
        quant = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
                                                  min_samples_leaf=10, categorical_features="from_dtype",
                                                  random_state=0).fit(tr.loc[fit, F_FEATS], r[fit]) for q in (0.1, 0.9)}
        rc = r[cal].to_numpy()
        score = np.maximum(quant[0.1].predict(tr.loc[cal, F_FEATS]) - rc, rc - quant[0.9].predict(tr.loc[cal, F_FEATS]))
        qhat = float(np.quantile(score, min(0.8 * (1 + 1 / len(score)), 1)))
        return dict(models=models, quant=quant, qhat=qhat, cv=cv,
                    search=search_table(search.cv_results_, sign=-1, fmt="{:.1%}"),
                    n_configs=len(search.cv_results_["params"]))

    M = disk_cached("forecasting", build)
    pred = fc_predict(M, te[F_FEATS], te["level_28"].to_numpy())
    pred[NAIVE_F] = te["last_year"].to_numpy()
    y = te["bookings"].to_numpy()
    raw = [M["quant"][q].predict(te[F_FEATS]) * te["level_28"].to_numpy() for q in (0.1, 0.9)]
    fit_log()["Forecasting"] = (len(d), M["fit_secs"], "Synthetic TravelBooker bookings (this repo)")
    return dict(M=M, d=d, tr=tr, te=te, pred=pred,
                mape={k: mean_absolute_percentage_error(y, pred[k]) for k in (HGB_F, RIDGE_F, NAIVE_F)},
                coverage=float(np.mean((y >= pred["P10"]) & (y <= pred["P90"]))),
                coverage_raw=float(np.mean((y >= raw[0]) & (y <= raw[1]))),
                origins=[o for o in te["date"] if o.day_of_week == 0 and o + pd.Timedelta(days=F_H - 1)
                         <= te["date"].max()])


def tab_forecast():
    story("Forecasting")
    D = fit_forecast()
    d, te, M = D["d"], D["te"], D["M"]
    keep(dict(fc_origin=min(D["origins"], key=lambda o: abs(o - pd.Timestamp("2025-12-01"))), fc_spend=0,
              fc_flash=False, fc_buffer=5, fc_rule="Median forecast + buffer"))
    step = stepper("fc_step", {
        "Data": "Four years of daily bookings with the calendar, planned sales and the planned marketing budget.",
        "Explore": "Growth, a January planning peak, a weekly rhythm and sale spikes: what any forecast must carry.",
        "Features": "Only what is known 28 days ahead, turned into columns a model can learn from: ratios, "
                    "adstock and periodic splines.",
        "Model": "Candidates on the same time-series folds, a dummy floor, and a randomised hyperparameter search.",
        "Evaluate": "The test period the models never saw: error against last year, band coverage, residuals.",
        "Predict": "Pick a forecast date and change the plan: more marketing, or an extra flash sale.",
        "Act": "Turn the forecast into a contact-centre roster: plan to the median plus a buffer, or to P90.",
        "Deploy": "Ship the tuned model: artefact, latency, model card, input contract and a drift monitor.",
    })

    if step == "Data":
        kpis([("Days", f"{len(d):,}", f"{d['date'].min():%b %Y} to {d['date'].max():%b %Y}"),
              ("Bookings a day", f"{d['bookings'].mean():,.0f}", f"peak {d['bookings'].max():,}"),
              ("Sale days", f"{(d['sale'] != 'None').mean():.0%}", "Boxing Day, Black Friday, mid-year, flash"),
              ("Test period", f"{F_TEST:%d %b} to {te['date'].max():%d %b %Y}", f"{len(te)} days held back")])
        with st.container(border=True):
            card_head("A sample of the data", "One row a day. Competitor prices are recorded after the fact, so "
                                              "they are in the data but not in the models.")
            cols = ["date", "bookings", "public_holiday", "school_holidays", "sale", "search_spend_k",
                    "social_spend_k", "tv_spend_k", "competitor_price_index"]
            st.dataframe(d[cols].sample(8, random_state=3).sort_values("date"), hide_index=True, width="stretch")

    elif step == "Explore":
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Weekly bookings", "Steady growth, a January peak every year and the Boxing Day sale. The "
                                         "dashed line starts the test period.")
            w = sql(f"SELECT date_trunc('week', date) AS week, sum(bookings) AS bookings FROM {pq('travelbooker_daily')} "
                    "GROUP BY ALL ORDER BY week")
            fig = go.Figure(go.Scatter(x=w["week"], y=w["bookings"], line=dict(color=MODEL, width=2.5), name="Weekly"))
            fig.add_vline(x=F_TEST, line_dash="dash", line_color="#9aa08c")
            plot(style(fig, "", "Bookings a week", 380, legend=False))
            duck_note(w, "four years of daily bookings")
        with right, st.container(border=True):
            card_head("Average day by sale type", "Sales are planned months ahead, so the model may use them.")
            g = sql(f"SELECT sale, avg(bookings) AS b, count(*) AS days FROM {pq('travelbooker_daily')} "
                    "GROUP BY ALL ORDER BY b")
            fig = go.Figure(go.Bar(x=g["b"], y=g["sale"], orientation="h", marker_color=MODEL,
                                   text=[f"{v:,.0f}" for v in g["b"]], textposition="outside",
                                   customdata=g["days"], hovertemplate="%{y}: %{x:,.0f} a day over %{customdata} days"
                                                                       "<extra></extra>"))
            plot(style(fig, "Bookings a day", "", 380, legend=False))
            duck_note(g, "four years of daily bookings")

    elif step == "Features":
        left, right = st.columns([2, 3])
        with left, st.container(border=True):
            card_head("Known 28 days ahead?", "The rule that keeps a forecast honest.")
            st.dataframe(pd.DataFrame([
                ("Calendar, public and school holidays", "Yes", "Used"),
                ("Planned sales and marketing budget", "Yes, it is the plan", "Used"),
                ("Bookings 28+ days earlier, last year", "Yes", "Used"),
                ("Yesterday's bookings (lag 1)", "No, only for day 1", "Left out"),
                ("Competitor price index", "No, seen afterwards", "Left out"),
            ], columns=["Feature", "Known on the forecast date?", ""]), hide_index=True, width="stretch")
            st.markdown(
                "- **Target:** bookings ÷ the median of days 28 to 55 earlier. Ratios stay in a narrow range, so "
                "trees never have to extrapolate growth.\n"
                f"- **Three periods:** train to {F_TEST - pd.Timedelta(weeks=F_CAL_WEEKS):%d %b %Y}, "
                f"{F_CAL_WEEKS} weeks to calibrate the band, test from {F_TEST:%d %b %Y}.")
        with right, st.container(border=True):
            card_head("Engineered features", "Every column the models see, how it is made, and the tool that makes "
                                             "it. Pandas builds the time features; scikit-learn transforms them "
                                             "inside the pipeline.")
            st.dataframe(pd.DataFrame([
                ("dow, doy, month", "Calendar of the target day", "pandas .dt"),
                ("doy → 12 seasonal curves", "Periodic B-splines of day of year, so 31 Dec joins 1 Jan",
                 "SplineTransformer(extrapolation='periodic')"),
                ("tv_adstock", "Planned TV spend with carry-over (half-life 6 days)", "pandas ewm"),
                ("level_28", "Median bookings of days 28 to 55 earlier: the target's denominator", "pandas rolling"),
                ("ly_ratio", "Same day last year ÷ its own level", "pandas shift + rolling"),
                ("sale, dow", "One-hot for ridge; native categories for boosting",
                 "OneHotEncoder / categorical_features"),
                ("search, social, TV spend", "log1p, then standardised", "FunctionTransformer + StandardScaler"),
                ("target", "Bookings ÷ level_28; log scale for ridge", "TransformedTargetRegressor"),
            ], columns=["Feature", "How it is made", "Tool"]), hide_index=True, width="stretch")
        left, right = st.columns(2)
        with left, st.container(border=True):
            ridge = M["models"][RIDGE_F].regressor_
            ct = ridge[0]
            spl = ct.named_transformers_["splinetransformer"]
            days = np.arange(1, 367)
            B = spl.transform(pd.DataFrame({"doy": days}))
            season = np.exp(B @ ridge[-1].coef_[:B.shape[1]])
            card_head("Seasonality from splines", f"{B.shape[1]} periodic basis curves (thin) and the seasonal "
                                                  f"pattern ridge builds from them (thick). The pipeline turns "
                                                  f"{len(F_FEATS)} inputs into {len(ct.get_feature_names_out())} "
                                                  "model columns.")
            fig = go.Figure()
            for k in range(B.shape[1]):
                fig.add_trace(go.Scatter(x=days, y=B[:, k], line=dict(color="#c9cdb4", width=1.2), showlegend=False,
                                         hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=days, y=season / season.mean(), name="Seasonal effect (right axis)",
                                     yaxis="y2", line=dict(color=MODEL, width=3.5)))
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", tickformat=".0%", showgrid=False,
                                          title="Effect on bookings"))
            plot(style(fig, "Day of year", "Basis value", 380))
        with right, st.container(border=True):
            card_head("The ridge pipeline", "Click a step to expand it. Preparation lives inside the model, so "
                                            "backtests and production repeat it exactly.")
            pipeline_diagram(M["models"][RIDGE_F])

    elif step == "Model":
        cv = M["cv"]
        kpis([("Configurations tried", f"{M['n_configs']}", f"× 6 time folds = {6 * M['n_configs']} fits"),
              ("Tuned boosting", f"{cv[HGB_F].mean():.1%}", "backtest MAPE, mean of 6 folds"),
              ("Ridge on splines", f"{cv[RIDGE_F].mean():.1%}", "backtest MAPE"),
              ("Predict the median ratio", f"{cv[DUMMY_F].mean():.1%}", "DummyRegressor: the floor to beat")])
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Candidates on the same folds", "cross_validate with TimeSeriesSplit: each fold trains on "
                                                      "everything before a 56-day window. Bars show ± one standard "
                                                      "deviation across folds; the winner is outlined.")
            names = [DUMMY_F, RIDGE_F, HGB_F]
            plot(candidate_bars(names, [cv[k].mean() for k in names], [cv[k].std() for k in names],
                                "Backtest MAPE (lower is better)"))
        with right, st.container(border=True):
            card_head("Backtest by fold", "Error is steady across seasons, so the backtest is a fair guide.")
            fig = go.Figure()
            for k, col in [(HGB_F, MODEL), (RIDGE_F, "#a9c6ee"), (DUMMY_F, "#c9cdb4")]:
                fig.add_trace(go.Bar(x=[f"Fold {i}" for i in range(1, 7)], y=cv[k], name=k, marker_color=col))
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "", "MAPE", 330))
        with st.container(border=True):
            card_head("Hyperparameter search", "RandomizedSearchCV over learning rate, tree size, leaf size and L2 "
                                               "penalty, scored on the same six time folds. The best configuration "
                                               "is refitted on all training data and becomes the model.")
            st.dataframe(M["search"], hide_index=True, width="stretch")

    elif step == "Evaluate":
        kpis([("Gradient boosting", f"{D['mape'][HGB_F]:.1%}", "MAPE over the test period"),
              ("Ridge on splines", f"{D['mape'][RIDGE_F]:.1%}", "MAPE over the test period"),
              ("Last year, growth-adjusted", f"{D['mape'][NAIVE_F]:.1%}", "the baseline to beat"),
              ("Days inside P10–P90", f"{D['coverage']:.0%}",
               f"target 80%; {D['coverage_raw']:.0%} before calibration (+{M['qhat']:.0%} of level)")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Test period: forecast against actual", "Every day from 1 September 2025, each forecast made "
                                                              "with information from at least 28 days earlier.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=te["date"], y=D["pred"]["P90"], line=dict(width=0), showlegend=False,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=te["date"], y=D["pred"]["P10"], fill="tonexty",
                                     fillcolor="rgba(58,123,213,.16)", line=dict(width=0), name="P10–P90"))
            fig.add_trace(go.Scatter(x=te["date"], y=te["bookings"], name="Actual", line=dict(color=INK, width=2)))
            for k, col, dash in [(HGB_F, MODEL, None), (NAIVE_F, "#9aa08c", "dot")]:
                fig.add_trace(go.Scatter(x=te["date"], y=D["pred"][k], name=k, line=dict(color=col, width=2.5,
                                                                                          dash=dash)))
            plot(style(fig, "", "Bookings a day", 400))
        with right, st.container(border=True):
            err = pd.DataFrame({"dow": te["dow"], "bias": D["pred"][HGB_F] / te["bookings"] - 1,
                                "inside": (te["bookings"] >= D["pred"]["P10"]) & (te["bookings"] <= D["pred"]["P90"])})
            g = err.groupby("dow").agg(bias=("bias", "mean"), inside=("inside", "mean"))
            card_head("Residuals by weekday", "Average over- or under-forecast, and how often the band held. A "
                                              "weekday the model always misses would show here.")
            fig = go.Figure(go.Bar(x=[DOW[i] for i in g.index], y=g["bias"], name="Average bias",
                                   marker_color=[MODEL if b >= 0 else ALT for b in g["bias"]],
                                   text=[f"{b:+.1%}<br>{c:.0%} in band" for b, c in zip(g["bias"], g["inside"])],
                                   textposition="outside", cliponaxis=False))
            fig.add_hline(y=0, line_color=GREY)
            fig.update_yaxes(tickformat="+.0%", range=[-0.12, 0.12])
            plot(style(fig, "", "Forecast ÷ actual − 1", 400, legend=False))

    elif step == "Predict":
        with st.container(border=True):
            c = st.columns([2, 2, 1])
            origin = c[0].select_slider("Forecast made on (a Monday)", options=D["origins"],
                                        format_func=lambda o: f"{o:%d %b %Y}", key="fc_origin")
            with c[1]:
                spend = slider_box("Change in planned marketing (%)", -50, 50, None, "fc_spend", 5)
            c[2].toggle("Add a 3-day flash sale (days 8–10)", key="fc_flash")
        wk = te[(te["date"] >= origin) & (te["date"] < origin + pd.Timedelta(days=F_H))].copy()
        level = wk["level_28"].to_numpy()

        def score():
            X = wk[F_FEATS].copy()
            X[F_PLAN] = X[F_PLAN] * (1 + spend / 100)
            if st.session_state["fc_flash"]:
                X.loc[X.index[7:10], "sale"] = np.where(X["sale"].iloc[7:10] == "None", "Flash sale",
                                                        X["sale"].iloc[7:10])
            return fc_predict(M, X, level)

        P, ms = timed(score)
        base = fc_predict(M, wk[F_FEATS], level)
        what_if = st.session_state["fc_flash"] or spend != 0
        kpis([("Forecast, next 28 days", f"{P[HGB_F].sum():,.0f}",
               f"what-if adds {P[HGB_F].sum() - base[HGB_F].sum():+,.0f}" if what_if
               else f"P10–P90 {P['P10'].sum():,.0f} to {P['P90'].sum():,.0f}"),
              ("Actual", f"{wk['bookings'].sum():,}", "as the plan stood"),
              ("Error these 28 days", f"{mean_absolute_percentage_error(wk['bookings'], base[HGB_F]):.1%}",
               f"ridge {mean_absolute_percentage_error(wk['bookings'], base[RIDGE_F]):.1%} · last year "
               f"{mean_absolute_percentage_error(wk['bookings'], wk['last_year']):.1%}"),
              ("Scored in", f"{ms:.0f} ms", "4 models × 28 days")])
        with st.container(border=True):
            card_head(f"28 days from {origin:%d %B %Y}", "Forecasts use only information available on the forecast "
                                                         "date. The band is the calibrated P10–P90; pink days are sales.")
            fig = go.Figure()
            for day, s in zip(wk["date"], wk["sale"]):
                if s != "None":
                    fig.add_vrect(x0=day - pd.Timedelta(hours=12), x1=day + pd.Timedelta(hours=12),
                                  fillcolor="rgba(240,138,44,.16)", line_width=0, layer="below")
            fig.add_trace(go.Scatter(x=wk["date"], y=P["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=wk["date"], y=P["P10"], fill="tonexty", fillcolor="rgba(58,123,213,.16)",
                                     line=dict(width=0), name="P10–P90"))
            fig.add_trace(go.Scatter(x=wk["date"], y=wk["bookings"], name="Actual", line=dict(color=INK, width=2.5)))
            fig.add_trace(go.Scatter(x=wk["date"], y=P[HGB_F], name=HGB_F, line=dict(color=MODEL, width=3)))
            fig.add_trace(go.Scatter(x=wk["date"], y=P[RIDGE_F], name=RIDGE_F, line=dict(color=ALT, width=2,
                                                                                        dash="dash")))
            fig.add_trace(go.Scatter(x=wk["date"], y=wk["last_year"], name=NAIVE_F,
                                     line=dict(color="#9aa08c", width=2, dash="dot")))
            plot(style(fig, "", "Bookings a day", 440))

    elif step == "Act":
        with st.container(border=True):
            c = st.columns([2, 2, 3])
            rule = c[0].radio("Roster to", ["Median forecast + buffer", "P90 of the calibrated band"], key="fc_rule")
            with c[1]:
                buffer = slider_box("Buffer on the median (%)", 0, 25, None, "fc_buffer")
            c[2].markdown(f'<div class="step-blurb" style="margin-top:1.6rem">Agent hours = bookings × '
                          f'{CONTACT_RATE} contacts per booking × {HANDLE_MIN} minutes per contact, rostered 28 '
                          'days ahead.</div>', unsafe_allow_html=True)
        agents = lambda b: np.asarray(b) * CONTACT_RATE * HANDLE_MIN / 60  # noqa: E731
        need = agents(te["bookings"])
        roster = agents(D["pred"]["P90"]) if rule.startswith("P90") else agents(D["pred"][HGB_F] * (1 + buffer / 100))
        short, spare = np.maximum(need - roster, 0), np.maximum(roster - need, 0)
        naive_short = (need > agents(D["pred"][NAIVE_F] * (1 + buffer / 100))).mean()
        kpis([("Days short-staffed", f"{(short > 0).mean():.0%}", f"rostering from last year: {naive_short:.0%}"),
              ("Agent hours short", f"{short.sum():,.0f}", "customers waiting on these days"),
              ("Spare agent hours", f"{spare.sum():,.0f}", "the cost of the safety margin"),
              ("Test period", f"{len(te)} days", f"{F_TEST:%d %b} to {te['date'].max():%d %b %Y}")])
        with st.container(border=True):
            card_head("Agent hours rostered from the forecast against hours needed", f"Rule: {rule.lower()}.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=te["date"], y=need, name="Needed (actual bookings)",
                                     line=dict(color=INK, width=2)))
            fig.add_trace(go.Scatter(x=te["date"], y=roster, name="Rostered",
                                     line=dict(color=MODEL, width=2.5)))
            fig.add_trace(go.Bar(x=te["date"], y=-short, name="Short", marker_color=BAD))
            plot(style(fig, "", "Agent hours a day", 420))
    else:  # Deploy
        hgb = M["models"][HGB_F]
        deploy_step(
            "Forecasting", "forecasting", lambda X: hgb.predict(X[F_FEATS]), D["tr"][F_FEATS], te[F_FEATS],
            f"the test period from {F_TEST:%d %b %Y}",
            [("Purpose", "Daily bookings 28 days ahead, for marketing, rosters and targets"),
             ("Model", "HistGradientBoostingRegressor(loss='poisson'), tuned: "
                       + ", ".join(f"{k}={v}" for k, v in hgb.get_params().items()
                                   if k in ("learning_rate", "max_leaf_nodes", "min_samples_leaf",
                                            "l2_regularization"))),
             ("Output", "Bookings ÷ level_28 (multiply by the level), with a conformal P10–P90 band"),
             ("Trained on", f"{len(D['tr']):,} days to {F_TEST - pd.Timedelta(days=1):%d %b %Y}"),
             ("Performance", f"Test MAPE {D['mape'][HGB_F]:.1%} vs {D['mape'][NAIVE_F]:.1%} for last year; band "
                             f"holds {D['coverage']:.0%} of days"),
             ("Limits", "Synthetic data; shocks bigger than any in training (a pandemic, a new competitor) "
                        "are outside what it has seen"),
             ("Retrain", "Monthly, and whenever the drift monitor flags the plan inputs")],
            "marketing budget cut by 40%", lambda X: X.assign(**{c: X[c] * 0.6 for c in F_PLAN}),
            "artefact['models']['Gradient boosting (Poisson)'].predict(X)   # × level_28 = bookings",
            drift_ref=D["tr"].loc[D["tr"]["date"].between(F_TEST - pd.DateOffset(years=1),
                                                          te["date"].max() - pd.DateOffset(years=1)), F_FEATS],
            ref_label="the same months a year earlier (calendar inputs are seasonal, so a whole-year reference "
                      "would always look drifted)")

    walkthrough("Forecasting", f"{len(d):,} days of synthetic bookings; the first year only supplies last year's "
                               f"values. Trained before {F_TEST:%d %B %Y} (the last {F_CAL_WEEKS} weeks calibrate the "
                               f"band), tested on the {len(te)} days after.")


# ==========================================================================
# TRIPS: NYC taxi ETA with TargetEncoder and quantile boosting
# ==========================================================================
TRIP_FEATS = ["pu", "do", "pair", "hour", "dow"]
TRIPS_CTE = """WITH t AS (SELECT hour(tpep_pickup_datetime) AS hour, dayofweek(tpep_pickup_datetime) AS dw,
                 PULocationID AS pu, DOLocationID AS dz,
                 date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS minutes
          FROM {src} WHERE month(tpep_pickup_datetime) = 1 AND PULocationID < 264 AND DOLocationID < 264)"""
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


@st.cache_resource(show_spinner="Loading NYC taxi trips and training three quantile pipelines…")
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
    fit_log()["Trips"] = (len(jan) + len(feb), M["fit_secs"], "NYC TLC yellow taxi, Jan 2025 train, Feb 2025 test")
    return dict(models=M["models"], zones=zones, jan=jan, jan_counts=jan_counts, by_hour=by_hour,
                mae=mean_absolute_error(y, preds[0.5]), mae_base=mean_absolute_error(y, base),
                coverage=float(inside.mean()), pu_means=pu_means,
                n_pairs=int(jan_counts.size), y_test=y, feb=feb, lc=M["lc"], cands=M["cands"], shrink=shrink,
                cover_hour=pd.Series(inside).groupby(feb["hour"].to_numpy()).mean(),
                pinball={q: mean_pinball_loss(y, preds[q], alpha=q) for q in QS},
                quotes={"January route median": base, "Model median (P50)": preds[0.5], "Model P90": preds[0.9]})


def tab_trips():
    story("Trips")
    D = fit_trips()
    zones, jan = D["zones"], D["jan"]
    label = {int(r.LocationID): f"{r.Zone} ({r.Borough})" for r in zones.itertuples()}
    ids = sorted(label, key=lambda k: label[k])
    keep(dict(tr_pu=161, tr_do=132, tr_dow="Tue", tr_hour=16))
    step = stepper("tr_step", {
        "Data": "One row per trip: where it started and ended, when, and how long it took.",
        "Explore": "Rush hour doubles some rides, and most routes have only a handful of trips.",
        "Features": "Encode 260 zones and tens of thousands of routes without leaking each trip's own time.",
        "Model": "Three candidate designs on a January hold-out, and a learning curve: is more data worth it?",
        "Evaluate": "February, the month the models never saw: error by hour, and whether the range holds.",
        "Predict": "Pick a route, a day and an hour: the quote and its 80% range re-score live.",
        "Act": "Which number to show the rider? Compare quoting rules on February's trips.",
        "Deploy": "Ship the quote service: artefact, latency, model card, input contract and a drift monitor.",
    })

    if step == "Data":
        kpis([("January trips", f"{len(jan):,}", "training sample of 3.5 million"),
              ("February trips", "300,000", "test sample, the next month"),
              ("Zones", f"{len(zones)}", "official taxi zones"),
              ("Routes seen", f"{D['n_pairs']:,}", "pickup–dropoff pairs in January")])
        with st.container(border=True):
            card_head("A sample of the data", "Distance is left out on purpose: it is not known exactly at quote time.")
            st.dataframe(jan.sample(8, random_state=1).round(1), hide_index=True, width="stretch")

    elif step == "Explore":
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Median trip by pickup hour", "Every January trip, all routes. The afternoon peak is the quote "
                                                    "to get right.")
            g = sql(TRIPS_CTE.format(src=pq("yellow_tripdata_2025-01.parquet")) + """
                SELECT CASE WHEN dw IN (0, 6) THEN 'Weekend' ELSE 'Weekday' END AS kind, hour,
                       median(minutes) AS minutes, count(*) AS trips
                FROM t WHERE minutes BETWEEN 1 AND 180 GROUP BY ALL ORDER BY ALL""")
            fig = go.Figure()
            for k, col in [("Weekday", MODEL), ("Weekend", "#9aa08c")]:
                gk = g[g["kind"] == k]
                fig.add_trace(go.Scatter(x=gk["hour"], y=gk["minutes"], name=k, line=dict(color=col, width=3)))
            plot(style(fig, "Pickup hour", "Median minutes", 380))
            duck_note(g, f"{g['trips'].sum() / 1e6:.1f} million January trips")
        with right, st.container(border=True):
            r = sql(TRIPS_CTE.format(src=pq("yellow_tripdata_2025-01.parquet")) + """
                , routes AS (SELECT pu, dz, count(*) AS n FROM t WHERE minutes BETWEEN 1 AND 180 GROUP BY ALL)
                SELECT CASE WHEN n = 1 THEN '1 trip' WHEN n < 10 THEN '2–9' WHEN n < 100 THEN '10–99' ELSE '100+' END
                       AS band, count(*) AS routes, sum(n) AS trips FROM routes GROUP BY ALL""")
            r = r.set_index("band").reindex(["1 trip", "2–9", "10–99", "100+"])
            g = pd.DataFrame({"Routes": r["routes"] / r["routes"].sum(), "Trips": r["trips"] / r["trips"].sum()})
            card_head("Trips per route in January", f"{g.loc['1 trip', 'Routes']:.0%} of routes were seen once: a "
                                                    "lookup table has nothing to go on. Target encoding shrinks them "
                                                    "toward their zones.")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=g.index, y=g["Routes"], name="Share of routes", marker_color="#a9c6ee"))
            fig.add_trace(go.Bar(x=g.index, y=g["Trips"], name="Share of trips", marker_color=MODEL))
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "January trips on the route", "", 380))
            duck_note(r, f"{int(r['routes'].sum()):,} January routes")

    elif step == "Features":
        left, right = st.columns([2, 3])
        with left, st.container(border=True):
            card_head("Choices that keep it honest")
            st.markdown(
                "- **Quote-time features only:** pickup zone, dropoff zone, route, hour and weekday.\n"
                "- **A route feature:** pickup and dropoff joined into one category, so the model can learn "
                "routes, not just zones.\n"
                "- **Target encoding with cross-fitting:** each zone and route becomes a shrunk mean trip time; "
                "internal `KFold` means no trip sees its own duration.\n"
                "- **Next-month test:** train on January, test on February, as it would be deployed.\n"
                "- **Cleaning:** trips under 1 or over 180 minutes removed.")
        with right, st.container(border=True):
            card_head("The pipeline (median model)", "The same pipeline is fitted at the 0.1, 0.5 and 0.9 quantiles. "
                                                     "Click a step to expand it.")
            pipeline_diagram(D["models"][0.5])
        left, right = st.columns(2)
        with left, st.container(border=True):
            pm = D["pu_means"].rename(index=lambda k: label.get(int(k), k))
            sel = pd.concat([pm.nlargest(7), pm.nsmallest(7)])
            card_head("What TargetEncoder learned", "Encoded value (shrunk mean minutes) for the slowest and quickest "
                                                    "pickup zones.")
            fig = go.Figure(go.Bar(x=sel.to_numpy(), y=sel.index, orientation="h", marker_color=MODEL))
            plot(style(fig, "Encoded minutes", "", 420, legend=False))
        with right, st.container(border=True):
            sh = D["shrink"]
            card_head("Shrinkage: rare routes borrow from their zones",
                      "Each dot is a route: January's raw average against the encoded value. Routes seen a few "
                      "times are pulled toward the overall mean; busy routes keep their own.")
            fig = go.Figure()
            for nm, m, col in [("Fewer than 10 trips", sh["size"] < 10, ALT), ("10 or more trips", sh["size"] >= 10,
                                                                               MODEL)]:
                fig.add_trace(go.Scattergl(x=sh.loc[m, "mean"], y=sh.loc[m, "encoded"], mode="markers", name=nm,
                                           marker=dict(color=col, size=5, opacity=.5)))
            fig.add_trace(go.Scatter(x=[0, 90], y=[0, 90], name="No shrinkage", line=dict(color=GREY, dash="dash")))
            fig.update_xaxes(range=[0, 90])
            fig.update_yaxes(range=[0, 90])
            plot(style(fig, "Raw January average (minutes)", "Encoded value (minutes)", 420))

    elif step == "Model":
        sizes, tr_mae, va_mae = D["lc"]
        c = D["cands"]
        kpis([("Boosting, 400k rows", f"{c[TR_HGB][0].mean():.2f} min", "validation MAE, January hold-out"),
              ("TargetEncoder + ridge", f"{c[TR_LIN][0].mean():.2f} min", "same split, linear in hour"),
              ("Overall median", f"{c[TR_DUMMY][0].mean():.2f} min", "DummyRegressor: the floor to beat"),
              ("More data", f"{va_mae[0].mean() - va_mae[-1].mean():.2f} min",
               f"MAE saved going from {sizes[0]:,} to {sizes[-1]:,} rows")])
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Candidates on the same hold-out", "100,000 January trips held out twice (ShuffleSplit). Ridge "
                                                         "cannot bend for the rush hour; boosting can.")
            names = [TR_DUMMY, TR_LIN, TR_HGB]
            plot(candidate_bars(names, [c[k][0].mean() for k in names], [c[k][0].std() for k in names],
                                "Validation MAE, minutes (lower is better)", fmt=".2f"))
        with right, st.container(border=True):
            card_head("Learning curve", "learning_curve: is more data worth it? Validation error still falls at "
                                        "400,000 trips, so training on the full month pays.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sizes, y=tr_mae.mean(1), name="Training error", mode="lines+markers",
                                     line=dict(color=GREY, dash="dot")))
            fig.add_trace(go.Scatter(x=sizes, y=va_mae.mean(1), name="Validation error", mode="lines+markers",
                                     line=dict(color=MODEL, width=3)))
            fig.update_xaxes(type="log")
            plot(style(fig, "Training trips (log)", "MAE (minutes)", 330))

    elif step == "Evaluate":
        kpis([("Test MAE (February)", f"{D['mae']:.1f} min", "model median"),
              ("January route median", f"{D['mae_base']:.1f} min", "the lookup-table baseline"),
              ("Inside the 80% range", f"{D['coverage']:.0%}", "of February trips (target 80%)"),
              ("Pinball loss P10 · P50 · P90", " · ".join(f"{D['pinball'][q]:.1f}" for q in QS),
               "mean_pinball_loss, minutes")])
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Error by hour, February test trips", "Mean absolute error against the January route median.")
            bh = D["by_hour"]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=bh.index, y=bh["base"], name="January route median", marker_color="#a9c6ee"))
            fig.add_trace(go.Bar(x=bh.index, y=bh["model"], name="TargetEncoder + boosting", marker_color=MODEL))
            plot(style(fig, "Pickup hour", "MAE (minutes)", 420))
        with right, st.container(border=True):
            card_head("Does the range hold every hour?", "Share of February trips inside the P10–P90 quote, by "
                                                         "pickup hour. A band that only works on average would dip "
                                                         "at rush hour.")
            ch = D["cover_hour"]
            fig = go.Figure(go.Bar(x=ch.index, y=ch.to_numpy(), marker_color=MODEL))
            fig.add_hline(y=0.8, line_dash="dash", line_color=CONE, annotation_text="target 80%")
            fig.update_yaxes(tickformat=".0%", range=[0.5, 1])
            plot(style(fig, "Pickup hour", "Inside the 80% range", 420, legend=False))

    elif step == "Predict":
        with st.container(border=True):
            c = st.columns([3, 3, 2, 3])
            pu = c[0].selectbox("Pickup zone", ids, format_func=label.get, key="tr_pu")
            do = c[1].selectbox("Dropoff zone", ids, format_func=label.get, key="tr_do")
            dow = DOW.index(c[2].selectbox("Day", DOW, key="tr_dow"))
            with c[3]:
                hour = slider_box("Pickup hour", 0, 23, None, "tr_hour")
        hours = np.arange(24)
        X = pd.DataFrame(dict(pu=str(pu), do=str(do), pair=f"{pu}-{do}", hour=hours, dow=dow))
        P, ms = timed(lambda: {q: m.predict(X) for q, m in D["models"].items()})
        n_route = int(D["jan_counts"].get(f"{pu}-{do}", 0))
        kpis([("Quoted time", f"{P[0.5][hour]:.0f} min", f"{label[pu].split(' (')[0]} → {label[do].split(' (')[0]}, "
                                                         f"{DOW[dow]} {hour:02d}:00"),
              ("80% range", f"{P[0.1][hour]:.0f}–{P[0.9][hour]:.0f} min", f"{n_route:,} January trips on this route"),
              ("Test MAE (February)", f"{D['mae']:.1f} min", f"January route median {D['mae_base']:.1f} min"),
              ("Scored in", f"{ms:.0f} ms", "3 pipelines × 24 hours")])
        route = jan[(jan["pair"] == f"{pu}-{do}") & (jan["dow"] < 5 if dow < 5 else jan["dow"] >= 5)]
        with st.container(border=True):
            card_head("Quote by pickup hour", "Median and 80% band; dots are January's median for this route by hour "
                                              f"({'weekdays' if dow < 5 else 'weekends'}, at least 5 trips).")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hours, y=P[0.9], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=hours, y=P[0.1], fill="tonexty", fillcolor="rgba(58,123,213,.18)",
                                     line=dict(width=0), name="80% band"))
            fig.add_trace(go.Scatter(x=hours, y=P[0.5], name="Model median", line=dict(color=MODEL, width=3)))
            g = route.groupby("hour")["minutes"].agg(["median", "size"])
            g = g[g["size"] >= 5]
            fig.add_trace(go.Scatter(x=g.index, y=g["median"], mode="markers", name="January median",
                                     marker=dict(color=INK, size=7)))
            fig.add_trace(marker(hour, P[0.5][hour], "Your pickup"))
            fig.update_yaxes(rangemode="tozero")
            plot(style(fig, "Pickup hour", "Minutes", 430))

    elif step == "Act":
        y, rules = D["y_test"], D["quotes"]
        t = pd.DataFrame({"Late (took longer than quoted)": [np.mean(y > q) for q in rules.values()],
                          "Average minutes over-quoted": [np.mean(np.maximum(q - y, 0)) for q in rules.values()]},
                         index=list(rules))
        kpis([("Quote the median", f"{t.iloc[1, 0]:.0%} late", "riders often wait longer than promised"),
              ("Quote the P90", f"{t.iloc[2, 0]:.0%} late", f"but {t.iloc[2, 1]:.1f} min over-quoted on average"),
              ("January route median", f"{t.iloc[0, 0]:.0%} late", "the lookup-table quote"),
              ("February trips", f"{len(y):,}", "every one quoted before pickup")])
        with st.container(border=True):
            card_head("Which number to show the rider", "The median is the most accurate quote; the P90 is the one "
                                                        "riders can trust. Many apps show a range for this reason.")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=t.index, y=t.iloc[:, 0], name=t.columns[0], marker_color=BAD,
                                 text=[f"{v:.0%}" for v in t.iloc[:, 0]], textposition="outside"))
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "", "Trips that took longer than quoted", 400, legend=False))
    else:  # Deploy
        p50 = D["models"][0.5]
        deploy_step(
            "Trips", "trips", lambda X: p50.predict(X[TRIP_FEATS]), jan[TRIP_FEATS], D["feb"][TRIP_FEATS],
            "February's trips",
            [("Purpose", "Quote a ride time, and its 80% range, before pickup"),
             ("Model", "TargetEncoder on zones and routes + HistGradientBoostingRegressor(loss='quantile'), "
                       "one pipeline per quantile"),
             ("Output", "Minutes; P10, P50 and P90 from three pipelines"),
             ("Trained on", f"{len(jan):,} January 2025 trips (NYC TLC)"),
             ("Performance", f"February MAE {D['mae']:.1f} min vs {D['mae_base']:.1f} for the route median; "
                             f"{D['coverage']:.0%} of trips inside the range"),
             ("Limits", "No traffic, weather or event data; new zones fall back to the overall mean"),
             ("Retrain", "Monthly on the latest month, as tested here")],
            "half of trips move to a Saturday", lambda X: X.assign(
                dow=np.where(np.random.default_rng(0).random(len(X)) < 0.5, 5, X["dow"])),
            "artefact['models'][0.5].predict(X)")
    walkthrough("Trips", "800,000 January 2025 trips (of 3.5 million) for training and 300,000 February trips for "
                         "testing. Source: NYC Taxi and Limousine Commission trip records.")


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


@st.cache_data(show_spinner="Reading the synthetic dataset…")
def load_synthetic(name: str) -> pd.DataFrame:
    """Parquet files committed in data/synthetic, regenerated by make_synthetic_data.py if missing."""
    path = SYN / f"{name}.parquet"
    if not path.exists():
        import make_synthetic_data

        make_synthetic_data.main()
    d = pd.read_parquet(path)
    return d.astype({c: "int8" for c in d.select_dtypes(bool).columns})  # imputers and scalers want numbers


def aud(x: float) -> str:
    return ("−A$" if x < 0 else "A$") + f"{abs(x):,.0f}"


def gains(y, score, points=101):
    """Share of positives caught when the top x% by score are contacted."""
    y = np.asarray(y)[np.argsort(-score, kind="stable")]
    caught = np.r_[0, np.cumsum(y)] / y.sum()
    x = np.linspace(0, 1, points)
    return x, caught[(x * len(y)).astype(int)]


def importance_bars(names, values, top=10, height=380):
    order = np.argsort(values)[-top:]
    fig = go.Figure(go.Bar(x=np.asarray(values)[order], y=[names[i] for i in order], orientation="h",
                           marker_color=MODEL, hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    return style(fig, "Drop in held-out score when shuffled", "", height, legend=False)


@st.cache_resource(show_spinner="Training the lapse and lifetime-value models…")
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


STEPS = ["Data", "Explore", "Features", "Model", "Evaluate", "Predict", "Act", "Deploy"]


def keep(defaults: dict):
    """Keep a tab's Predict settings while other steps are on screen (widgets then read them from state)."""
    for k, v in defaults.items():
        st.session_state[k] = st.session_state.get(k, v)


def stepper(key: str, blurbs: dict) -> str:
    """The project flow: Data, Explore, Features, Model, Evaluate, Predict, Act, Deploy."""
    labels = [f"{i} · {s}" for i, s in enumerate(STEPS, 1)]
    pick = st.segmented_control("Step", labels, default=labels[0], key=key, label_visibility="collapsed",
                                width="stretch")
    step = STEPS[labels.index(pick)] if pick else STEPS[0]
    st.markdown(f'<div class="step-blurb">{blurbs[step]}</div>', unsafe_allow_html=True)
    return step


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


def candidate_bars(names, means, stds, xtitle, fmt=".1%", lower_is_better=True, height=330):
    """Candidate models compared on the same cross-validation folds; the best one is outlined in orange."""
    means, stds = np.asarray(means, float), np.asarray(stds, float)
    best = int(np.argmin(means) if lower_is_better else np.argmax(means))
    fig = go.Figure(go.Bar(
        x=means, y=names, orientation="h", error_x=dict(type="data", array=stds, color=GREY, thickness=1.5),
        marker=dict(color=[MODEL if i == best else "#a9c6ee" for i in range(len(names))],
                    line=dict(color=[CONE if i == best else OUTLINE for i in range(len(names))],
                              width=[3 if i == best else 0 for i in range(len(names))])),
        text=[format(m, fmt) for m in means], textposition="outside", cliponaxis=False))
    fig.update_xaxes(tickformat=fmt, rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    return style(fig, xtitle, "", height, legend=False)


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10, top: int = 20) -> float:
    """Population stability index: how far a column's distribution has moved from training."""
    if not pd.api.types.is_numeric_dtype(ref) or ref.nunique() <= bins:
        ref, cur = ref.astype(str), cur.astype(str)
        common = ref.value_counts().index[:top]
        p = ref.where(ref.isin(common), "other").value_counts(normalize=True)
        q = cur.where(cur.isin(common), "other").value_counts(normalize=True)
        idx = p.index.union(q.index)
        p, q = p.reindex(idx, fill_value=0).to_numpy(), q.reindex(idx, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        p = pd.cut(ref, edges).value_counts(normalize=True, sort=False).to_numpy()
        q = pd.cut(cur, edges).value_counts(normalize=True, sort=False).to_numpy()
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


@st.cache_resource(show_spinner="Comparing live data with the training data…")
def drift_table(name: str, simulate: bool, _ref: pd.DataFrame, _cur: pd.DataFrame, _score) -> pd.Series:
    ref = _ref.sample(min(len(_ref), 50_000), random_state=0)
    cur = _cur.sample(min(len(_cur), 50_000), random_state=0)
    out = {c: psi(ref[c], cur[c]) for c in ref.columns}
    out["Model output"] = psi(pd.Series(_score(ref)), pd.Series(_score(cur)))
    return pd.Series(out).sort_values()


@st.cache_resource(show_spinner=False)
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


@st.cache_resource(show_spinner=False)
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


def deploy_step(name: str, cache_name: str, score, X_ref: pd.DataFrame, X_cur: pd.DataFrame, cur_label: str,
                card: list[tuple[str, str]], sim_label: str, sim_fn, call: str, drift_ref: pd.DataFrame | None = None,
                ref_label: str = "training data"):
    """Ship it: artefact, latency, model card, input contract, drift monitor and the serving code."""
    size_mb, load_s = artefact_stats(cache_name)
    one = X_cur.iloc[[0]]
    lat = []
    for i in range(25):
        row = X_cur.iloc[[i * 7 % len(X_cur)]]
        t0 = time.perf_counter()
        score(row)
        lat.append((time.perf_counter() - t0) * 1000)
    batch = X_cur.iloc[:10_000] if len(X_cur) >= 10_000 else pd.concat([X_cur] * (10_000 // len(X_cur) + 1)).iloc[:10_000]
    _, ms = timed(lambda: score(batch))
    score(one)
    kpis([("Artefact", f"{size_mb:.1f} MB", f"joblib, scikit-learn {SK_VERSION}"),
          ("Load at start-up", f"{load_s * 1000:.0f} ms", "once per server process"),
          ("One request", f"{np.median(lat):.1f} ms", "median of 25 single-row calls"),
          ("Batch scoring", f"{10_000 / ms * 1000:,.0f} rows/s", "10,000 rows in one call")])
    left, right = st.columns([2, 3])
    with left, st.container(border=True):
        card_head("Model card", "What a reviewer, an auditor or the next analyst needs to know.")
        st.markdown("".join(f'<div class="card-row"><b>{k}</b><span>{v}</span></div>' for k, v in card),
                    unsafe_allow_html=True)
    with right, st.container(border=True):
        card_head("Input contract", "Types and ranges seen in training. A service should reject anything outside "
                                    "them rather than score it silently.")
        st.dataframe(input_contract(cache_name, X_ref), hide_index=True, width="stretch",
                     height=min(38 + 35 * len(X_ref.columns), 460))
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        simulate = st.toggle(f"Simulate: {sim_label}", key=f"{cache_name}_drift")
        cur = sim_fn(X_cur.copy()) if simulate else X_cur
        drift = drift_table(cache_name, simulate, X_ref if drift_ref is None else drift_ref, cur, score)
        n_bad = int((drift.drop("Model output") > 0.25).sum())
        card_head("Drift monitor", f"Population stability index, {ref_label} against {cur_label}"
                                   f"{' with the simulated change' if simulate else ''}. Under 0.1 is stable, 0.1 to "
                                   f"0.25 is worth a look, over 0.25 means retrain. {n_bad} input"
                                   f"{'' if n_bad == 1 else 's'} over 0.25.")
        colours = [BAD if v > 0.25 else "#f08a2c" if v > 0.1 else GOOD for v in drift.to_numpy()]
        fig = go.Figure(go.Bar(x=drift.to_numpy(), y=drift.index, orientation="h", marker_color=colours,
                               hovertemplate="%{y}: PSI %{x:.3f}<extra></extra>"))
        for x in (0.1, 0.25):
            fig.add_vline(x=x, line_dash="dash", line_color=GREY)
        fig.update_xaxes(range=[0, max(0.35, float(drift.max()) * 1.1)])
        plot(style(fig, "PSI", "", max(300, 26 * len(drift)), legend=False))
    with right, st.container(border=True):
        card_head("Serve it", "A minimal FastAPI service around the saved artefact. The pipeline does its own "
                              "preparation, so the service only validates and scores.")
        st.code(serving_code(cache_name, X_ref, call), language="python")
        st.caption("Retrain when a key input or the model output passes 0.25, or on a fixed cadence; version every "
                   "artefact with the scikit-learn release it was trained on, as this store's cache does.")


LV_DEFAULTS = dict(lv_age=52, lv_tenure=6, lv_rise=3.7, lv_extras=8, lv_tier="Gold", lv_memb="Couple",
                   lv_channel="Online", lv_adm=0, lv_compl=0)


def clv_member(D) -> pd.DataFrame:
    """The member described by the Predict controls (session state, so Act can show them too)."""
    d, ss = D["d"], st.session_state
    age, tenure, tier, memb = ss["lv_age"], ss["lv_tenure"], ss["lv_tier"], ss["lv_memb"]
    pool = d[(d["hospital_tier"] == tier) & (d["membership"] == memb)]
    row = pool.iloc[[int(np.argmin(np.abs(pool["age"].to_numpy() - age)))]][H_FEATS].copy()
    row["channel"] = pd.Categorical([ss["lv_channel"]], categories=d["channel"].cat.categories)
    row["life_event_12m"] = pd.Categorical(["None"], categories=d["life_event_12m"].cat.categories)
    extras, adm = ss["lv_extras"], ss["lv_adm"]
    return row.assign(age=age, tenure_years=min(tenure, age - 18), price_increase_pct=ss["lv_rise"],
                      extras_claims_12m=extras, extras_benefits_12m=extras * D["per_extra"],
                      hospital_admissions_12m=adm, hospital_benefits_12m=adm * D["per_adm"],
                      complaints_12m=ss["lv_compl"], nps=np.nan)


def tab_clv():
    story("Lifetime value")
    for k, v in LV_DEFAULTS.items():  # keep the member's settings while other steps are on screen
        st.session_state[k] = st.session_state.get(k, v)
    D = fit_clv()
    M, d, te = D["M"], D["d"], D["te"]
    step = stepper("lv_step", {
        "Data": "What we have at the 30 June 2025 snapshot, and the two outcomes measured after it.",
        "Explore": "Where value and lapse sit before any model: the patterns a model should find.",
        "Features": "One rule against leakage, a feature screen, and pipelines that make preparation part of "
                    "the model.",
        "Model": "A dummy, a logistic baseline and tuned boosting on the same stratified folds.",
        "Evaluate": "Members the models never saw: ranking, calibration and what drives each score.",
        "Predict": "Describe a member: three-year value with a range, and lapse risk, re-scored live.",
        "Act": "Two scores become four actions, and a retention list ordered by risk.",
        "Deploy": "Ship the lapse model: artefact, latency, model card, input contract and a drift monitor.",
    })

    if step == "Data":
        kpis([("Members", f"{len(d):,}", "synthetic policies, one row each"),
              ("Features", f"{len(H_FEATS)}", f"{len(d.select_dtypes('category').columns)} categorical"),
              ("Lapsed within 12 months", f"{D['base_rate']:.1%}", "target 1, classification"),
              ("Three-year value", aud(d["clv_3y"].mean()), "average; target 2, regression")])
        with st.container(border=True):
            card_head("A sample of the data", "Policy, cover, price, claims and engagement at the snapshot; the last "
                                              "three columns are outcomes and are never used as features.")
            st.dataframe(d.sample(8, random_state=1), hide_index=True, width="stretch")

    elif step == "Explore":
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Three-year value by age", "Average value per member. Premiums are community rated, claims rise "
                                                 "with age, so the oldest members cost the fund money.")
            g = sql(f"SELECT CAST(ceil(age / 5.0) * 5 AS INT) AS hi, avg(clv_3y) AS v, count(*) AS members "
                    f"FROM {pq('health_members')} GROUP BY ALL ORDER BY hi")
            fig = go.Figure(go.Bar(x=[f"{h - 4}–{h}" for h in g["hi"]], y=g["v"],
                                   marker_color=[MODEL if v >= 0 else BAD for v in g["v"]]))
            fig.update_yaxes(tickprefix="A$", tickformat=",.0f")
            plot(style(fig, "Age", "Average three-year value", 380, legend=False))
            duck_note(g, f"{int(g['members'].sum()):,} members")
        with right, st.container(border=True):
            card_head("Lapse rate by how members joined", "Comparison-site joiners shop around again; corporate "
                                                          "members stay.")
            g = sql(f"SELECT channel, avg(CAST(lapsed_12m AS INT)) AS rate FROM {pq('health_members')} "
                    "GROUP BY ALL ORDER BY rate")
            fig = go.Figure(go.Bar(x=g["rate"], y=g["channel"], orientation="h", marker_color=MODEL,
                                   text=[f"{v:.1%}" for v in g["rate"]], textposition="outside"))
            fig.add_vline(x=D["base_rate"], line_dash="dash", line_color="#9aa08c")
            fig.update_xaxes(tickformat=".0%")
            plot(style(fig, "Lapsed within 12 months", "", 380, legend=False))
            duck_note(g, f"{len(d):,} members")

    elif step == "Features":
        left, right = st.columns([2, 3])
        with left, st.container(border=True):
            card_head("The leakage rule")
            st.markdown(
                "- **Features** are what the fund knows on 30 June 2025: cover, price, last year's claims, "
                "complaints, app use.\n"
                "- **Outcomes** happen after it: lapse in the next 12 months, margin over the next three years.\n"
                "- Nothing measured after the snapshot is a feature, so the score could be run on that day.\n"
                f"- A random 25% of members ({len(te):,}) is held out and never touches training.")
        with right, st.container(border=True):
            card_head("The baseline pipeline", "Preparation lives inside the pipeline, so cross-validation and "
                                               "scoring repeat it exactly. Click a step to expand it.")
            pipeline_diagram(M["lapse_lr"])
            st.caption("The gradient-boosting models need no preparation: categorical_features='from_dtype' reads "
                       "the pandas categories directly, and missing NPS scores are handled natively.")
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Screening features before modelling", "mutual_info_classif: how much each column tells us "
                                                              "about lapse on its own, linear or not. A cheap filter "
                                                              "that runs before any model is fitted.")
            mi = pd.Series(M["mi"], index=H_FEATS).sort_values()
            fig = go.Figure(go.Bar(x=mi.to_numpy()[-12:], y=mi.index[-12:], orientation="h", marker_color=MODEL,
                                   hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
            plot(style(fig, "Mutual information with lapse (nats)", "", 400, legend=False))
        with right, st.container(border=True):
            names = M["lapse_lr"][0].get_feature_names_out()
            counts = pd.Series({c: sum(n.split("__", 1)[1] == c or n.split("__", 1)[1].startswith(c + "_")
                                       for n in names) for c in H_FEATS}).sort_values(ascending=False)
            card_head("What the baseline pipeline builds", f"{len(H_FEATS)} columns in, {len(names)} model columns "
                                                           "out (get_feature_names_out): each category becomes "
                                                           "one-hot columns; numbers are imputed and scaled.")
            t = pd.DataFrame({"Input": counts.index, "Columns out": counts.to_numpy(),
                              "Step": ["OneHotEncoder" if isinstance(d[c].dtype, pd.CategoricalDtype)
                                       else "SimpleImputer → StandardScaler" for c in counts.index],
                              "Missing": [f"{d[c].isna().mean():.1%}" for c in counts.index]})
            st.dataframe(t, hide_index=True, width="stretch", height=400)

    elif step == "Model":
        c = M["cands"]
        kpis([("Configurations tried", f"{M['n_configs']}", f"× 3 stratified folds = {3 * M['n_configs']} fits"),
              ("Tuned boosting", f"{c[LV_HGB][0].mean():.3f}", "cross-validated ROC AUC"),
              ("Logistic regression", f"{c[LV_LR][0].mean():.3f}", "cross-validated ROC AUC"),
              ("Predict the base rate", f"{c[LV_DUMMY][0].mean():.3f}", "DummyClassifier: the floor")])
        left, right = st.columns(2)
        names = [LV_DUMMY, LV_LR, LV_HGB]
        with left, st.container(border=True):
            card_head("Ranking: ROC AUC", "StratifiedKFold keeps the 8% lapse rate in every fold. Higher is better; "
                                          "the winner is outlined.")
            plot(candidate_bars(names, [c[k][0].mean() for k in names], [c[k][0].std() for k in names],
                                "Cross-validated ROC AUC", fmt=".3f", lower_is_better=False))
        with right, st.container(border=True):
            card_head("Finding the rare class: average precision", "With 8% positives, average precision shows "
                                                                   "what AUC hides. A dummy scores the base rate.")
            plot(candidate_bars(names, [c[k][1].mean() for k in names], [c[k][1].std() for k in names],
                                "Cross-validated average precision", fmt=".3f", lower_is_better=False))
        with st.container(border=True):
            card_head("Hyperparameter search", "RandomizedSearchCV with two metrics at once; refit on ROC AUC. The "
                                               "best configuration becomes the lapse model.")
            st.dataframe(M["search"], hide_index=True, width="stretch")

    elif step == "Evaluate":
        y = te["clv_3y"].to_numpy()
        kpis([("Lapse ROC AUC", f"{D['auc']['Gradient boosting']:.3f}",
               f"logistic baseline {D['auc']['Logistic regression']:.3f}"),
              ("Lapse Brier score", f"{D['brier']['Gradient boosting']:.4f}",
               f"logistic {D['brier']['Logistic regression']:.4f}; lower is better"),
              ("Value R²", f"{D['r2']:.2f}", f"premium rule of thumb {D['r2_rule']:.2f}"),
              ("P10–P90 coverage", f"{D['cover']:.0%}", "of held-out members (target 80%)")])
        left, right = st.columns(2)
        with left, st.container(border=True):
            x, caught = gains(te["lapsed_12m"].to_numpy(), D["p"]["Gradient boosting"])
            card_head("Finding lapsers", f"Contacting the riskiest 10% reaches {caught[10]:.0%} of those who lapsed.")
            fig = go.Figure()
            for (nm, p), col, dash in zip(D["p"].items(), [MODEL, INK], [None, "dot"]):
                fig.add_trace(go.Scatter(x=x, y=gains(te["lapsed_12m"].to_numpy(), p)[1], name=nm,
                                         line=dict(color=col, width=2.5, dash=dash)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color="#9aa08c", dash="dash")))
            fig.update_xaxes(tickformat=".0%")
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "Share of members contacted", "Share of lapsers reached", 380))
        with right, st.container(border=True):
            card_head("Can the probabilities be trusted?", "calibration_curve on held-out members: predicted risk "
                                                           "against the share who actually lapsed, in ten equal "
                                                           "groups. On the diagonal, a 20% score means 20%.")
            fig = go.Figure()
            for (nm, (frac, mean_p)), col, dash in zip(D["cal"].items(), [MODEL, INK], [None, "dot"]):
                fig.add_trace(go.Scatter(x=mean_p, y=frac, name=nm, mode="lines+markers",
                                         line=dict(color=col, width=2.5, dash=dash)))
            top = float(max(v[1].max() for v in D["cal"].values())) * 1.05
            fig.add_trace(go.Scatter(x=[0, top], y=[0, top], name="Perfect", line=dict(color=GREY, dash="dash")))
            fig.update_xaxes(tickformat=".0%")
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "Predicted lapse risk", "Actual lapse rate", 380))
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("What drives value", "permutation_importance: fall in held-out R² when a column is shuffled.")
            plot(importance_bars(H_FEATS, M["imp_value"]))
        with right, st.container(border=True):
            card_head("What drives lapse", "Fall in held-out ROC AUC when a column is shuffled.")
            plot(importance_bars(H_FEATS, M["imp_lapse"]))
        st.caption(f"Value MAE {aud(mean_absolute_error(y, D['v']['mean']))} against "
                   f"{aud(mean_absolute_error(y, te['premium_monthly'] * 36 * D['margin']))} for the premium rule.")

    elif step == "Predict":
        with st.container(border=True):
            c = st.columns(4)
            with c[0]:
                age = slider_box("Age", 18, 85, None, "lv_age")
            with c[1]:
                slider_box("Years with the fund", 0, 40, None, "lv_tenure")
            with c[2]:
                slider_box("Price increase this year (%)", 0.0, 8.0, None, "lv_rise", 0.1)
            with c[3]:
                slider_box("Extras claims, last 12 months", 0, 40, None, "lv_extras")
            c = st.columns(5)
            c[0].selectbox("Hospital cover", ["Gold", "Silver", "Bronze", "Basic", "None"], key="lv_tier")
            c[1].selectbox("Membership", ["Single", "Couple", "Family", "Single parent"], key="lv_memb")
            c[2].selectbox("Joined through", list(d["channel"].cat.categories), key="lv_channel")
            c[3].number_input("Hospital admissions, last 12 months", 0, 5, key="lv_adm")
            c[4].number_input("Complaints, last 12 months", 0, 3, key="lv_compl")
        row = clv_member(D)

        def score():
            ages = np.arange(18, 86)
            X = pd.concat([row] * len(ages), ignore_index=True).assign(
                age=ages, tenure_years=np.minimum(st.session_state["lv_tenure"], ages - 18))
            return ages, {k: m.predict(X) for k, m in M["value"].items()}, M["lapse"].predict_proba(X)[:, 1], \
                M["lapse_lr"].predict_proba(X)[:, 1]

        (ages, vals, pl, pl_lr), ms = timed(score)
        j = age - 18
        name, action, _ = QUADRANTS[(vals["mean"][j] >= D["v_thr"], pl[j] >= D["r_thr"])]
        kpis([("Three-year value", aud(vals["mean"][j]), f"80% range {aud(vals[0.1][j])} to {aud(vals[0.9][j])}"),
              ("Lapse risk, next 12 months", f"{pl[j]:.0%}",
               f"logistic says {pl_lr[j]:.0%} · portfolio {D['base_rate']:.1%}"),
              ("Action", name, action),
              ("Scored in", f"{ms:.0f} ms", "4 models × 68 ages")])
        with st.container(border=True):
            card_head("Three-year value by age", "This member at every age from 18 to 85. The premium stays the same "
                                                 "(community rating); expected claims do not.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ages, y=vals[0.9], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=ages, y=vals[0.1], fill="tonexty", fillcolor="rgba(58,123,213,.15)",
                                     line=dict(width=0), name="P10–P90"))
            fig.add_trace(go.Scatter(x=ages, y=vals["mean"], name="Expected value", line=dict(color=MODEL, width=3)))
            rule = float(row["premium_monthly"].iloc[0]) * 36 * D["margin"]
            fig.add_trace(go.Scatter(x=ages, y=np.full(len(ages), rule), name="Premium rule of thumb",
                                     line=dict(color=INK, dash="dot")))
            fig.add_hline(y=0, line_color="#9aa08c")
            fig.add_trace(marker(age, vals["mean"][j], "This member"))
            fig.update_yaxes(tickprefix="A$", tickformat=",.0f")
            plot(style(fig, "Age", "Discounted margin over three years", 420))

    elif step == "Act":
        row = clv_member(D)
        mv, mp = float(M["value"]["mean"].predict(row)[0]), float(M["lapse"].predict_proba(row)[0, 1])
        vx, vy = D["p"]["Gradient boosting"], D["v"]["mean"]
        quad = np.array([QUADRANTS[(v >= D["v_thr"], r >= D["r_thr"])][0] for v, r in zip(vy, vx)])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Value-risk grid", f"3,000 held-out members. Lines at twice the portfolio lapse rate and the "
                                         f"median value ({aud(D['v_thr'])}). The star is the member from Predict.")
            s = np.random.default_rng(0).choice(len(te), 3000, replace=False)
            fig = go.Figure()
            for qn, _, qc in QUADRANTS.values():
                m = quad[s] == qn
                fig.add_trace(go.Scattergl(x=vx[s][m], y=vy[s][m], mode="markers", name=qn,
                                           marker=dict(color=qc, size=5, opacity=.55)))
            fig.add_vline(x=D["r_thr"], line_color="#9aa08c", line_dash="dash")
            fig.add_hline(y=D["v_thr"], line_color="#9aa08c", line_dash="dash")
            fig.add_trace(go.Scatter(x=[mp], y=[mv], mode="markers", name="This member",
                                     marker=dict(color=INK, size=18, symbol="star", line=dict(color="white", width=1))))
            fig.update_xaxes(tickformat=".0%", range=[0, max(0.45, mp + .03)])
            fig.update_yaxes(tickprefix="A$", tickformat=",.0f", range=[-15000, 20000])
            plot(style(fig, "Lapse risk", "Expected three-year value", 440))
        with right, st.container(border=True):
            card_head("The playbook", "Held-out members in each corner, with what actually happened to them.")
            t = pd.DataFrame({"Action": quad, "lapsed": te["lapsed_12m"].to_numpy(),
                              "value": te["clv_3y"].to_numpy()}).groupby("Action").agg(
                Members=("value", "size"), Lapsed=("lapsed", "mean"), Value=("value", "mean"))
            t = t.reindex([q[0] for q in QUADRANTS.values()])
            t["What to do"] = [q[1] for q in QUADRANTS.values()]
            st.dataframe(t.reset_index(), hide_index=True, width="stretch", column_config={
                "Members": st.column_config.NumberColumn(format="%d"),
                "Lapsed": st.column_config.NumberColumn("Lapsed (actual)", format="percent"),
                "Value": st.column_config.NumberColumn("Avg value (actual)", format="A$%.0f")})
            st.caption("Protect is where a retention budget earns most: members who are both valuable and likely to "
                       "leave.")

    else:  # Deploy
        lapse = M["lapse"]
        deploy_step(
            "Lifetime value", "lifetime-value", lambda X: lapse.predict_proba(X[H_FEATS])[:, 1], D["tr"][H_FEATS],
            te[H_FEATS], "held-out members (a random split, so little drift is expected)",
            [("Purpose", "Rank members by risk of lapsing in the next 12 months, for retention"),
             ("Model", "HistGradientBoostingClassifier on raw categories, tuned with RandomizedSearchCV"),
             ("Output", "Probability of lapse; pairs with the three-year value model for the value-risk grid"),
             ("Trained on", f"{len(D['tr']):,} synthetic members at 30 June 2025"),
             ("Performance", f"Held-out ROC AUC {D['auc']['Gradient boosting']:.3f} vs "
                             f"{D['auc']['Logistic regression']:.3f} for logistic; Brier "
                             f"{D['brier']['Gradient boosting']:.4f}"),
             ("Limits", "Synthetic data; scores are for prioritising contact, not for pricing or eligibility"),
             ("Retrain", "Each renewal cycle, or when price rises or the channel mix move the inputs")],
            "a 3-point bigger price rise and half the app logins",
            lambda X: X.assign(price_increase_pct=X["price_increase_pct"] + 3,
                               app_logins_90d=(X["app_logins_90d"] / 2).round()),
            "artefact['lapse'].predict_proba(X)[:, 1]")
    walkthrough("Lifetime value", f"{len(d):,} synthetic members, 75% to train and 25% held out. Synthetic data, "
                                  "see make_synthetic_data.py; no real member's data.")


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


@st.cache_resource(show_spinner="Training the uplift models…")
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


def tab_upsell():
    story("Upsell")
    D = fit_upsell()
    M, d = D["M"], D["d"]
    keep(dict(up_parcels=90, up_growth=20, up_express=10, up_late=4, up_industry=d["industry"].cat.categories[0],
              up_platform=d["platform"].cat.categories[0], up_tickets=1, up_integrated=True, up_value=900, up_call=60))
    step = stepper("up_step", {
        "Data": "Every account, whether it was called (at random), and whether it signed within 90 days.",
        "Explore": "The call's effect differs by account: plain signing rates already show it.",
        "Features": "Randomisation is what makes uplift measurable: check it held, and decide how each column "
                    "reaches the models.",
        "Model": "Three learner designs compared at the same call budget: response, S-learner and T-learner.",
        "Evaluate": "Held-out accounts: uplift curves, segments against the truth, and whether sizes are right.",
        "Predict": "Describe an account: chance of signing with and without a call.",
        "Act": "Put a price on a call and a value on a contract: how many accounts to call, and which.",
        "Deploy": "Ship the two-model scorer: artefact, latency, model card, input contract and a drift monitor.",
    })
    up_name, resp_name = "Uplift model (T-learner)", "Response model"

    if step == "Data":
        called = d["offered"] == 1
        kpis([("Accounts", f"{len(d):,}", "small businesses on casual rates"),
              ("Called at random", f"{called.mean():.0%}", "Q4 2025 contract offer"),
              ("Signed when called", f"{d.loc[called, 'converted_90d'].mean():.1%}",
               f"not called {d.loc[~called, 'converted_90d'].mean():.1%}"),
              ("Average uplift", f"{D['ate'] * 100:+.1f} pts", "observed on the test split")])
        with st.container(border=True):
            card_head("A sample of the data", "true_uplift exists only because the data is synthetic; it is used to "
                                              "check the model, never to train it.")
            st.dataframe(d.sample(8, random_state=4), hide_index=True, width="stretch")

    elif step == "Explore":
        left, right = st.columns(2)
        for col, (by, band, order, title, cap) in zip([left, right], [
            ("parcels_per_month", "CASE WHEN parcels_per_month < 20 THEN '<20' WHEN parcels_per_month < 50 THEN '20–49' "
             "WHEN parcels_per_month < 150 THEN '50–149' WHEN parcels_per_month < 400 THEN '150–399' ELSE '400+' END",
             ["<20", "20–49", "50–149", "150–399", "400+"],
             "Signing rate by size", "The gap between called and not called is widest for mid-sized accounts."),
            ("support_tickets_90d", "CASE WHEN support_tickets_90d >= 3 THEN '3+' ELSE CAST(support_tickets_90d AS "
             "VARCHAR) END", ["0", "1", "2", "3+"],
             "Signing rate by support tickets", "Accounts with open problems sign less when called."),
        ]):
            with col, st.container(border=True):
                card_head(title, cap)
                g = sql(f"SELECT {band} AS band, avg(CAST(converted_90d AS INT)) FILTER (WHERE offered) AS called, "
                        f"avg(CAST(converted_90d AS INT)) FILTER (WHERE NOT offered) AS not_called "
                        f"FROM {pq('parcel_shippers')} GROUP BY ALL").set_index("band").reindex(order)
                fig = go.Figure()
                fig.add_trace(go.Bar(x=g.index, y=g["not_called"], name="Not called", marker_color="#a9c6ee"))
                fig.add_trace(go.Bar(x=g.index, y=g["called"], name="Called", marker_color=MODEL))
                fig.update_yaxes(tickformat=".0%")
                plot(style(fig, by.replace("_", " ").capitalize(), "Signed within 90 days", 380))
                duck_note(g, f"{len(d):,} accounts")

    elif step == "Features":
        left, right = st.columns([2, 3])
        with left, st.container(border=True):
            card_head("Choices that keep it honest")
            st.markdown(
                "- **Randomised treatment:** the call was assigned at random, so the two groups differ only by "
                "chance. Without that, uplift cannot be estimated honestly.\n"
                "- **Pre-campaign features only:** everything is measured before the call.\n"
                f"- **Held-out accounts:** {D['n_test']:,} (30%), stratified by arm and outcome.\n"
                "- **No encoding step:** industry, state and platform are pandas categories.")
        with right, st.container(border=True):
            card_head("Balance check", "Means of key features by arm. Close values say the randomisation held.")
            cols = ["parcels_per_month", "growth_yoy", "express_share", "integrated", "support_tickets_90d",
                    "late_delivery_rate"]
            b = d.groupby("offered")[cols].mean().T.rename(columns={0: "Not called", 1: "Called"})
            b["Difference"] = b["Called"] / b["Not called"] - 1
            st.dataframe(b.round(3), width="stretch",
                         column_config={"Difference": st.column_config.NumberColumn(format="percent")})
        with st.container(border=True):
            card_head("Feature roles", "How each column reaches the models. The treatment flag is a feature only in "
                                       "the S-learner; the T-learner splits on it instead.")
            st.dataframe(pd.DataFrame([
                (c, "category" if isinstance(d[c].dtype, pd.CategoricalDtype) else "number",
                 "native categories (categorical_features='from_dtype')" if isinstance(d[c].dtype, pd.CategoricalDtype)
                 else "used as is: trees need no scaling",
                 f"{d[c].nunique():,}") for c in U_FEATS] + [
                ("offered", "flag", "S-learner feature; T-learner splits the data on it", "2")],
                columns=["Feature", "Type", "How the models use it", "Distinct values"]),
                hide_index=True, width="stretch")

    elif step == "Model":
        L = D["learners"]
        kpis([("Called model", f"{M['arm_auc']['Called'].mean():.3f}", "ROC AUC, 3-fold CV on called accounts"),
              ("Not-called model", f"{M['arm_auc']['Not called'].mean():.3f}", "ROC AUC on the other arm"),
              ("T-learner, top 30%", f"{L['T-learner (two models)']:,.0f}", "extra signings on held-out accounts"),
              ("S-learner, top 30%", f"{L['S-learner (one model)']:,.0f}", "same budget, one model")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Learner designs, same call budget", "Extra contracts if the top 30% of held-out accounts were "
                                                           "called, ranked by each design. Random calling and the "
                                                           "true uplift (known only because the data is synthetic) "
                                                           "bracket them.")
            names = list(L)
            plot(candidate_bars(names, list(L.values()), [0] * len(L), "Extra signings, top 30% called",
                                fmt=",.0f", lower_is_better=False, height=360))
        with right, st.container(border=True):
            card_head("The designs")
            st.markdown(
                "- **Response model:** chance of signing when called. Finds sure things, not persuadables.\n"
                "- **S-learner:** one `HistGradientBoostingClassifier` with the call as a feature; uplift is the "
                "score with the flag on minus off.\n"
                "- **T-learner:** one model per arm (`clone`), uplift is the difference.\n"
                "- **The call:** both beat the response list by a similar margin, and here the S-learner edges "
                "ahead at 30%. The store keeps the T-learner because each arm model can be validated on its own "
                "with `cross_validate`, which makes it easier to monitor and explain.")

    elif step == "Evaluate":
        x, _, extra = D["curves"][up_name]
        k30 = int(0.3 * (len(x) - 1))
        kpis([("Extra signings, top 30%", f"{extra[k30]:,.0f}", "called by uplift score"),
              ("Response list, top 30%", f"{D['curves'][resp_name][2][k30]:,.0f}", "called by chance of signing"),
              ("Calling everyone", f"{extra[-1]:,.0f}", f"of {D['n_test']:,} held-out accounts"),
              ("Sleeping dogs", f"{D['seg_tab'].loc['Sleeping dog', 'size'] / D['seg_tab']['size'].sum():.0%}",
               "predicted to sign less if called")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Extra signings by how many accounts are called",
                      "Held-out accounts ranked by each score; measured from the randomised split.")
            fig = go.Figure()
            for (nm, (x, _, ex)), col, dash in zip(D["curves"].items(), [MODEL, INK, GOOD], [None, "dot", "dash"]):
                fig.add_trace(go.Scatter(x=x, y=ex, name=nm, line=dict(color=col, width=2.5, dash=dash)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, extra[-1]], name="Random", line=dict(color="#9aa08c", dash="dash")))
            fig.update_xaxes(tickformat=".0%")
            plot(style(fig, "Share of accounts called", "Extra contracts signed", 420))
        with right, st.container(border=True):
            s = D["seg_tab"]
            card_head("Do the segments hold up?", "Predicted segment against the true uplift from the generator.")
            fig = go.Figure(go.Bar(x=s.index, y=s["mean"], marker_color=list(U_SEGMENTS.values()),
                                   text=[f"{m * 100:+.1f} pts<br>{n / s['size'].sum():.0%}" for m, n in
                                         zip(s["mean"], s["size"])], textposition="outside"))
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "", "Average true uplift", 420, legend=False))
        with st.container(border=True):
            dec = D["deciles"]
            card_head("Is the predicted uplift the right size?", "Held-out accounts in ten groups by predicted "
                                                                 "uplift: predicted against observed (signing rate "
                                                                 "called minus not called in the group). Ranking can "
                                                                 "be right while sizes are off.")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=dec.index, y=dec["observed"], name="Observed uplift", marker_color="#a9c6ee"))
            fig.add_trace(go.Scatter(x=dec.index, y=dec["predicted"], name="Predicted uplift", mode="lines+markers",
                                     line=dict(color=MODEL, width=3)))
            fig.add_hline(y=0, line_color=GREY)
            fig.update_yaxes(tickformat="+.0%")
            plot(style(fig, "Group (1 = highest predicted uplift)", "Uplift in signing rate", 360))

    elif step == "Predict":
        with st.container(border=True):
            c = st.columns(4)
            with c[0]:
                parcels = slider_box("Parcels per month", 5, 800, None, "up_parcels", 5)
            with c[1]:
                slider_box("Growth on last year (%)", -50, 100, None, "up_growth")
            with c[2]:
                slider_box("Express share (%)", 0, 60, None, "up_express")
            with c[3]:
                slider_box("Late deliveries (%)", 0, 20, None, "up_late")
            c = st.columns(4)
            c[0].selectbox("Industry", list(d["industry"].cat.categories), key="up_industry")
            c[1].selectbox("Platform", list(d["platform"].cat.categories), key="up_platform")
            c[2].number_input("Support tickets, 90 days", 0, 10, key="up_tickets")
            c[3].toggle("Integrated with us", key="up_integrated")
        row = upsell_account(d)
        w, intl, express = (float(row[c].iloc[0]) for c in ["avg_weight_kg", "international_share", "express_share"])

        def score():
            grid = np.unique(np.round(np.geomspace(5, 800, 60) / 5) * 5)
            X = pd.concat([row] * len(grid), ignore_index=True).assign(parcels_per_month=grid)
            X["spend_12m"] = shipper_spend(grid, w, express, intl)
            return grid, M["not_called"].predict_proba(X)[:, 1], M["called"].predict_proba(X)[:, 1]

        (grid, g0, g1), ms = timed(score)
        j = int(np.argmin(np.abs(grid - parcels)))
        p0, p1 = float(g0[j]), float(g1[j])
        kpis([("Signs without a call", f"{p0:.0%}", "model trained on accounts not called"),
              ("Signs with a call", f"{p1:.0%}", "model trained on called accounts"),
              ("Uplift from the call", f"{(p1 - p0) * 100:+.1f} pts", str(upsell_segment(np.array([p0]),
                                                                                       np.array([p1 - p0]))[0])),
              ("Scored in", f"{ms:.0f} ms", f"2 models × {len(grid)} sizes")])
        with st.container(border=True):
            card_head("Where the call works", "This account at every size. The gap between the lines is the uplift.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=grid, y=g0, name="Not called", line=dict(color=INK, dash="dot")))
            fig.add_trace(go.Scatter(x=grid, y=g1, name="Called", fill="tonexty", fillcolor="rgba(58,123,213,.15)",
                                     line=dict(color=MODEL, width=3)))
            fig.add_trace(marker(grid[j], p1, "This account"))
            fig.update_xaxes(type="log")
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "Parcels per month (log)", "Probability of signing in 90 days", 430))

    elif step == "Act":
        with st.container(border=True):
            c = st.columns(2)
            with c[0]:
                value = slider_box("Margin per signed contract (A$)", 100, 3000, None, "up_value", 50)
            with c[1]:
                call = slider_box("Cost per call (A$)", 10, 200, None, "up_call", 5)
        profit = {k: (x, kk, extra * value - kk * call) for k, (x, kk, extra) in D["curves"].items()}
        best = {k: int(np.argmax(pr)) for k, (_, _, pr) in profit.items()}
        bu, br = best[up_name], best[resp_name]
        kpis([("Best campaign", f"Call the top {profit[up_name][0][bu]:.0%}", "ranked by uplift"),
              ("Profit, uplift list", aud(profit[up_name][2][bu]), f"{D['n_test']:,} held-out accounts"),
              ("Profit, response list", aud(profit[resp_name][2][br]),
               f"best at the top {profit[resp_name][0][br]:.0%}"),
              ("Calling everyone", aud(profit[up_name][2][-1]), "sleeping dogs included")])
        with st.container(border=True):
            card_head("Campaign profit by how many accounts are called",
                      f"Extra contracts × {aud(value)} margin, less {aud(call)} per call.")
            fig = go.Figure()
            for (nm, (x, _, pr)), col, dash in zip(profit.items(), [MODEL, INK, GOOD], [None, "dot", "dash"]):
                fig.add_trace(go.Scatter(x=x, y=pr, name=nm, line=dict(color=col, width=2.5, dash=dash)))
            x, _, pr = profit[up_name]
            fig.add_trace(marker(x[bu], pr[bu], "Best uplift campaign"))
            fig.add_hline(y=0, line_color="#9aa08c")
            fig.update_xaxes(tickformat=".0%")
            fig.update_yaxes(tickprefix="A$", tickformat=",.0f")
            plot(style(fig, "Share of accounts called", "Profit", 420))
    else:  # Deploy
        called, not_called = M["called"], M["not_called"]
        deploy_step(
            "Upsell", "upsell",
            lambda X: called.predict_proba(X[U_FEATS])[:, 1] - not_called.predict_proba(X[U_FEATS])[:, 1],
            D["tr"][U_FEATS], D["te"][U_FEATS], "held-out accounts (a random split, so little drift is expected)",
            [("Purpose", "Rank accounts by how much a sales call changes their chance of signing"),
             ("Model", "T-learner: two HistGradientBoostingClassifiers, one per arm of a randomised campaign"),
             ("Output", "Uplift in the probability of signing within 90 days (can be negative)"),
             ("Trained on", f"{len(D['tr']):,} synthetic accounts from the Q4 2025 campaign"),
             ("Performance", f"Top 30% by uplift: {D['learners']['T-learner (two models)']:,.0f} extra contracts vs "
                             f"{D['learners']['Response model']:,.0f} for the response list"),
             ("Limits", "Valid only for the offer that was tested; a new offer needs a new randomised test"),
             ("Retrain", "After every campaign, keeping a random hold-out group so uplift stays measurable")],
            "30% more parcels and one more support ticket per account",
            lambda X: X.assign(parcels_per_month=(X["parcels_per_month"] * 1.3).round(),
                               support_tickets_90d=X["support_tickets_90d"] + 1),
            "artefact['called'].predict_proba(X)[:, 1] - artefact['not_called'].predict_proba(X)[:, 1]")
    walkthrough("Upsell", f"{len(d):,} synthetic accounts, 70% to train and 30% held out; half of each were called at "
                          f"random. Observed campaign effect on test {D['ate'] * 100:+.1f} pts (true average "
                          f"{D['true_ate'] * 100:+.1f} pts).")


def upsell_account(d) -> pd.DataFrame:
    """A typical account (medians, most common categories) with the Predict controls applied."""
    ss = st.session_state
    row = d[U_FEATS].iloc[[0]].copy()
    for col in U_FEATS:
        if isinstance(d[col].dtype, pd.CategoricalDtype):
            row[col] = pd.Categorical([d[col].mode().iat[0]], categories=d[col].cat.categories)
        else:
            row[col] = d[col].median()
    row["industry"] = pd.Categorical([ss["up_industry"]], categories=d["industry"].cat.categories)
    row["platform"] = pd.Categorical([ss["up_platform"]], categories=d["platform"].cat.categories)
    return row.assign(parcels_per_month=ss["up_parcels"], growth_yoy=ss["up_growth"] / 100,
                      express_share=ss["up_express"] / 100, late_delivery_rate=ss["up_late"] / 100,
                      support_tickets_90d=ss["up_tickets"], integrated=int(ss["up_integrated"]))


# ==========================================================================
# START HERE and VERSIONS
# ==========================================================================
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _goto(name):
    st.session_state["desk_tab"] = name


def tab_start():
    st.markdown(
        '<div class="badge">Head of Data &amp; Analytics · Data strategy · AI/ML · Customer intelligence</div>'
        '<div class="hero">Machine learning, from question to production</div>'
        '<div class="hero-sub">Four problems I have worked on as a data leader, from travel, transport, health '
        'insurance and logistics, each rebuilt end to end in the same eight steps a real project follows. Every '
        'model has a baseline to beat, is validated the way it would be used, re-scores live as you move the '
        'controls, and ends with what it takes to ship it.</div>', unsafe_allow_html=True)
    flow = [("Data", "What is known, when"), ("Explore", "Patterns first, with DuckDB"),
            ("Features", "Engineered inside pipelines"), ("Model", "Baselines, candidates, search"),
            ("Evaluate", "Held-out, the way it is used"), ("Predict", "Score live"),
            ("Act", "Turn scores into decisions"), ("Deploy", "Artefact, contract, drift")]
    for i, (col, (title, body)) in enumerate(zip(st.columns(8), flow), 1):
        col.markdown(f'<div class="kpi"><div class="step"><div class="step-n">{i}</div><div><b>{title}</b><br>'
                     f'<span>{body}</span></div></div></div>', unsafe_allow_html=True)
    st.markdown("")
    lifecycle = [
        ("Feature engineering", "Leakage rules, periodic splines, adstock and ratio targets, TargetEncoder with "
                                "cross-fitting, one-hot and imputation inside pipelines, mutual-information "
                                "screening."),
        ("Model development", "A Dummy floor for every problem, candidates compared on the same folds, "
                              "RandomizedSearchCV, learning curves and learner designs for uplift."),
        ("Evaluation", "Time-series backtests, next-month tests, calibration curves and Brier scores, pinball "
                       "loss, conformal coverage, uplift curves against the truth."),
        ("Deployment", "Versioned joblib artefacts, load time and latency, a model card, an input contract, a "
                       "PSI drift monitor and a FastAPI service to copy."),
    ]
    for col, (title, body) in zip(st.columns(4), lifecycle):
        with col, st.container(border=True):
            st.markdown(f'<div class="eyebrow">{title}</div><div class="card-cap" style="margin-top:.3rem">{body}'
                        '</div>', unsafe_allow_html=True)
    names = list(USE_CASES)
    for row in (names[:2], names[2:4]):
        for col, name in zip(st.columns(2), row):
            meta = USE_CASES[name]
            with col, st.container(border=True):
                st.markdown(
                    f'<div class="eyebrow">{meta["industry"]}<span class="task">{meta["task"]}</span></div>'
                    f'<div class="card-title" style="margin-top:.3rem">{meta["question"]}</div>'
                    f'<div class="card-cap">{meta["why"]}</div>'
                    + (f'<div class="practice"><b>From practice.</b> {meta["practice"]}</div>'
                       if meta.get("practice") else ""), unsafe_allow_html=True)
                chips(meta["tools"][:4])
                st.button(f"Open {name} →", key=f"go_{name}", on_click=_goto, args=(name,))
    with st.container(border=True):
        card_head("The scikit-learn toolkit in the store", "Which estimators, transformers, splitters and metrics "
                                                            "each walkthrough uses.")
        rows = {}
        for name, meta in USE_CASES.items():
            for path, _ in meta["tools"]:
                rows.setdefault(path, set()).add(name)
        table = pd.DataFrame([{"Module": p.split(".")[1], "Tool": p.rsplit(".", 1)[1],
                               **{n: "●" if n in used else "" for n in USE_CASES}} for p, used in rows.items()]
                             ).sort_values(["Module", "Tool"])
        st.dataframe(table, hide_index=True, width="stretch", height=38 + 35 * len(table))
    with st.container(border=True):
        card_head("How the store runs")
        st.markdown(
            "The Trips tab downloads NYC taxi data the first time it is opened; the other three read parquet files "
            "committed in `data/synthetic`. Explore charts are aggregated by DuckDB straight from those parquet "
            "files (all 3.5 million January taxi trips in well under a second). Each tab trains its models once and "
            "saves "
            "them to `data/cache` with joblib, the pattern of training offline and loading at start. After that a "
            "tab opens in seconds and every control re-scores the saved models in well under a second. The "
            "**Versions** tab lists the environment, the data sources and their licences, and what is cached.")


def tab_versions():
    import plotly
    import scipy

    with st.container(border=True):
        card_head("Environment", "What the store is running on right now.")
        st.dataframe(pd.DataFrame({
            "Package": ["Python", "scikit-learn", "numpy", "scipy", "pandas", "duckdb", "streamlit", "plotly"],
            "Version": [platform.python_version(), SK_VERSION, np.__version__, scipy.__version__, pd.__version__,
                        duckdb.__version__, st.__version__, plotly.__version__],
        }), hide_index=True, width="stretch")
    with st.container(border=True):
        card_head("Recent scikit-learn features on show")
        st.dataframe(pd.DataFrame([
            ("1.0", "SplineTransformer(extrapolation='periodic')", "Forecasting"),
            ("1.4", "HistGradientBoosting categorical_features='from_dtype'", "Lifetime value, Upsell"),
            ("1.3", "TargetEncoder", "Trips"),
            ("1.1", "HistGradientBoostingRegressor(loss='quantile')", "Forecasting, Trips, Lifetime value"),
            ("1.0", "get_feature_names_out on pipelines", "Forecasting, Lifetime value"),
            ("0.24", "RandomizedSearchCV with several metrics, refit on one", "Lifetime value"),
        ], columns=["Since", "Feature", "Used in"]), hide_index=True, width="stretch")
    with st.container(border=True):
        card_head("Data sources")
        st.dataframe(pd.DataFrame([
            ("Forecasting", "Synthetic TravelBooker bookings (fictional company), make_synthetic_data.py",
             "Synthetic, this repo", None),
            ("Trips", "NYC Taxi and Limousine Commission trip records", "NYC open data",
             "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"),
            ("Lifetime value", "Synthetic health fund members, make_synthetic_data.py", "Synthetic, this repo", None),
            ("Upsell", "Synthetic parcel shippers and campaign, make_synthetic_data.py", "Synthetic, this repo", None),
        ], columns=["Tab", "Dataset", "Licence", "Link"]), hide_index=True, width="stretch",
            column_config={"Link": st.column_config.LinkColumn()})
    with st.container(border=True):
        card_head("Models in this session", "Models train the first time a tab is opened and are saved to "
                                            "data/cache; later runs load them from disk.")
        log = fit_log()
        rows = [(n, f"{log[n][0]:,}", f"{log[n][1]:.0f} s", log[n][2]) if n in log
                else (n, "-", "-", "open the tab to load") for n in USE_CASES]
        st.dataframe(pd.DataFrame(rows, columns=["Tab", "Rows", "Training time (first run)", "Data"]),
                     hide_index=True, width="stretch")
        cached = sorted(p.name for p in CACHE.glob("*.joblib"))
        st.caption("Cached models: " + (", ".join(cached) if cached else "none yet"))
        if st.button("Delete cached models (they retrain on next open)"):
            for p in CACHE.glob("*.joblib"):
                p.unlink()
            st.cache_resource.clear()
            st.rerun()


# --------------------------------------------------------------------------
# Layout: lazy tabs, so only the open tab loads its data and models
# --------------------------------------------------------------------------
st.markdown(
    '<div class="brand"><div class="brand-left"><div class="brand-tile">ML</div><div>'
    '<div class="brand-word">ML Store</div>'
    f'<div class="brand-sub">Applied machine learning with scikit-learn {SK_VERSION}: four problems from my career, '
    'built end to end</div></div></div>'
    '<div class="brand-right"><div><div class="brand-name">Conor Curley</div>'
    '<div class="brand-role">Head of Data &amp; Analytics</div></div>'
    '<div class="brand-links"><a href="https://www.linkedin.com/in/ccurleyds" target="_blank">LinkedIn</a>'
    '<a href="https://github.com/ConorCurleyIrl" target="_blank">GitHub</a></div></div></div>',
    unsafe_allow_html=True)
TABS = {"Start here": tab_start, "Forecasting": tab_forecast,
        "Trips": tab_trips, "Lifetime value": tab_clv, "Upsell": tab_upsell, "Versions": tab_versions}
containers = st.tabs(list(TABS), default="Start here", key="desk_tab", on_change="rerun")
for container, fn in zip(containers, TABS.values()):
    if container.open:
        with container:
            fn()

"""The Value Case: machine learning that moves business measures, built with scikit-learn.

Two problems and six worked cases in one Streamlit file. Problem 1: aligning to the levers that drive value.
Problem 2: improving those levers with data and ML. Each is told two ways: an executive view (frame the decision,
act on the scores, measure the value against a control) and a practitioner view that adds the full build
(data, explore, features, model, evaluate, predict, deploy). Every case opens with its value at stake a year
against today's baseline, with the assumptions set out. The levers page ranks the six against ideas that
were turned down. One case is on real public data and five on realistic synthetic data generated in this
repo (company names are fictional).

Run with:  python app.py
     (starts Streamlit from this folder, so .streamlit/config.toml applies the
      PathSense theme), or  cd here && streamlit run app.py

The Trips data is downloaded on first use into ./data/raw (about 120 MB); the
synthetic datasets are committed in ./data/synthetic. Models are trained once and
saved to ./data/cache with joblib, so the second visit to a tab is instant.
Needs Python 3.12+ and scikit-learn 1.10+.

Sources: NYC TLC trip records. Synthetic: data/synthetic/*.parquet from
make_synthetic_data.py.
"""

from __future__ import annotations

import json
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

    if not runtime.exists():  # plain `python app.py`: relaunch under Streamlit with the theme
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
from plotly.subplots import make_subplots
import sklearn
import streamlit as st
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import (
    ColumnTransformer,
    make_column_selector,
    make_column_transformer,
)
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge, RidgeCV
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    mean_pinball_loss,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    RandomizedSearchCV,
    ShuffleSplit,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_predict,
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
st.set_page_config(page_title="The Value Case", page_icon="🟧", layout="wide", initial_sidebar_state="collapsed")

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
.st-key-mainnav [data-testid="stButtonGroup"] {{ background:{CREAM}; border-radius:12px; padding:4px;
          box-shadow:4px 4px 0 {SHADOW}; }}
.st-key-mainnav [data-testid="stButtonGroup"] button {{ min-height:46px; }}
.st-key-mainnav [data-testid="stButtonGroup"] button p {{ font-size:1rem; }}
.st-key-mainnav [data-testid="stButtonGroup"] button[aria-checked="true"] {{ background:{INK} !important; }}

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
.kpi-value.txt {{ font-family:Inter,system-ui,sans-serif; font-size:15px; font-weight:650; line-height:1.3; margin:.2rem 0; }}
.lens-note {{ font-size:13.5px; color:{MOSS}; }}
.section-h {{ font-family:"Pixelify Sans",system-ui,sans-serif; font-size:22px; font-weight:600; color:{INK}; margin:1.4rem 0 .6rem 0; }}
.worth {{ color:{ACCENT}; }}
.finding {{ background:{PAPER}; border:2px solid {OUTLINE}; border-radius:10px; padding:.7rem 1rem;
           margin:.15rem 0 1rem 0; font-size:16px; color:{INK}; line-height:1.5; box-shadow:3px 3px 0 {SHADOW}; }}
.finding-label {{ display:block; font-size:11.5px; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
                 color:{ACCENT}; margin-bottom:.15rem; }}
abbr[title] {{ text-decoration:underline dotted {ACCENT}; text-underline-offset:3px; cursor:help; }}
.assume {{ margin-top:.7rem; font-size:13.5px; color:{INK}; }}
.assume-h {{ font-weight:650; }}
.assume-h span {{ font-weight:400; color:{GREY}; }}
.assume ul {{ columns:2; column-gap:2rem; margin:.25rem 0 0 1.1rem; padding:0; }}
.assume li {{ margin-bottom:.2rem; break-inside:avoid; }}
.ptable {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
.ptable th {{ text-align:left; color:{GREY}; font-size:12.5px; font-weight:600; padding:.4rem .5rem;
             border-bottom:2px solid {OUTLINE}; }}
.ptable td {{ padding:.55rem .5rem; border-bottom:2px solid {REED}; vertical-align:top; color:{MOSS}; }}
.ptable td b {{ color:{INK}; }}
.ptable td:nth-child(2), .ptable td:nth-child(3), .ptable td:nth-child(4) {{ white-space:nowrap; }}
.tag {{ display:inline-block; font-size:11px; font-weight:700; border-radius:6px; padding:0 .4rem; margin-top:.2rem; }}
.tag.built {{ background:{CONE}; color:white; }}
.tag.declined {{ background:{REED}; color:{INK}; }}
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
.dots {{ margin:.25rem 0 .35rem 0; }}
.dot {{ display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:4px; border:2px solid {OUTLINE}; background:{PAPER}; }}
.dot.on {{ background:{CONE}; }}
.lever.top .card-title {{ color:{ACCENT}; }}
.ptable.matrix td, .ptable.matrix th {{ white-space:nowrap; text-align:center; }}
.ptable.matrix td:first-child, .ptable.matrix th:first-child {{ text-align:left; }}
.problem {{ font-size:15px; color:{MOSS}; line-height:1.55; }}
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
        task="Driver-based planning forecast",
        question="What will our flight bookings and margin be next financial year, and what drives them?",
        why="The annual bookings forecast is an input to almost every other plan: contact-centre rosters, pricing, "
            "budgets and targets, the marketing calendar, and how the business reacts when the market moves. A "
            "single number cannot say why it will happen, so it cannot say what to do when it doesn't.",
        data="Five financial years of daily flight bookings at TravelBooker, a fictional Australian online travel "
             "agent, split into new, returning and recovered customers; paid search, brand and discount spend; "
             "airfares; route openings and closures; the active customer base; hotel, insurance and car hire "
             "attachments; and the FY27 plan inputs.",
        synthetic="TravelBooker is a fictional online travel agent. Bookings are generated by "
                  "make_synthetic_data.py; they are not any company's data.",
        practice="A driver-based forecast is how Finance and Marketing agree a plan: each lever has an expected "
                 "contribution, so when the year goes off plan the variance says which lever, or which market "
                 "change, caused it. A good forecast lands within a few percent on the 12-month total; single "
                 "months are noisier.",
        tools=[T("sklearn.linear_model.PoissonRegressor"), T("sklearn.preprocessing.SplineTransformer"),
               T("sklearn.compose.ColumnTransformer"), T("sklearn.preprocessing.FunctionTransformer"),
               T("sklearn.model_selection.GridSearchCV"), T("sklearn.linear_model.Ridge"),
               T("sklearn.ensemble.HistGradientBoostingRegressor"),
               T("sklearn.metrics.mean_absolute_percentage_error")],
        try_this=[
            "On <b>Act</b>, cut brand by 50% and move it to paid search: bookings barely move this year, but "
            "returning customers start to thin.",
            "Raise <b>airfares</b> by 5 points and watch new customers fall faster than returning ones.",
            "Turn off the <b>route changes</b> to see how much of FY27's growth depends on supply.",
        ],
        steps=[
            ("Frame it", "Topline: FY27 flight bookings and margin by month. Seven questions build it: base, "
                         "incremental from marketing and discounts, price pressure, supply, initiatives, "
                         "attachments and margin."),
            ("One additive model", "A <code>PoissonRegressor</code> per customer type, with periodic "
                                   "<code>SplineTransformer</code> seasonality, log spend for diminishing returns, "
                                   "brand carry-over, and fare and route elasticities. Additive on the log scale, "
                                   "so the forecast splits exactly by driver."),
            ("Backtest like a budget", "Plan FY24, FY25 and FY26 with only the years before each. Score the "
                                       "12-month total, which is what the budget is set on, and each month."),
            ("Check the accuracy", "Boosting on the additive model's residuals is the accuracy check: if it "
                                   "helped a lot, the drivers would be missing something."),
            ("Hand it on", "The bridge, the scenario planner and the monthly targets go to Finance, Marketing, "
                           "Pricing and the contact centre."),
        ],
        code='''\
drivers = make_column_transformer(
    (SplineTransformer(n_knots=13, extrapolation="periodic"), ["doy"]),     # Q1 seasonality
    (OneHotEncoder(drop="first"), ["dow", "sale"]),                          # Q1 calendar
    ("passthrough", ["t", "public_holiday", "school_holidays", "pay_later"]),
    (FunctionTransformer(np.log), ["active_customers_k"]),                   # Q1 customer base
    (FunctionTransformer(np.log1p), ["paid_search_k", "discount_k"]),        # Q2 diminishing returns
    (StandardScaler(with_mean=False), ["brand_adstock"]),                    # Q2 brand, with carry-over
    (FunctionTransformer(np.log), ["fare_index", "route_index"]))            # Q3 price, Q4 supply
models = {seg: make_pipeline(drivers, PoissonRegressor(solver="newton-cholesky")).fit(X, df[f"{seg}_bookings"])
          for seg in ("new", "returning", "recovered")}

# additive on the log scale: switch a driver off and the drop is exactly its contribution
base = sum(m.predict(X_fy27.assign(paid_search_k=0, discount_k=0, brand_adstock=0)) for m in models.values())''',
    ),
    "Trips": dict(
        industry="Transportation",
        task="Regression with high-cardinality categories",
        question="Promise New York riders a trip time they can trust",
        why="Riders cancel and complain when a trip runs longer than promised, and a cautious quote loses the "
            "booking. The promise is made before pickup, from the route and the clock alone; with 260 zones most "
            "routes have few trips, the classic case for target encoding. The same problem is a parcel delivery "
            "window or a contact-centre wait time.",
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
        question="Which business customers will sign only if we call them?",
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
    "Lifetime value": "Built a Customer 360: 4 million customers, 200+ indicators including lifecycle, RFM and "
                      "value metrics. Earlier, CLTV models across 1M+ customers at PTSB.",
    "Upsell": "Built upsell and churn propensity models at Sky Ireland, with a 20–30% sales lift in campaign periods.",
}.items():
    USE_CASES[_name]["practice"] = _practice
USE_CASES["Lifetime value"]["synthetic"] = ("Members are generated by make_synthetic_data.py to follow the Australian "
                                            "private health market. No real member's data.")
USE_CASES["Upsell"]["synthetic"] = ("The parcel carrier, its accounts and the campaign are generated by "
                                    "make_synthetic_data.py. No real customer's data.")


# --------------------------------------------------------------------------
# The executive brief: the decision, its owner, the measure, the value, and how it is proven after launch
# --------------------------------------------------------------------------
STORY_NEW = {
    "Pricing": dict(
        industry="Grocery",
        task="Price elasticity (double ML)",
        question="How much can we change a price before shoppers walk?",
        why="Price is the strongest margin lever a retailer has, and the easiest to get wrong from data. Prices are "
            "cut when demand is already high and set higher where shoppers spend more, so the history mixes the "
            "effect of price with everything that drove it. A model that forecasts sales well can still get the "
            "effect of price badly wrong.",
        data="Two years of weekly unit sales for 48 products in six categories across 40 stores of Harvest Lane, a "
             "fictional Australian grocery chain: shelf and regular prices, promotions and their depth, displays, "
             "unit costs, a competitor price index, holidays and store affluence and size.",
        synthetic="Harvest Lane is a fictional grocery chain. Sales are generated by make_synthetic_data.py with a "
                  "known elasticity per product, so the estimates can be checked against the truth.",
        tools=[T("sklearn.ensemble.HistGradientBoostingRegressor"), T("sklearn.model_selection.cross_val_predict"),
               T("sklearn.model_selection.GroupKFold"), T("sklearn.linear_model.LinearRegression")],
        try_this=[
            "On <b>Model</b>, compare the predictive model's elasticities with the truth: accurate on sales, wrong "
            "on price.",
            "On <b>Act</b>, widen the guardrail to 20% and watch naive pricing lose margin on premium lines.",
            "On <b>Predict</b>, pick a staple and raise its price 10%: volume barely moves.",
        ],
        steps=[
            ("Frame it", "The decision is the regular price at each review. The number it needs is the elasticity: "
                         "% change in units for a 1% change in price, by category and product."),
            ("Name the confounders", "Everything that moves both price and demand: season, holidays, displays, "
                                     "costs, competitor prices, the store."),
            ("Cross-fit two models", "<code>HistGradientBoostingRegressor</code> predicts units and price from the "
                                     "controls, out of fold with <code>GroupKFold</code> on weeks."),
            ("Regress the residuals", "What is left of units against what is left of price. The slope is the "
                                      "elasticity, with a standard error."),
            ("Price inside a guardrail", "The margin-maximising price for each product, within ±5%, then a store "
                                         "price test before the chain moves."),
        ],
        code='''\
X = df[["store", "product", "woy", "holiday", "display", "cost_index", "competitor_index", ...]]
boost = HistGradientBoostingRegressor(categorical_features="from_dtype")
cv = GroupKFold(n_splits=3)                     # hold out whole weeks

# double machine learning: remove what the controls explain from both units and price
units_left = np.log1p(df.units) - cross_val_predict(boost, X, np.log1p(df.units), cv=cv, groups=df.week)
price_left = np.log(df.price) - cross_val_predict(boost, X, np.log(df.price), cv=cv, groups=df.week)

# the elasticity is the slope of one on the other
elasticity = LinearRegression(fit_intercept=False).fit(price_left.to_frame(), units_left).coef_[0]''',
    ),
    "Incrementality": dict(
        industry="Travel",
        task="Geo experiment, synthetic control",
        question="How many bookings does brand-keyword search really add?",
        why="Ad platforms credit themselves with every booking that clicked an ad. For people searching our own "
            "name, most would have booked anyway. Only switching the spend off somewhere, and comparing with what "
            "would have happened, measures what it adds. The same method checks every lever in the Forecasting "
            "plan.",
        data="Daily bookings in 40 Australian regions at TravelBooker, a fictional online travel agent, from "
             "October 2025 to April 2026, with brand-search spend and last-click credited bookings. From 2 March "
             "2026, for eight weeks, brand-keyword search was off in 12 regions chosen at random within size bands.",
        synthetic="TravelBooker is a fictional online travel agent. Regional bookings are generated by "
                  "make_synthetic_data.py with a known effect of brand search (1.5% of bookings).",
        tools=[T("sklearn.linear_model.RidgeCV"), T("sklearn.model_selection.TimeSeriesSplit")],
        try_this=[
            "On <b>Explore</b>, see the raw comparison say the treated regions booked more: a size difference, not "
            "an effect.",
            "On <b>Act</b>, set brand bidding kept to 0% and the margin to A$30: is the cut still right at the "
            "pessimistic end?",
            "On <b>Measure</b>, find the shortest test that would detect this effect with 18 regions.",
        ],
        steps=[
            ("Design first", "Randomise regions within size bands, fix the length from a power analysis, and "
                             "agree the decision each result leads to before the test starts."),
            ("Learn the relationship", "<code>RidgeCV</code> predicts the treated regions' bookings from the "
                                       "control regions on the months before the test, with "
                                       "<code>TimeSeriesSplit</code> choosing the penalty."),
            ("Predict the counterfactual", "Run the model through the test weeks: bookings the treated regions "
                                           "would have had with brand search on."),
            ("Test against noise", "Placebo tests: the same analysis on fake treated groups among the controls. "
                                   "The real effect must stand out from them."),
            ("Turn it into a budget", "Return per dollar measured, not claimed; the decision checked across the "
                                      "estimate's range."),
        ],
        code='''\
bookings = df.pivot(index="date", columns="region", values="bookings")
y, X = np.log(bookings[treated].sum(axis=1)), np.log(bookings[controls])
before = bookings.index < "2026-03-02"

model = RidgeCV(alphas=np.logspace(-2, 3, 20), cv=TimeSeriesSplit(n_splits=5)).fit(X[before], y[before])
counterfactual = np.exp(model.predict(X[~before]))
effect = np.exp(y[~before]).sum() / counterfactual.sum() - 1

# placebo: the same analysis on fake treated groups drawn from the controls
placebo = [run(fake=rng.choice(controls, 12, replace=False)) for _ in range(120)]''',
    ),
}
USE_CASES.update(STORY_NEW)

CASE_ORDER = ["Upsell", "Lifetime value", "Pricing", "Incrementality", "Forecasting", "Trips"]
BRIEF = {
    "Upsell": dict(
        frame_finding="Ask whose decision a call changes, not who will buy. That is what makes a call worth its cost.",
        measure_finding="Keep 10% of every call list uncalled, chosen at random. The gap in signing rates is the value.",
        lever="Revenue from existing accounts",
        decision="Which business accounts the sales team calls in the next campaign, and how many",
        owner="Head of Business Sales",
        measure="Extra contracts per 100 calls, against a random hold-out",
        baseline="The usual propensity list: call the accounts most likely to buy",
        value="Margin on the contracts a call actually wins, less the cost of every call made",
        chosen="Sales capacity is fixed, so the question is not who will buy but whose decision a call changes. "
               "Propensity lists look accurate and spend most calls on accounts that would sign anyway.",
        said_no="A bigger propensity model with more features: it would rank the same sure things higher.",
        without_ml="Call the largest accounts first. Easy to explain; the profit curve shows what it leaves behind.",
        llm="The question is causal and the evidence is a randomised campaign; a language model cannot estimate "
            "that effect. It can draft the call brief once the list exists.",
        risks="Uplift holds only for the offer that was tested. Sleeping dogs sign less when called, so the list "
              "must leave them out.",
        proof="Keep 10% of every call list uncalled, chosen at random. Value = signing rate of called accounts "
              "minus that of the hold-out, times margin, less the cost of the calls.",
        kpi="Extra contracts per 100 calls; campaign profit against the response-list plan",
        leading="Calls connected and offers accepted in the first 14 days",
        health="Arm-model AUC on the latest campaign; uplift still falling from the top decile to the bottom",
        cadence="Readout two weeks after each campaign; quarterly review with Sales",
        kill="Two campaigns in a row where extra contracts per call fall below the response list's",
        run="Retrained after each campaign; scores pushed to the CRM call list",
    ),
    "Lifetime value": dict(
        frame_finding="Spend the retention budget on members who are both valuable and likely to leave.",
        measure_finding="Hold back 10% of the Protect list each renewal cycle and compare who stays.",
        lever="Retention and lifetime margin",
        decision="Which members get a retention call and a cover review before renewal",
        owner="Chief Customer Officer",
        measure="Value-weighted retention, against a random hold-out",
        baseline="An untargeted offer: the same budget spread evenly",
        value="Three-year value kept from members who would have left, less the cost of each offer",
        chosen="A churn score alone sends the budget to members who cost the fund money. Pairing lapse risk with "
               "value points it at the members worth keeping.",
        said_no="Risk-based pricing: Australian health insurance is community rated, so it is not allowed.",
        without_ml="Call everyone facing a large price rise. It reaches some of the right members and many of the "
                   "wrong ones.",
        llm="The inputs are tabular and the outcome is a lapse the fund can count; gradient boosting is cheaper "
            "and auditable. A language model could help summarise call notes for the retention team.",
        risks="Scores must not touch price, eligibility or claims. Older members score as low value, so the list "
              "is checked by age band before use.",
        proof="Hold back 10% of the Protect list each renewal cycle. Value = lapse rate of the hold-out minus that "
              "of contacted members, times their expected three-year value, less offer cost.",
        kpi="Value-weighted retention of the Protect group against the hold-out",
        leading="Calls completed and cover reviews booked before the renewal date",
        health="ROC AUC and calibration by age band and state each cycle; drift on price rise and app use",
        cadence="Monthly during the renewal season; annual review with the Risk and Compliance committee",
        kill="Hold-out lapse equal to contacted lapse for two cycles, or any use outside retention service",
        run="Scored each renewal cycle; list delivered to the retention team queue",
    ),
    "Forecasting": dict(
        frame_finding="The annual bookings forecast is an input to other decisions. Built from its drivers, it also "
                      "says what each lever should deliver.",
        measure_finding="Each month, compare actual against plan and split the gap by driver: which lever, or which "
                        "market change, moved it.",
        lever="Business performance: budgets, targets and the marketing plan",
        decision="The FY27 bookings and margin plan, how the marketing and discount budget is split, and what each "
                 "lever is expected to deliver",
        owner="CFO and CMO",
        measure="12-month bookings error, and contribution after marketing",
        baseline="Last year plus growth: one number, with no drivers behind it",
        value="A plan the business can steer by: targets per lever, a budget split that earns more, and variances "
              "that say what to change",
        chosen="Rostering, pricing, budgets, the marketing calendar and targets all start from this forecast. "
               "Splitting it by driver turns one number into expectations each team can be held to.",
        said_no="A forecast that is a black box. Gradient boosting is barely more accurate here and cannot be "
                "split into drivers that add up, so Finance could not reconcile it.",
        without_ml="Last year plus growth. It is the baseline here: fine in a calm year, silent on why.",
        llm="Daily bookings with a planned calendar are a forecasting problem; a language model adds cost and no "
            "accuracy. It can draft the monthly variance commentary from the bridge.",
        risks="Lever effects estimated from history are correlated with each other and with the season. A spend "
              "hold-out or regional test confirms them before large budget moves. Initiatives are assumptions.",
        proof="Monthly plan-against-actual, split by driver. Before moving budget, a spend hold-out in some regions "
              "tests the lever estimate.",
        kpi="12-month bookings and margin against plan; contribution after marketing",
        leading="Monthly bookings against plan by customer type; lever spend against plan",
        health="Backtest error on the 12-month total; drift on fares, routes and spend inputs",
        cadence="Monthly with Finance and Marketing; re-plan each quarter",
        kill="Two quarters in which it does no better than last year plus growth on the 12-month total",
        run="Retrained monthly with actuals; plan and bridge published to the finance planning tool",
    ),
    "Trips": dict(
        frame_finding="Promise a time riders can trust. Quoting the median leaves about half of them waiting longer.",
        measure_finding="Run a two-week A/B test and count late rides, cancellations and support contacts.",
        lever="Customer experience and cancellations",
        decision="Which pickup-to-dropoff time the app promises the rider before the trip",
        owner="Head of Rider Product",
        measure="Rides 5+ minutes later than promised",
        baseline="Last month's median time for the route: the lookup table most teams start with",
        value="Fewer badly late rides, each of which costs a support contact, a credit or a lost rider",
        chosen="A promise the rider can trust drives cancellations, complaints and repeat use. The same problem is "
               "a delivery window for a parcel carrier or a wait time for a contact centre.",
        said_no="Live traffic and weather feeds in the first release: expensive to run, and the route and the "
                "clock already explain most of the error.",
        without_ml="The route median. It is the baseline here, and it is blind on routes with few trips.",
        llm="The quote is a number made millions of times a day in milliseconds; a small tree model is the right "
            "cost. A language model has no role in the quote.",
        risks="Quoting the median means roughly half of riders wait longer than promised; the P90 is safer and "
              "can look slow. Product chooses, with the trade-off in front of them.",
        proof="A/B test: half of riders see the model's quote and half the lookup table, for two weeks. Measure "
              "late rides, cancellations after the quote, and support contacts.",
        kpi="Share of rides more than 5 minutes late; cancellations after the quote",
        leading="Quote error by hour and borough, every day",
        health="Range coverage by hour; drift on zones and the time of day",
        cadence="Daily dashboard; monthly retrain review",
        kill="Cancellations after the quote rise against the control arm",
        run="Three small pipelines behind the quote service; retrained monthly",
    ),
}

BRIEF_NEW = {
    "Pricing": dict(
        frame_finding="The number every price review needs is the elasticity. History gets it wrong because prices "
                      "were set in response to demand.",
        measure_finding="Before the chain moves, half the stores take the new prices for eight weeks; roll out by "
                        "category where the test agrees.",
        lever="Price and margin",
        decision="The regular price of each product at the next price review, within a guardrail",
        owner="Chief Commercial Officer",
        measure="Gross margin per category, with volume held within agreed limits",
        baseline="Cost-plus pricing: today's markup rules",
        value="More margin from the same shelf, and fewer price moves that lose volume for nothing",
        chosen="Price touches every sale. A one-point error in elasticity moves the whole range's margin, so the "
               "effect has to be estimated, not inferred from a sales forecast.",
        said_no="Dynamic, personalised pricing: the data to do it safely is not there, and shoppers punish it. "
                "Regular prices reviewed quarterly first.",
        without_ml="Cost-plus markups and gut feel per category. It is the baseline here; it leaves margin on "
                   "inelastic staples and overprices elastic lines.",
        llm="Elasticity is a causal estimate from numbers. A language model can draft the price-review pack, not "
            "the price.",
        risks="Cross-product effects (a cut on one snack steals from another) are not modelled; competitors may "
              "react. Guardrails and the store test contain both.",
        proof="A store price test: 20 stores take the new prices, 20 matched stores do not, for eight weeks. "
              "Compare margin and units by category.",
        kpi="Gross margin per category; units against the agreed floor",
        leading="Weekly units in test stores against control stores",
        health="Elasticity re-estimated each quarter; drift on costs and competitor prices",
        cadence="Quarterly price review with the category managers",
        kill="A test where margin in test stores is no better than control",
        run="Elasticities refreshed each quarter; recommended prices loaded to the pricing tool for sign-off",
    ),
    "Incrementality": dict(
        frame_finding="Reported return on brand search is a claim. Switching it off in random regions measures it.",
        measure_finding="Keep a small always-on regional hold-out, and test the next lever (generic search) with a "
                        "design sized in advance.",
        lever="Marketing efficiency",
        decision="How much to spend on brand-keyword search next year",
        owner="Chief Marketing Officer",
        measure="Incremental bookings per dollar, against the platform's reported return",
        baseline="Last-click reporting: the ad platform's own numbers",
        value="Spend moved from bookings that would have happened anyway to levers that add bookings",
        chosen="Brand search is a large, always-on line whose reported return no one has tested. The test also "
               "checks the Forecasting plan's paid-search estimate.",
        said_no="Multi-touch attribution software: it reallocates credit among clicks and still cannot see what "
                "would have happened without the ads.",
        without_ml="A before-and-after comparison, or treated against control regions. Both are shown here, and "
                   "both mislead.",
        llm="This is experiment design and a counterfactual. A language model adds nothing to the read-out.",
        risks="Competitors bidding on the brand name can take customers once we stop; keep defensive cover and "
              "watch impression share. Spill-over between regions dilutes the effect.",
        proof="The regional test itself: randomised, read against a counterfactual and placebo tests. Repeat after "
              "the cut with an always-on hold-out.",
        kpi="Incremental bookings and margin per dollar of brand search",
        leading="Bookings in hold-out regions against their counterfactual, weekly",
        health="Fit of the counterfactual before each test; placebo spread",
        cadence="Each test read once at its planned end; quarterly with Finance",
        kill="A re-test showing brand search returns more than a dollar per dollar",
        run="The read-out runs for every regional test; results update the Forecasting plan's lever estimates",
    ),
}
BRIEF.update(BRIEF_NEW)

# Illustrative cost assumptions for the value strip and the portfolio (round numbers a CFO can challenge)
BUILD_COST = {"Upsell": 90_000, "Lifetime value": 100_000, "Pricing": 110_000, "Incrementality": 60_000,
              "Forecasting": 120_000, "Trips": 150_000}
RUN_COST = {"Upsell": 20_000, "Lifetime value": 25_000, "Pricing": 25_000, "Incrementality": 20_000,
            "Forecasting": 30_000, "Trips": 50_000}
BUILD_WEEKS = {"Upsell": 10, "Lifetime value": 12, "Pricing": 10, "Incrementality": 6, "Forecasting": 12,
               "Trips": 10}
AUD_PER_USD = 1.55
VALUE_FILE = CACHE / "value_at_stake.json"
DEFAULT_VALUES = {  # from a full run, so Start and Portfolio show numbers before a case is opened
    "Upsell": dict(value=247_000, cur="A$"), "Lifetime value": dict(value=517_000, cur="A$"),
    "Forecasting": dict(value=767_000, cur="A$"), "Trips": dict(value=3_491_000, cur="US$"),
    "Pricing": dict(value=3_733_000, cur="A$"), "Incrementality": dict(value=1_412_000, cur="A$")}

DECLINED = [
    dict(name="Gen-AI chatbot for booking changes", lever="Cost to serve", value=400_000, weeks=16,
         why="No agreed measure of a good answer, and five fixable causes drive most contacts. Fix those first; "
             "come back with one narrow, measurable task."),
    dict(name="Real-time homepage personalisation", lever="Conversion", value=250_000, weeks=20,
         why="At current traffic an A/B test takes a quarter to read. Rules for three segments get most of the "
             "lift."),
    dict(name="Risk-based pricing at the health fund", lever="Margin", value=0, weeks=12,
         why="Not allowed: Australian private health insurance is community rated. The lapse model is limited to "
             "retention service."),
    dict(name="Customer segmentation refresh", lever="None named", value=0, weeks=6,
         why="No decision or owner attached. Segments that change no decision are a cost, not an asset."),
]


GLOSSARY = {
    "uplift": "The change a call or offer makes to someone's chance of acting: with it, minus without it.",
    "propensity list": "A list ranked by who is most likely to buy, whether or not contact changes their mind.",
    "response list": "The usual call list: accounts ranked by how likely they are to sign when called.",
    "sleeping dogs": "Customers who become less likely to buy if they are contacted.",
    "hold-out": "A random group deliberately left out (not called, or not used for training) to compare against.",
    "A/B test": "Half of users, chosen at random, see the new version and half the old; then the two are compared.",
    "P10–P90": "The range that 8 in 10 outcomes fall inside.",
    "P90": "A value 90% of outcomes fall below: quote it and only 1 in 10 trips runs longer.",
    "MAPE": "Mean absolute percentage error: how far off a forecast is on average, as a share of the actual.",
    "ROC AUC": "How well a score ranks the people who act above those who don't: 0.5 is guessing, 1.0 is perfect.",
    "community rated": "Australian health insurance rule: the same cover costs everyone the same premium, whatever "
                       "their health or claims.",
    "baseline": "What the business does today without the model. The model has to beat it.",
    "payback": "Months until the value earned covers the cost to build.",
    "drift": "When the data a live model sees moves away from the data it was trained on.",
    "calibrated": "Predicted chances match what happens: of members given 10%, about 10% leave.",
    "Protect": "Members who are both valuable and likely to leave. The retention budget goes here.",
}


def gloss(html: str) -> str:
    """Give the first use of each glossary term on a line a hover definition."""
    for term in sorted(GLOSSARY, key=len, reverse=True):
        parts = re.split(r"(<[^>]+>)", html)
        depth, done = 0, False
        for i, part in enumerate(parts):
            if part.startswith("<abbr"):
                depth += 1
            elif part.startswith("</abbr"):
                depth -= 1
            elif not part.startswith("<") and depth == 0 and not done:
                m = re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", part,
                              flags=0 if term[0].isupper() else re.I)
                if m:
                    tip = GLOSSARY[term].replace('"', "&quot;")
                    parts[i] = f'{part[:m.start()]}<abbr title="{tip}">{m.group(0)}</abbr>{part[m.end():]}'
                    done = True
        html = "".join(parts)
    return html


def finding(text: str):
    st.markdown(f'<div class="finding"><span class="finding-label">Key finding</span>{gloss(text)}</div>',
                unsafe_allow_html=True)


def money(x: float, cur: str = "A$") -> str:
    sign = "−" if x < 0 else ""
    x = abs(x)
    return f"{sign}{cur}{x / 1e6:.1f}m" if x >= 1e6 else f"{sign}{cur}{x / 1e3:,.0f}k"


def saved_values() -> dict:
    vals = dict(DEFAULT_VALUES)
    if VALUE_FILE.exists():
        vals.update(json.loads(VALUE_FILE.read_text()))
    return vals


def in_aud(rec: dict) -> float:
    return rec["value"] * (AUD_PER_USD if rec["cur"] == "US$" else 1)


def story(name):
    """The case header: the question and why it matters. Background sits in an expander."""
    meta = USE_CASES[name]
    lens_toggle()
    pro = lens() == "Practitioner"
    if meta.get("synthetic"):
        st.markdown(f'<div class="synth"><b>Synthetic data.</b> {meta["synthetic"]}</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<div class="eyebrow">{meta["industry"]}<span class="task">{meta["task"]}</span></div>'
            f'<div class="story-q">{meta["question"]}</div><div class="story-why">{gloss(meta["why"])}</div>',
            unsafe_allow_html=True)
        with st.expander("About this case: the data and background" + (", and what to try" if pro else "")):
            st.markdown(f'<div class="story-data"><b>Data.</b> {meta["data"]}</div>'
                        + (f'<div class="practice"><b>From practice.</b> {meta["practice"]}</div>'
                           if meta.get("practice") else ""), unsafe_allow_html=True)
            if pro:
                chips(meta["tools"])
                items = "".join(f"<li>{t}</li>" for t in meta["try_this"])
                st.markdown(f'<div class="card-title" style="margin-top:.6rem">Try this</div><ul class="try">{items}'
                            '</ul>', unsafe_allow_html=True)


def walkthrough(name, note=""):
    if lens() != "Practitioner":
        return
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
        if path.exists():
            _OPT["opt"] = joblib.load(path)
        else:
            _OPT["opt"] = optimise_budget(M, d)
            joblib.dump(_OPT["opt"], path)
    return _OPT["opt"]


def fy_months(series: pd.Series, dates: pd.Series) -> pd.Series:
    """Daily values summed by month, in financial-year order (July first)."""
    s = pd.Series(np.asarray(series), index=pd.to_datetime(dates).to_numpy()).resample("MS").sum()
    s.index = s.index.strftime("%b %y")
    return s


def bridge_figure(totals: dict, start_label: str, end_label: str, height=420, zoom=False):
    names = list(totals)
    fig = go.Figure(go.Waterfall(
        x=[start_label, *names[1:], end_label],
        measure=["absolute", *["relative"] * (len(names) - 1), "total"],
        y=[totals[names[0]], *[totals[k] for k in names[1:]], 0],
        text=[f"{totals[names[0]] / 1e6:.2f}m", *[f"{totals[k] / 1e3:+,.0f}k" for k in names[1:]], ""],
        textposition="outside", connector=dict(line=dict(color="#9aa08c", width=1)),
        increasing=dict(marker=dict(color=GOOD)), decreasing=dict(marker=dict(color=BAD)),
        totals=dict(marker=dict(color=MODEL))))
    fig.update_yaxes(tickformat="~s")
    if zoom:  # a variance bridge: the steps are small against the total, so the axis does not start at zero
        cum = np.cumsum(list(totals.values()))
        fig.update_yaxes(range=[cum.min() * .985, cum.max() * 1.008])
    return style(fig, "", "Flight bookings", height, legend=False)


def tab_forecast():
    story("Forecasting")
    D = fit_forecast()
    value_strip("Forecasting", fc_value(D))
    d, M, hist, plan = D["d"], D["M"], D["hist"], D["plan"]
    keep(dict(fc_search=0, fc_brand=0, fc_discount=0, fc_fare=0, fc_routes=True, fc_init=True, fc_init_size=2.0))
    step = stepper("Forecasting", "fc_step", {
        "Data": "Five financial years of daily bookings by customer type, every lever the business pulls, and the "
                "FY27 plan inputs.",
        "Explore": "Seasonality, growth and who is booking: the patterns the plan has to carry.",
        "Features": "Each planning question becomes a term in one additive model, so the forecast can be split "
                    "by driver.",
        "Model": "One model per customer type, the penalty chosen on yearly folds, and backtests against last "
                 "year plus growth.",
        "Evaluate": "Three years planned as they would have been: monthly error, the 12-month total, and what "
                    "last-click attribution gets wrong.",
        "Predict": "FY27 by month: bookings by customer type, attachments and margin, with a range.",
        "Act": "The FY27 bridge from base to forecast, a scenario planner, the budget split that earns most, and "
               "what the plan hands to other teams.",
        "Deploy": "Ship the driver models: artefact, latency, model card, input contract and a drift monitor.",
    })
    bt26 = M["backtests"][2026]
    fy26 = hist[hist["fy"] == 2026]

    if step == "Data":
        finding("Five years of bookings split into new, returning and recovered customers, with every lever the "
                "business pulls recorded daily. FY27 rows hold the plan: budgets, sales, fares, routes, no bookings.")
        kpis([("FY26 flight bookings", f"{fy26['bookings'].sum() / 1e6:.2f}m",
               f"{fy26['bookings'].sum() / hist.loc[hist['fy'] == 2025, 'bookings'].sum() - 1:+.1%} on FY25"),
              ("Active customers", f"{fy26['active_customers_k'].iloc[-1]:,.0f}k", "booked in the last 12 months"),
              ("Marketing and discounts", aud(fy26[LEVERS].sum().sum() * 1000), "FY26 spend"),
              ("Attachments per booking", f"{fy26[list(ATTACH)].sum().sum() / fy26['bookings'].sum():.2f}",
               "hotel, insurance and car hire")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("A sample of the data", "One row a day. The plan columns hold the FY26 plan as it was set in "
                                              "June 2025, so plan and actual can be compared.")
            cols = ["date", "bookings", "new_bookings", "returning_bookings", "recovered_bookings", "paid_search_k",
                    "brand_k", "discount_k", "fare_index", "route_index", "active_customers_k", "sale"]
            st.dataframe(hist[cols].sample(8, random_state=3).sort_values("date"), hide_index=True, width="stretch")
        with right, st.container(border=True):
            card_head("The planning questions, and the data behind each")
            st.dataframe(pd.DataFrame([
                ("Q1 Base", "Calendar, seasonality, trend, active customers"),
                ("Q2 Incremental", "Paid search, brand and discount spend; new, returning, recovered"),
                ("Q3 Price pressure", "Airfare index"),
                ("Q4 Supply", "Route capacity index: closures and new routes"),
                ("Q5 Initiatives", "Launch calendar; size from A/B tests, not the model"),
                ("Q6 Attachments", "Hotel, insurance and car hire per booking"),
                ("Q7 Margin", "Fare, commission, booking fee, attachment margins"),
            ], columns=["Question", "Data"]), hide_index=True, width="stretch")

    elif step == "Explore":
        finding("Bookings peak every January and dip before Christmas. Growth is uneven: FY24 fell when fares "
                "jumped and a route closed. Returning customers are the largest group, new customers the fastest "
                "to respond to marketing.")
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Every year peaks in January", "Monthly bookings by financial year.")
            g = sql(f"SELECT fy, month(date) AS m, sum(bookings) AS b FROM {pq('travelbooker_daily')} "
                    "WHERE bookings IS NOT NULL GROUP BY ALL ORDER BY fy, m")
            order = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
            fig = go.Figure()
            for i, (y, gy) in enumerate(g.groupby("fy")):
                gy = gy.set_index("m").reindex(order)
                fig.add_trace(go.Scatter(x=[pd.Timestamp(2000, m, 1).strftime("%b") for m in order], y=gy["b"],
                                         name=f"FY{y % 100}", line=dict(width=3 if y == 2026 else 1.5,
                                                                        color=MODEL if y == 2026 else
                                                                        ["#c9cdb4", "#b5bb9c", "#a9c6ee",
                                                                         "#7fa6dd"][i % 4])))
            fig.update_yaxes(tickformat="~s")
            plot(style(fig, "", "Bookings a month", 380))
            duck_note(g, "five years of daily bookings")
        with right, st.container(border=True):
            card_head("Returning customers are the base; new customers drive growth",
                      "Bookings by customer type and financial year.")
            g = sql(f"SELECT fy, sum(new_bookings) AS New, sum(returning_bookings) AS Returning, "
                    f"sum(recovered_bookings) AS Recovered FROM {pq('travelbooker_daily')} WHERE bookings IS NOT NULL "
                    "GROUP BY fy ORDER BY fy")
            fig = go.Figure()
            for k, col in zip(["Returning", "New", "Recovered"], [MODEL, ALT, GOOD]):
                fig.add_trace(go.Bar(x=[f"FY{y % 100}" for y in g["fy"]], y=g[k], name=k, marker_color=col))
            fig.update_layout(barmode="stack")
            fig.update_yaxes(tickformat="~s")
            plot(style(fig, "", "Bookings", 380))
            duck_note(g, "five years of daily bookings")

    elif step == "Features":
        finding("Every planning question becomes one term in an additive model: seasonality, trend, customers, "
                "each lever with diminishing returns, fares and routes. That is what lets the forecast be split by "
                "driver and add up.")
        left, right = st.columns([2, 3])
        with left, st.container(border=True):
            card_head("From question to model term")
            st.dataframe(pd.DataFrame([
                ("Seasonality", "SplineTransformer, periodic over the year", "Q1"),
                ("Weekday, sales", "OneHotEncoder", "Q1"),
                ("Trend, holidays, pay later", "passthrough", "Q1"),
                ("Active customers", "log, FunctionTransformer", "Q1"),
                ("Paid search, discounts", "log(1 + spend): diminishing returns", "Q2"),
                ("Search × discount", "the two together", "Q2"),
                ("Brand", "spend with carry-over (10-day half-life)", "Q2"),
                ("Airfares", "log of the index: an elasticity", "Q3"),
                ("Routes", "log of capacity", "Q4"),
            ], columns=["Driver", "How it enters", "Question"]), hide_index=True, width="stretch")
        with right, st.container(border=True):
            card_head("Each extra dollar of paid search buys less",
                      "Extra bookings a day from paid search on a typical FY26 day, by daily budget.")
            day = fy26.iloc[[100]]
            grid = np.arange(0, 81, 4.0)
            rows = pd.concat([day] * len(grid)).assign(paid_search_k=grid)
            tot = sum(seg_predict(M["models"], rows).values())
            fig = go.Figure(go.Scatter(x=grid, y=tot - tot[0], line=dict(color=MODEL, width=3)))
            fig.add_vline(x=float(fy26["paid_search_k"].mean()), line_dash="dash", line_color="#9aa08c",
                          annotation_text="FY26 average")
            plot(style(fig, "Paid search a day (A$k)", "Extra bookings a day", 330, legend=False))
        with st.container(border=True):
            card_head("The pipeline for one customer type", "Click a step to expand it. The same pipeline is fitted "
                                                             "for new, returning and recovered customers.")
            pipeline_diagram(M["models"]["new"])

    elif step == "Model":
        e = D["fy_err"]
        finding(f"The additive model plans a year with an average {np.mean(np.abs(e[GLM])):.1%} error on the "
                f"12-month total, against {np.mean(np.abs(e[NAIVE])):.1%} for last year plus growth. Boosting on "
                "its residuals adds little, so the plan uses the model that can be split by driver.")
        kpis([("Additive model", f"{np.mean(np.abs(e[GLM])):.1%}", "average error, 12-month total"),
              ("+ boosting on residuals", f"{np.mean(np.abs(e[BOOST])):.1%}", "accuracy check"),
              ("Last year plus growth", f"{np.mean(np.abs(e[NAIVE])):.1%}", "the baseline"),
              ("Penalty chosen", f"{M['alpha']:g}", "GridSearchCV on yearly folds")])
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Error on the 12-month total, year by year",
                      "Each year planned with only the years before it, using that year's actual inputs.")
            fig = go.Figure()
            for k, col in [(GLM, MODEL), (BOOST, ALT), (NAIVE, "#9aa08c")]:
                fig.add_trace(go.Bar(x=["FY24", "FY25", "FY26"], y=e[k], name=k, marker_color=col))
            fig.update_yaxes(tickformat="+.0%")
            plot(style(fig, "", "Forecast ÷ actual − 1", 340))
        with right, st.container(border=True):
            card_head("What each customer type responds to",
                      "Bookings change for a 10% rise in each driver, FY26 average day.")
            base_day = fy26.copy()
            rows = []
            for lbl, col, mult in [("Paid search", "paid_search_k", 1.1), ("Discounts", "discount_k", 1.1),
                                   ("Brand", "brand_adstock", 1.1), ("Airfares", "fare_index", 1.1)]:
                bump = base_day.assign(**{col: base_day[col] * mult})
                p0, p1 = seg_predict(M["models"], base_day), seg_predict(M["models"], bump)
                rows.append({"Driver": lbl, **{SEGMENTS[s]: p1[s].sum() / p0[s].sum() - 1 for s in SEGMENTS}})
            t = pd.DataFrame(rows)
            for v in SEGMENTS.values():
                t[v] = t[v].map(lambda x: f"{x:+.1%}")
            st.dataframe(t, hide_index=True, width="stretch")
            st.caption("Discounts move returning and recovered customers most; paid search moves new customers. "
                       "Every type books less when fares rise, new customers most.")
        with st.container(border=True):
            card_head("Choosing the penalty", "GridSearchCV with each financial year as a test fold.")
            st.dataframe(M["search"].rename(columns={"param_poissonregressor__alpha": "alpha",
                                                     "mean_test_score": "mean score (−MAPE)",
                                                     "std_test_score": "std"}), hide_index=True, width="stretch")

    elif step == "Evaluate":
        lc = fy26[["discount_code_bookings", "paid_search_click_bookings"]].sum()
        dec26 = decompose(M["backtests"]["fy26_models"]["models"], fy26, M["ref"])
        finding(f"Planned from June 2025, FY26 lands within {abs(D['fy_err'][GLM][-1]):.1%} on the 12-month total. "
                f"Last-click attribution credits discount codes with {lc['discount_code_bookings'] / 1e3:,.0f}k "
                f"bookings; the model finds {dec26['Discounts'].sum() / 1e3:,.0f}k that discounts actually added.")
        a = bt26
        kpis([("FY26 12-month total", f"{D['fy_err'][GLM][-1]:+.1%}", "forecast against actual"),
              ("Monthly error", f"{D['mon_err'][GLM]:.1%}", "average over three backtest years"),
              ("Months inside the 80% range", f"{np.mean((D['ratios'] >= D['month_band'][0]) & (D['ratios'] <= D['month_band'][1])):.0%}",
               "by construction from the backtests"),
              ("Last year plus growth", f"{D['mon_err'][NAIVE]:.1%}", "monthly error, the baseline")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("FY26, planned a year ahead, against what happened",
                      "Model trained to June 2025, run on FY26's inputs.")
            order = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
            x = [pd.Timestamp(2000, m, 1).strftime("%b") for m in order]
            lo, hi = D["month_band"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=a.loc[order, GLM] * hi, line=dict(width=0), showlegend=False,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=x, y=a.loc[order, GLM] * lo, fill="tonexty", fillcolor="rgba(58,123,213,.16)",
                                     line=dict(width=0), name="80% range"))
            fig.add_trace(go.Scatter(x=x, y=a.loc[order, "actual"], name="Actual", line=dict(color=INK, width=2.5)))
            fig.add_trace(go.Scatter(x=x, y=a.loc[order, GLM], name=GLM, line=dict(color=MODEL, width=2.5)))
            fig.add_trace(go.Scatter(x=x, y=a.loc[order, NAIVE], name=NAIVE, line=dict(color="#9aa08c", dash="dot")))
            fig.update_yaxes(tickformat="~s")
            plot(style(fig, "", "Bookings a month", 400))
        with right, st.container(border=True):
            card_head("Last-click attribution over-credits discounts",
                      "FY26 bookings credited by last click, against bookings the model says each lever added.")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=["Discounts", "Paid search"], y=[lc["discount_code_bookings"],
                                                                     lc["paid_search_click_bookings"]],
                                 name="Last-click credit", marker_color="#c9cdb4"))
            fig.add_trace(go.Bar(x=["Discounts", "Paid search"], y=[dec26["Discounts"].sum(),
                                                                     dec26["Paid search"].sum()],
                                 name="Added (model)", marker_color=MODEL))
            fig.update_yaxes(tickformat="~s")
            plot(style(fig, "", "FY26 bookings", 400))
            st.caption("A discount code is used by many people who would have booked anyway. Only a spend hold-out "
                       "or a regional test proves the split; the model's estimate is the starting point.")

    elif step == "Predict":
        dec = plan["dec"]
        months = pd.DataFrame({k: fy_months(dec[k], plan["X"]["date"]) for k in [*SEGMENTS.values(), "Forecast"]})
        att = sum(plan["attach"].values())
        months["Attachments"] = fy_months(att, plan["X"]["date"])
        months["Margin"] = fy_months(plan["margin"], plan["X"]["date"])
        lo, hi = D["fy_range"]
        finding(f"FY27 plan: {plan['bookings'] / 1e6:.2f}m flight bookings ({plan['bookings'] / D['fy26_actual'] - 1:+.1%}"
                f" on FY26), 80% range {lo / 1e6:.2f}m to {hi / 1e6:.2f}m. {att.sum() / 1e3:,.0f}k attachments and "
                f"{aud(plan['margin_total'])} margin. January is the biggest month.")
        kpis([("FY27 flight bookings", f"{plan['bookings'] / 1e6:.2f}m", f"80% range {lo / 1e6:.2f}m–{hi / 1e6:.2f}m"),
              ("Change on FY26", f"{plan['bookings'] / D['fy26_actual'] - 1:+.1%}", f"FY26 {D['fy26_actual'] / 1e6:.2f}m"),
              ("Attachments", f"{att.sum() / 1e3:,.0f}k", f"{att.sum() / plan['bookings']:.2f} per booking"),
              ("Margin", aud(plan["margin_total"]), "flights and attachments, before marketing")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("January carries the year", "FY27 bookings a month by customer type, with the 80% range.")
            fig = go.Figure()
            for k, col in zip(["Returning", "New", "Recovered"], [MODEL, ALT, GOOD]):
                fig.add_trace(go.Bar(x=months.index, y=months[k], name=k, marker_color=col))
            fig.add_trace(go.Scatter(x=months.index, y=months["Forecast"] * D["month_band"][1], mode="lines",
                                     line=dict(color=INK, dash="dot", width=1), name="80% range"))
            fig.add_trace(go.Scatter(x=months.index, y=months["Forecast"] * D["month_band"][0], mode="lines",
                                     line=dict(color=INK, dash="dot", width=1), showlegend=False))
            fig.update_layout(barmode="stack")
            fig.update_yaxes(tickformat="~s")
            plot(style(fig, "", "Bookings a month", 400))
        with right, st.container(border=True):
            card_head("The monthly plan", "What Finance loads as targets.")
            t = months[["Forecast", "Attachments", "Margin"]].rename(columns={"Forecast": "Bookings"})
            st.dataframe(t.reset_index(names="Month"), hide_index=True, width="stretch", height=460, column_config={
                "Bookings": st.column_config.NumberColumn(format="%,.0f"),
                "Attachments": st.column_config.NumberColumn(format="%,.0f"),
                "Margin": st.column_config.NumberColumn(format="dollar")})

    elif step == "Act":
        with st.container(border=True):
            c = st.columns(4)
            with c[0]:
                s = slider_box("Paid search budget (%)", -50, 50, None, "fc_search", 5)
            with c[1]:
                b = slider_box("Brand budget (%)", -100, 50, None, "fc_brand", 10)
            with c[2]:
                dsc = slider_box("Discount budget (%)", -100, 100, None, "fc_discount", 10)
            with c[3]:
                fare = slider_box("Airfares, points above plan", -5, 10, None, "fc_fare", 1)
            c = st.columns([1, 1, 2])
            routes = c[0].toggle("Planned route changes", key="fc_routes")
            init = c[1].toggle("Fare alerts launch (Oct)", key="fc_init")
            with c[2]:
                size = slider_box("Fare alerts uplift from the A/B test (%)", 0.0, 5.0, None, "fc_init_size", 0.5)
        sc = scenario(M, d, s, b, dsc, fare, routes, init, size)
        dec = sc["dec"]
        tot = {k: float(dec[k].sum()) for k in BRIDGE}
        opt = D["opt"]
        finding(f"This plan: {sc['bookings'] / 1e6:.2f}m bookings and {aud(sc['contribution'])} contribution after "
                f"marketing. The base, before any lever, is {tot['Base'] / 1e6:.2f}m. Moving the same budget to "
                f"paid search {opt['search']:+.0f}%, brand {opt['brand']:+.0f}% and discounts {opt['discount']:+.0f}% "
                f"would add about {aud(opt['gain'])}.")
        kpis([("FY27 bookings", f"{sc['bookings'] / 1e6:.2f}m", f"{sc['bookings'] / plan['bookings'] - 1:+.1%} on the plan"),
              ("Margin", aud(sc["margin_total"]), "flights and attachments"),
              ("Marketing and discounts", aud(sc["spend"].sum()), "this scenario"),
              ("Contribution after marketing", aud(sc["contribution"]),
               f"{aud(sc['contribution'] - plan['contribution'])} against the plan")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("From base to forecast: what each driver adds",
                      "FY27 flight bookings. Price pressure is against FY26 fares; route changes against FY26 "
                      "capacity; new initiatives are an A/B-test assumption, not model output.")
            plot(bridge_figure(tot, "Base (Q1)", "FY27 forecast"))
        with right, st.container(border=True):
            card_head("The budget split that earns most",
                      "Same total marketing and discount spend, reallocated; contribution after marketing.")
            st.dataframe(pd.DataFrame({
                "Lever": ["Paid search", "Brand", "Discounts"],
                "Change": [f"{opt['search']:+.0f}%", f"{opt['brand']:+.0f}%", f"{opt['discount']:+.0f}%"]}),
                hide_index=True, width="stretch")
            st.markdown(f"Contribution rises by **{aud(opt['gain'])}** a year. Each lever moves at most 50%: "
                        "beyond what history has seen, the estimates are guesses. Test the shift in a few regions "
                        "before moving the whole budget.")
        with st.container(border=True):
            card_head("What the plan hands to other teams", "The forecast is an input to these decisions.")
            X = sc["X"]
            m = fy_months(dec["Forecast"], X["date"])
            peak = m.idxmax()
            bump = scenario(M, d, s, b, dsc, fare + 1, routes, init, size)
            mroi = []
            for mth in range(1, 13):
                Xb = X.assign(paid_search_k=np.where(X["date"].dt.month == mth, X["paid_search_k"] + 1, X["paid_search_k"]))
                extra = sum(seg_predict(M["models"], Xb).values()).sum() - sum(seg_predict(M["models"], X).values()).sum()
                mroi.append(extra / (X["date"].dt.month == mth).sum())
            best_m = [pd.Timestamp(2000, i + 1, 1).strftime("%b") for i in np.argsort(mroi)[::-1][:3]]
            st.markdown(card_rows([
                ("Rostering", f"Contact centre: {m[peak] * CONTACT_RATE * HANDLE_MIN / 60:,.0f} agent hours in {peak}, "
                              f"the peak month, against {m.min() * CONTACT_RATE * HANDLE_MIN / 60:,.0f} in the quietest."),
                ("Pricing", f"One index point higher on airfares costs about {(sc['bookings'] - bump['bookings']) / 1e3:,.0f}k "
                            "bookings a year: the sensitivity pricing decisions start from."),
                ("Budgets", f"Monthly bookings, attachment and margin targets for Finance: {aud(sc['margin_total'])} "
                            "margin for the year."),
                ("Marketing calendar", f"Paid search earns most per dollar in {', '.join(best_m)}: weight the "
                                       "always-on budget there."),
                ("Market changes", "Re-run monthly with actual fares, routes and spend; the bridge shows which "
                                   "driver moved."),
                ("Targets by lever", f"Paid search should add {tot['Paid search'] / 1e3:,.0f}k bookings, discounts "
                                     f"{tot['Discounts'] / 1e3:,.0f}k and brand {tot['Brand'] / 1e3:,.0f}k: the "
                                     "expectations each team is measured against."),
            ]), unsafe_allow_html=True)

    elif step == "Deploy":
        models = M["models"]
        deploy_step(
            "Forecasting", "fy-plan", lambda X: sum(models[s].predict(X[FC_FEATS]) for s in SEGMENTS),
            fy26[FC_FEATS], plan["X"][FC_FEATS], "the FY27 plan inputs",
            [("Purpose", "FY27 flight bookings by day and customer type, split by driver, for planning and targets"),
             ("Model", f"Three PoissonRegressor pipelines (new, returning, recovered), alpha={M['alpha']:g}; "
                       "periodic splines, log spend, fare and route elasticities"),
             ("Output", "Bookings a day per customer type; attachments and margin are computed from them"),
             ("Trained on", f"{len(hist):,} days, FY22 to FY26"),
             ("Performance", f"12-month total error {np.mean(np.abs(D['fy_err'][GLM])):.1%} over three backtest "
                             f"years; monthly {D['mon_err'][GLM]:.1%}"),
             ("Limits", "Synthetic data; lever effects estimated from history, to be confirmed by spend hold-outs; "
                        "initiatives are assumptions"),
             ("Retrain", "Monthly with actuals; re-plan when fares, routes or budgets move")],
            "paid search cut by 30%", lambda X: X.assign(paid_search_k=X["paid_search_k"] * .7),
            "sum(artefact['models'][s].predict(X) for s in ('new', 'returning', 'recovered'))",
            ref_label="FY26 (the trend and the planned fare and route changes are meant to move)")

    elif step == "Measure":
        B26 = M["backtests"]["fy26_models"]["models"]
        planX = fy26.assign(paid_search_k=fy26["plan_paid_search_k"], discount_k=fy26["plan_discount_k"],
                            fare_index=fy26["plan_fare_index"], route_index=fy26["plan_route_index"])
        steps, cur = {}, planX.copy()
        p_plan = sum(seg_predict(B26, planX).values()).sum()
        prev = p_plan
        for lbl, col in [("Paid search spend", "paid_search_k"), ("Discount spend", "discount_k"),
                         ("Airfares", "fare_index"), ("Route timing", "route_index")]:
            cur = cur.assign(**{col: fy26[col]})
            now = sum(seg_predict(B26, cur).values()).sum()
            steps[lbl] = now - prev
            prev = now
        steps["Demand not explained"] = fy26["bookings"].sum() - prev
        biggest = max(steps, key=lambda k: abs(steps[k]))
        finding(f"FY26 finished {fy26['bookings'].sum() / p_plan - 1:+.1%} against the plan set in June 2025. The "
                f"biggest driver was {biggest.lower()} ({steps[biggest] / 1e3:+,.0f}k bookings): a variance the "
                "business can act on, not just a miss.")
        with st.container(border=True):
            card_head("FY26: from plan to actual, by driver",
                      "Each step swaps one input from its plan value to what actually happened. The axis does not "
                      "start at zero.")
            plot(bridge_figure({"Plan": p_plan, **steps}, "FY26 plan", "FY26 actual", 400, zoom=True))
    walkthrough("Forecasting", f"{len(hist):,} days of synthetic bookings, FY22 to FY26, and the FY27 plan inputs. "
                               "Backtests plan FY24, FY25 and FY26 with only the years before each.")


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
    out["change"] = best - 1
    out["new_price"] = p0 * best
    return out


def margin_gain(plan: pd.DataFrame) -> pd.Series:
    """What the plan really earns a year, judged with the true elasticity (known only because the data is synthetic)."""
    k = plan["new_price"] / plan["price"]
    before = (plan["price"] - plan["cost"]) * plan["units"]
    after = (plan["new_price"] - plan["cost"]) * plan["units"] * k ** plan["truth"]
    return after - before


def elasticity_bars(cat: pd.DataFrame, height=360):
    fig = go.Figure()
    for k, col in ((NAIVE_E, "#9aa08c"), (PRED_E, ALT), (DML_E, MODEL)):
        fig.add_trace(go.Bar(x=cat.index, y=cat[k], name=k, marker_color=col,
                             error_y=dict(type="data", array=1.96 * cat["se"], color=INK, thickness=1)
                             if k == DML_E else None))
    fig.add_trace(go.Scatter(x=cat.index, y=cat["truth"], mode="markers", name="Truth",
                             marker=dict(color=CONE, size=14, symbol="line-ew-open", line=dict(width=4, color=CONE))))
    fig.update_layout(barmode="group")
    return style(fig, "", "Price elasticity", height)


def tab_pricing():
    story("Pricing")
    D = fit_pricing()
    value_strip("Pricing", pr_value(D))
    g, M, cat, prod, base = D["g"], D["M"], D["cat"], D["prod"], D["base"]
    keep(dict(pr_guard=PR_GUARD, pr_product=str(base.index[0]), pr_change=5))
    step = stepper("Pricing", "pr_step", {
        "Data": "Two years of weekly sales and prices for 48 products in 40 stores, with every input the pricing "
                "team used to set those prices.",
        "Explore": "Prices are not random: promotions land in peak weeks and affluent stores pay more. That is the "
                   "trap.",
        "Features": "The controls are everything that moves both price and demand. Leave one out and the "
                    "elasticity absorbs it.",
        "Model": "Three estimates of the same number: naive, a predictive model, and double machine learning.",
        "Evaluate": "Against the true elasticities (known only because the data is synthetic), product by product.",
        "Predict": "Pick a product and move its price: units and margin, with the estimate's range.",
        "Act": "Regular prices for the next review, inside a guardrail, and what pricing on the wrong elasticity "
               "costs.",
        "Deploy": "Ship the demand function: artefact, latency, model card, input contract and a drift monitor.",
    })
    if step == "Data":
        finding(f"{len(g):,} product-store-weeks. Prices moved for reasons: {g['promo'].mean():.0%} of rows are "
                "promotions, regular prices follow costs, and affluent stores are priced higher. Every one of those "
                "reasons is recorded, which is what makes a causal estimate possible.")
        kpis([("Products", f"{g['product'].nunique()}", "six categories"),
              ("Stores", f"{g['store'].nunique()}", "different affluence and size"),
              ("Weeks", f"{g['week'].nunique()}", "July 2024 to June 2026"),
              ("Revenue a year", aud(float((g['units'] * g['price']).sum() / 2)), "these 48 products")])
        with st.container(border=True):
            card_head("A sample of the data", "One row per product, store and week.")
            st.dataframe(g.drop(columns=["ly", "lp", "woy", "true_elasticity"]).sample(10, random_state=1),
                         hide_index=True, width="stretch")

    elif step == "Explore":
        finding("Promotions run in each category's peak weeks, when demand is high anyway. Compare promo weeks with "
                "normal weeks and the price cut takes credit for the season too.")
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Promotions land in peak weeks", "Share of Drinks rows on promotion, and units sold, by week "
                                                       "of the year.")
            w = sql(f"SELECT week(week) AS w, avg(promo) AS promo, avg(units) AS units FROM "
                    f"{pq('grocery_prices')} WHERE category = 'Drinks' GROUP BY ALL ORDER BY w")
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(x=w["w"], y=w["promo"], name="On promotion", marker_color="#c9cdb4"))
            fig.add_trace(go.Scatter(x=w["w"], y=w["units"], name="Units a store-week", line=dict(color=MODEL,
                                                                                                    width=3)),
                          secondary_y=True)
            fig.update_yaxes(tickformat=".0%", secondary_y=False)
            plot(style(fig, "Week of the year", "", 360))
            duck_note(w, "all product-store-weeks")
        with right, st.container(border=True):
            card_head("Dearer stores sell more", "Average regular-price index and units, by store affluence.")
            s = sql(f"SELECT store, any_value(store_affluence) AS affluence, avg(price / unit_cost) AS markup, "
                    f"avg(units / store_size) AS units FROM {pq('grocery_prices')} WHERE promo = 0 GROUP BY store")
            fig = go.Figure(go.Scatter(x=s["markup"], y=s["units"], mode="markers",
                                       marker=dict(color=s["affluence"], colorscale="Blues", size=11,
                                                   line=dict(color=OUTLINE, width=1),
                                                   colorbar=dict(title="Affluence"))))
            plot(style(fig, "Price ÷ cost", "Units a week (size-adjusted)", 360, legend=False))
            st.caption("Higher prices and higher sales together: affluence drives both. A model that ignores it "
                       "concludes customers barely mind price.")

    elif step == "Features":
        finding("A control belongs in the model if it moves both price and demand: season, holidays, displays, "
                "costs, competitor prices and the store. The price itself is not a feature here; it is the "
                "treatment.")
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Why each control is there")
            st.dataframe(pd.DataFrame([
                ("Week of year, holiday", "Promotions are scheduled into peaks", "Season lifts sales"),
                ("Display", "Most promotions get a display", "A display sells on its own"),
                ("Cost index", "Regular prices pass costs on", "Inflation weeks differ in demand"),
                ("Competitor index", "Pricing reacts to rivals", "Dearer rivals send shoppers our way"),
                ("Store, affluence, size", "Affluent stores are priced higher", "and sell more"),
                ("Product, category", "Each has its own price level", "and its own base demand"),
            ], columns=["Control", "How it moves price", "How it moves demand"]), hide_index=True, width="stretch")
        with right, st.container(border=True):
            card_head("Double machine learning in three lines")
            st.markdown(card_rows([
                ("1", "Predict units from the controls, on folds the model did not train on."),
                ("2", "Predict price from the same controls, the same way."),
                ("3", "Regress what is left of units on what is left of price. The slope is the elasticity."),
            ]), unsafe_allow_html=True)
            st.caption(f"How much the controls explain, out of fold: units R² {M['r2']['units']:.2f}, price R² "
                       f"{M['r2']['price']:.2f}. What price variation remains is close to an experiment.")

    elif step == "Model":
        err = {k: float(np.mean(np.abs(cat[k] - cat["truth"]))) for k in (NAIVE_E, PRED_E, DML_E)}
        finding(f"Double ML lands within {err[DML_E]:.2f} of the true elasticity on average. The naive slope is "
                f"off by {err[NAIVE_E]:.2f}, in both directions, and the predictive model by {err[PRED_E]:.2f}: "
                "it forecasts sales well and gets the effect of price badly wrong.")
        kpis([(DML_E, f"{err[DML_E]:.2f}", "average error by category"),
              (NAIVE_E, f"{err[NAIVE_E]:.2f}", "log units on log price, per product"),
              (PRED_E, f"{err[PRED_E]:.2f}", "HistGradientBoosting, price as a feature"),
              ("Cross-fitting", "3 folds", "GroupKFold on weeks")])
        with st.container(border=True):
            card_head("Three estimates of the same number", "Elasticity by category: % change in units for a 1% "
                                                             "price rise. Orange marks the truth; bars on Double "
                                                             "ML are 95% intervals.")
            plot(elasticity_bars(cat))
        st.caption("Why the predictive model fails: it is built to forecast units, and regularisation shrinks the "
                   "price effect towards zero whenever season and displays explain the same variation. Accuracy on "
                   "sales says nothing about the accuracy of an effect.")

    elif step == "Evaluate":
        p = prod.copy()
        within = float(np.mean(np.abs(p[DML_E] - p["truth"]) <= 1.96 * p["se"]))
        finding(f"Product by product, double ML tracks the truth; {within:.0%} of 95% intervals contain it. The "
                "naive estimates spread wide of the diagonal, and a price set on them would be wrong for most "
                "products.")
        left, right = st.columns(2)
        for col, k, color in ((left, DML_E, MODEL), (right, NAIVE_E, "#9aa08c")):
            with col, st.container(border=True):
                card_head(f"{k} against the truth", "One dot per product. On the line is right.")
                fig = go.Figure()
                lo, hi = float(p[["truth", k]].min().min()) - .2, float(p[["truth", k]].max().max()) + .2
                fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#9aa08c",
                                                                                          dash="dash"),
                                         showlegend=False))
                fig.add_trace(go.Scatter(x=p["truth"], y=p[k], mode="markers", text=p.index,
                                         marker=dict(color=color, size=9, line=dict(color=OUTLINE, width=1)),
                                         error_y=dict(type="data", array=1.96 * p["se"], thickness=1)
                                         if k == DML_E else None, showlegend=False))
                plot(style(fig, "True elasticity", "Estimated", 380, legend=False))
        st.caption("Outside a synthetic dataset the truth is unknown. The Measure step shows how a store-level "
                   "price test checks the estimate before the whole chain moves.")

    elif step == "Predict":
        c = st.columns([2, 3])
        with c[0]:
            pick = st.selectbox("Product", list(base.index), key="pr_product")
            chg = slider_box("Regular price change (%)", -20, 20, None, "pr_change", 1)
        r = base.loc[pick]
        e, se = float(prod.loc[pick, DML_E]), float(prod.loc[pick, "se"])
        ks = np.linspace(.8, 1.2, 81)
        units = lambda el: r["units"] * ks ** el  # noqa: E731
        k = 1 + chg / 100
        finding(f"{pick} ({r['category']}): elasticity {e:.2f} ± {1.96 * se:.2f}. A {chg:+d}% price change moves "
                f"units by about {k ** e - 1:+.1%} and margin by {aud((r['price'] * k - r['cost']) * r['units'] * k ** e - (r['price'] - r['cost']) * r['units'])} a year.")
        with c[1], st.container(border=True):
            card_head("Margin a year at each regular price", "Shaded: the 95% range of the estimate. Dashed: the "
                                                             "truth.")
            mg = lambda el: (r["price"] * ks - r["cost"]) * units(el)  # noqa: E731
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=r["price"] * ks, y=mg(e + 1.96 * se), line=dict(width=0), showlegend=False,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=r["price"] * ks, y=mg(e - 1.96 * se), fill="tonexty",
                                     fillcolor="rgba(58,123,213,.16)", line=dict(width=0), name="95% range"))
            fig.add_trace(go.Scatter(x=r["price"] * ks, y=mg(e), name=DML_E, line=dict(color=MODEL, width=3)))
            fig.add_trace(go.Scatter(x=r["price"] * ks, y=mg(r["truth"]), name="Truth",
                                     line=dict(color=INK, dash="dash")))
            fig.add_trace(marker(r["price"] * k, float((r["price"] * k - r["cost"]) * r["units"] * k ** e),
                                 "Your price"))
            fig.add_vline(x=r["price"], line_dash="dot", line_color="#9aa08c", annotation_text="today")
            fig.update_xaxes(tickprefix="A$")
            fig.update_yaxes(tickprefix="A$", tickformat="~s")
            plot(style(fig, "Regular price", "Margin a year", 380))

    elif step == "Act":
        with st.container(border=True):
            guard = slider_box("Guardrail: the most a regular price may move (%)", 2, 20, None, "pr_guard", 1)
        plan = price_plan(base, prod[DML_E], guard)
        gain = margin_gain(plan)
        naive_gain = margin_gain(price_plan(base, prod[NAIVE_E], guard))
        by = pd.DataFrame({"Double ML pricing": gain.groupby(plan["category"]).sum(),
                           "Naive pricing": naive_gain.groupby(plan["category"]).sum()}).reindex(PR_CATS)
        up, down = int((plan["change"] > 0.001).sum()), int((plan["change"] < -0.001).sum())
        wrong = [c for c in PR_CATS if by.loc[c, "Naive pricing"] < by.loc[c, "Double ML pricing"] - 1000]
        finding(f"Raise {up} prices and cut {down}: margin rises {aud(gain.sum())} a year on these 48 products. "
                "Staples and dairy can carry more price; premium lines are already priced past their best. "
                + (f"Priced on the naive elasticities, {' and '.join(w.lower() for w in wrong)} go the wrong way "
                   f"and the review earns {aud(naive_gain.sum())}." if wrong else
                   f"Naive elasticities earn {aud(naive_gain.sum())} at this guardrail."))
        kpis([("Margin a year", aud(gain.sum()), "Double ML pricing, judged against the truth"),
              ("On naive elasticities", aud(naive_gain.sum()), "the same guardrail"),
              ("Prices up / down", f"{up} / {down}", f"within ±{guard}%"),
              ("Units", f"{(plan['units'] * (plan['new_price'] / plan['price']) ** plan['truth']).sum() / plan['units'].sum() - 1:+.1%}",
               "volume change, the trade the category manager signs off")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Margin change by category", "A year, judged with the true elasticities.")
            fig = go.Figure()
            for k, col in (("Double ML pricing", MODEL), ("Naive pricing", "#9aa08c")):
                fig.add_trace(go.Bar(x=by.index, y=by[k], name=k, marker_color=col))
            fig.update_yaxes(tickprefix="A$", tickformat="~s")
            plot(style(fig, "", "Margin a year", 360))
        with right, st.container(border=True):
            card_head("The price list for the next review", "Largest moves first.")
            t = plan.assign(Product=plan.index, Change=plan["change"], Price=plan["new_price"]).sort_values(
                "Change", key=np.abs, ascending=False)[["Product", "category", "price", "Price", "Change"]]
            st.dataframe(t.rename(columns={"category": "Category", "price": "Today", "Price": "New"}),
                         hide_index=True, width="stretch", height=330, column_config={
                             "Today": st.column_config.NumberColumn(format="$%.2f"),
                             "New": st.column_config.NumberColumn(format="$%.2f"),
                             "Change": st.column_config.NumberColumn(format="percent")})
        st.caption("The guardrail is a business rule, not a model output: shoppers notice big jumps on staples, and "
                   "price perception is an asset. Inelastic lines always gain from a rise inside the guardrail, so "
                   "the guardrail, not the model, sets how far they go.")

    elif step == "Deploy":
        q, m = M["q"], M["m"]
        theta = cat[DML_E]

        def demand(X):
            e = theta.reindex(X["category"].astype(str)).to_numpy()
            return np.expm1(q.predict(X[PR_CONTROLS]) + e * (np.log(X["price"]) - m.predict(X[PR_CONTROLS])))

        cols = [*PR_CONTROLS, "price"]
        recent = g["week"] >= g["week"].max() - pd.Timedelta(weeks=12)
        deploy_step(
            "Pricing", "pricing", demand, g.loc[~recent, cols], g.loc[recent, cols], "the last 13 weeks",
            [("Purpose", "Units a store sells in a week at a given price; drives regular-price reviews"),
             ("Model", "Two HistGradientBoostingRegressor nuisance models (units, price) and an elasticity per "
                       "category from cross-fitted residuals (double machine learning)"),
             ("Output", "Expected units at the price given"),
             ("Trained on", f"{len(g):,} product-store-weeks, July 2024 to June 2026"),
             ("Performance", f"Category elasticities within {np.mean(np.abs(cat[DML_E] - cat['truth'])):.2f} of "
                             "the truth (synthetic)"),
             ("Limits", "Regular-price moves within the range seen; no cross-product effects (a cut on one snack "
                        "steals from another)"),
             ("Retrain", "Each quarter, and after every store price test")],
            "competitor prices down 5%", lambda X: X.assign(competitor_index=X["competitor_index"] * .95),
            "artefact['q'].predict(X) + theta * (np.log(X['price']) - artefact['m'].predict(X))")

    elif step == "Measure":
        n_st, wk, chg = 20, 8, .05
        resid_sd = float(M["resid"]["ry"].std())
        se_test = resid_sd / (np.sqrt(n_st * wk * 48 / 6) * chg)
        with st.container(border=True):
            card_head("The store price test", "Before the whole chain moves, half the stores take the new prices.")
            st.markdown(card_rows([
                ("Design", f"{n_st} stores take the new regular prices, {n_st} matched stores keep today's, for "
                           f"{wk} weeks."),
                ("Reads", f"Elasticity per category to about ±{1.96 * se_test:.2f}, enough to tell staples from "
                          "premium and to confirm the direction of every move."),
                ("Then", "Roll out by category where the test agrees; re-estimate the rest with the test weeks in "
                         "the data."),
            ]), unsafe_allow_html=True)
    walkthrough("Pricing", f"{len(g):,} synthetic product-store-weeks. Cross-fitting holds out whole weeks.")


def pr_value(D) -> dict:
    plan = price_plan(D["base"], D["prod"][DML_E], PR_GUARD)
    gain = float(margin_gain(plan).sum())
    naive = float(margin_gain(price_plan(D["base"], D["prod"][NAIVE_E], PR_GUARD)).sum())
    return dict(
        value=gain * PR_RANGE_SCALE, cur="A$", value_sub="more margin from one regular-price review, full range",
        measure_sub=f"{aud(gain)} on these 48 products; naive elasticities {aud(naive)}",
        assumptions=[f"Regular prices move at most ±{PR_GUARD}% in a review",
                     f"48 modelled products are about a tenth of the core range priced this way ({PR_RANGE_SCALE:.0f}×)",
                     "Judged with the true elasticities, known because the data is synthetic",
                     "Promotional prices and cross-product effects are out of scope"])


PR_RANGE_SCALE = 10


# ==========================================================================
# INCREMENTALITY: TravelBooker (synthetic) regional hold-out of brand-keyword search
# ==========================================================================
MARGIN_PER_BOOKING = 47        # flight commission and fee plus attachments, from the Forecasting case
DEFENSIVE_SHARE = 0.2          # brand bidding kept where competitors bid on our name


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
    fit_log()["Incrementality"] = (len(d), M["fit_secs"], "Synthetic TravelBooker regional test (this repo)")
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


def tab_incrementality():
    story("Incrementality")
    D = fit_incrementality()
    value_strip("Incrementality", in_value(D))
    d, W, M, pre = D["d"], D["W"], D["M"], D["pre"]
    keep(dict(in_keep=int(DEFENSIVE_SHARE * 100), in_margin=MARGIN_PER_BOOKING))
    step = stepper("Incrementality", "in_step", {
        "Data": "Daily bookings in 40 regions for five months before the test and the eight test weeks.",
        "Explore": "What the ad platform claims, and what the raw comparison of regions suggests. Both mislead.",
        "Features": "The design is the feature: regions chosen at random within size bands, and a long "
                    "before-period to learn from.",
        "Model": "A synthetic control: the treated regions predicted from the control regions, learned before the "
                 "test.",
        "Evaluate": "Placebo tests: the same analysis on fake tests among control regions shows what noise alone "
                    "produces.",
        "Predict": "The counterfactual for the test weeks: bookings the treated regions would have had with brand "
                   "search on.",
        "Act": "Brand-keyword spend for next year, and how the answer depends on the range of the estimate.",
        "Deploy": "Ship the read-out: the counterfactual model, its contract and a drift monitor for the next test.",
    })
    lift, lo, hi = M["lift"], *D["ci"]

    if step == "Data":
        finding(f"40 regions, {len(D['T'])} of them with brand-keyword search switched off for "
                f"{D['days'] // 7} weeks from 2 March 2026. Regions were picked at random within four size bands, "
                "so each band has three treated regions.")
        kpis([("Regions", "40", f"{len(D['T'])} treated, {len(D['C'])} control"),
              ("Before the test", f"{int(pre.sum())} days", "October 2025 to February 2026"),
              ("Test", f"{D['days']} days", "brand search off in treated regions"),
              ("Brand search spend", aud(D["spend_yr"]), "a year, nationally")])
        with st.container(border=True):
            card_head("A sample of the data", "One row per region and day.")
            st.dataframe(d.sample(10, random_state=2).sort_values(["date", "region"]), hide_index=True,
                         width="stretch")

    elif step == "Explore":
        finding(f"The ad platform credits brand search with {D['claimed']:.0%} of bookings. In the test weeks the "
                f"treated regions booked {M['naive']:+.0%} more than control regions a day, simply because the "
                "random draw gave them bigger regions. Neither number is the effect.")
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Treated and control regions move together", "Daily bookings, indexed to the average before "
                                                                   "the test = 100.")
            grp = d.groupby(["date", "treated"])["bookings"].sum().unstack()
            idx = grp / grp[pre].mean() * 100
            fig = go.Figure()
            for k, name, col in ((0, "Control regions", "#9aa08c"), (1, "Treated regions", MODEL)):
                fig.add_trace(go.Scatter(x=idx.index, y=idx[k].rolling(7).mean(), name=name,
                                         line=dict(color=col, width=2.5)))
            fig.add_vrect(x0="2026-03-02", x1="2026-04-26", fillcolor=BLUSH, opacity=.5, line_width=0,
                          annotation_text="test", annotation_position="top left")
            plot(style(fig, "", "Index (7-day average)", 360))
        with right, st.container(border=True):
            card_head("What last-click reporting claims", "Bookings credited to brand search, before the test.")
            g = sql(f"SELECT date_trunc('week', date) AS wk, sum(brand_search_last_click) AS credited, "
                    f"sum(bookings) AS bookings FROM {pq('travelbooker_geo')} WHERE period = 'Before' "
                    "GROUP BY ALL ORDER BY wk")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=g["wk"], y=g["bookings"], name="All bookings", marker_color="#c9cdb4"))
            fig.add_trace(go.Bar(x=g["wk"], y=g["credited"], name="Credited to brand search", marker_color=ALT))
            fig.update_layout(barmode="overlay")
            plot(style(fig, "", "Bookings a week", 360))
            duck_note(g, "region-days before the test")

    elif step == "Features":
        bal = d[d["period"] == "Before"].groupby("treated").agg(
            regions=("region", "nunique"), per_day=("bookings", "mean"), spend=("brand_search_spend_k", "mean"))
        finding("In a test the design does the work features do elsewhere. Random assignment within size bands "
                "balances the groups; the five months before the test are what the model learns from.")
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("How the test was set up")
            st.markdown(card_rows([
                ("Unit", "Region: big enough that a customer's search and booking fall in the same one"),
                ("Assignment", "Three regions at random from each of four size bands"),
                ("Treatment", "Brand-keyword search off; generic search, brand and discounts unchanged"),
                ("Length", f"{D['days'] // 7} weeks, set in advance from the power analysis (Measure)"),
                ("Before-period", f"{int(pre.sum())} days for the model to learn how regions move together"),
            ]), unsafe_allow_html=True)
        with right, st.container(border=True):
            card_head("Balance before the test", "Random within bands keeps the groups comparable in shape, not "
                                                 "in size, which is why the model learns the relationship.")
            st.dataframe(bal.rename(index={0: "Control", 1: "Treated"}).rename(columns={
                "regions": "Regions", "per_day": "Bookings a region-day", "spend": "Brand spend (A$k a day)"}),
                width="stretch")

    elif step == "Model":
        pre_err = float(np.mean(np.abs(M["cf"][pre] / M["act"][pre] - 1)))
        coef = pd.Series(M["model"].coef_, index=D["C"]).sort_values(ascending=False)
        finding(f"Learned on the before-period, the control regions predict the treated total to within "
                f"{pre_err:.1%} a day. Synthetic control puts the effect at {lift:+.1%}; a simple "
                f"difference-in-differences says {M['did']:+.1%}; the raw comparison said {M['naive']:+.0%}.")
        kpis([("Synthetic control", f"{lift:+.1%}", "RidgeCV on control regions, log scale"),
              ("Difference-in-differences", f"{M['did']:+.1%}", "test ÷ before, treated against control"),
              ("Raw comparison", f"{M['naive']:+.0%}", "treated ÷ control, test weeks only"),
              ("Fit before the test", f"{pre_err:.1%}", "average daily error")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Actual and predicted, before and during the test", "Treated regions' daily bookings, 7-day "
                                                                          "average.")
            fig = go.Figure()
            x = W.index
            fig.add_trace(go.Scatter(x=x, y=pd.Series(M["act"]).rolling(7).mean(), name="Actual",
                                     line=dict(color=INK, width=2.5)))
            fig.add_trace(go.Scatter(x=x, y=pd.Series(M["cf"]).rolling(7).mean(), name="Synthetic control",
                                     line=dict(color=MODEL, width=2.5, dash="dot")))
            fig.add_vrect(x0="2026-03-02", x1="2026-04-26", fillcolor=BLUSH, opacity=.5, line_width=0)
            plot(style(fig, "", "Bookings a day", 360))
        with right, st.container(border=True):
            card_head("Which control regions carry the prediction", "Ridge coefficients on log bookings, largest "
                                                                    "ten.")
            fig = go.Figure(go.Bar(x=coef.head(10)[::-1], y=coef.head(10).index[::-1], orientation="h",
                                   marker_color=MODEL))
            plot(style(fig, "Coefficient", "", 360, legend=False))

    elif step == "Evaluate":
        pl = M["placebo"][12]
        finding(f"Across {len(pl)} fake tests, noise alone moved bookings by ±{D['sd']:.1%} (one standard "
                f"deviation). The real test's {lift:+.1%} is beyond {np.mean(np.abs(pl) < abs(lift)):.0%} of them: "
                f"95% interval {lo:+.1%} to {hi:+.1%}. Real, and small.")
        with st.container(border=True):
            card_head("The real effect against what noise produces", "Placebo tests: 12 control regions at a time "
                                                                     "treated as if switched off.")
            fig = go.Figure(go.Histogram(x=pl, nbinsx=30, marker_color="#c9cdb4", name="Fake tests"))
            fig.add_vline(x=lift, line_color=CONE, line_width=3, annotation_text=f"real test {lift:+.1%}")
            fig.update_xaxes(tickformat="+.0%")
            plot(style(fig, "Measured effect", "Fake tests", 340, legend=False))
        st.caption("Because the data is synthetic, the truth is known: switching off brand search cost 1.5% of "
                   "bookings. The estimate's interval contains it.")

    elif step == "Predict":
        lostb = float(M["cf"][~pre].sum() - M["act"][~pre].sum())
        claimed = float(d[(d["period"] == "Before") & (d["treated"] == 1)]["brand_search_last_click"].sum()
                        / int(pre.sum()) * D["days"])
        finding(f"Over the {D['days'] // 7} weeks the treated regions lost about {lostb:,.0f} bookings. Last-click "
                f"reporting would have predicted a loss of about {claimed:,.0f}: {claimed / max(lostb, 1):.0f}× "
                "too many. Most brand-search customers came anyway, through organic search or direct.")
        with st.container(border=True):
            card_head("Bookings lost in the treated regions, day by day", "Counterfactual minus actual, cumulative, "
                                                                          "with what last click predicted.")
            gap = pd.Series(M["cf"][~pre] - M["act"][~pre], index=W.index[~pre]).cumsum()
            lc = pd.Series(np.full((~pre).sum(), claimed / D["days"]), index=W.index[~pre]).cumsum()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=gap.index, y=gap, name="Measured (synthetic control)",
                                     line=dict(color=MODEL, width=3)))
            fig.add_trace(go.Scatter(x=lc.index, y=lc, name="Last-click claim", line=dict(color=ALT, dash="dash")))
            plot(style(fig, "", "Bookings lost, cumulative", 380))

    elif step == "Act":
        c = st.columns(2)
        with c[0]:
            keep_pct = slider_box("Brand bidding kept where rivals bid on our name (%)", 0, 100, None, "in_keep", 10)
        with c[1]:
            margin = slider_box("Margin per booking (A$)", 20, 80, None, "in_margin", 1)
        cs = brand_case(D, lift, keep_pct / 100, margin)
        rng = [brand_case(D, x, keep_pct / 100, margin)["net"] for x in (lo, lift, hi)]
        risk = (f" At the pessimistic end of the range the cut would lose {aud(-min(rng))}, so cut in two steps and "
                "re-read." if min(rng) < 0 else " Even at the pessimistic end of the range the cut pays.")
        finding(f"Each dollar on brand search returns {cs['iroas']:.2f} in margin, not the {cs['roas_claimed']:.1f} "
                f"the platform reports. Keeping {keep_pct}% as cover saves {aud(cs['saved'])} and gives up about "
                f"{cs['lost_bookings']:,.0f} bookings: {aud(cs['net'])} a year better off." + risk)
        kpis([("Return per dollar, measured", f"{cs['iroas']:.2f}", "incremental margin ÷ spend"),
              ("Return per dollar, claimed", f"{cs['roas_claimed']:.1f}", "last-click margin ÷ spend"),
              ("Spend saved", aud(cs["saved"]), "a year"),
              ("Net a year", aud(cs["net"]), f"range {aud(min(rng))} to {aud(max(rng))}")])
        with st.container(border=True):
            card_head("Net value across the range of the estimate", "If the true effect is at the pessimistic end, "
                                                                    "is the cut still right?")
            xs = np.linspace(min(lo, -0.001), 0, 40)
            fig = go.Figure(go.Scatter(x=-xs, y=[brand_case(D, x, keep_pct / 100, margin)["net"] for x in xs],
                                       line=dict(color=MODEL, width=3), name="Net a year"))
            fig.add_vrect(x0=-hi, x1=-lo, fillcolor="rgba(58,123,213,.12)", line_width=0,
                          annotation_text="95% range", annotation_position="top left")
            fig.add_hline(y=0, line_color="#9aa08c")
            fig.add_trace(marker(-lift, cs["net"], "Estimate"))
            fig.update_xaxes(tickformat=".1%")
            fig.update_yaxes(tickprefix="A$", tickformat="~s")
            plot(style(fig, "Bookings brand search really adds", "Net value a year", 360))
        st.caption("Cut in steps: half the reduction first, re-read with the always-on regional hold-out, then the "
                   "rest. The Forecasting case's paid-search estimate is updated with this result.")

    elif step == "Deploy":
        model = M["model"]
        deploy_step(
            "Incrementality", "geo-test", lambda X: np.exp(model.predict(np.log(X))),
            W.loc[pre, D["C"]], W.loc[~pre, D["C"]], "the test weeks (control regions only)",
            [("Purpose", "The bookings the treated regions would have had: the counterfactual for any test of a "
                         "lever switched off by region"),
             ("Model", f"RidgeCV on log bookings of {len(D['C'])} control regions, alpha={model.alpha_:.2g}, "
                       "chosen on TimeSeriesSplit"),
             ("Output", "Treated regions' expected bookings a day"),
             ("Trained on", f"{int(pre.sum())} days before the test"),
             ("Performance", f"Placebo spread ±{D['sd']:.1%} for 12 regions over {D['days'] // 7} weeks"),
             ("Limits", "Assumes control regions are untouched by the test (no spill-over) and that the "
                        "relationship holds through the test"),
             ("Retrain", "For every new test, on its own before-period")],
            "a promotion in control regions only", lambda X: X * 1.04,
            "np.exp(artefact['model'].predict(np.log(X)))",
            ref_label="the before-period")

    elif step == "Measure":
        mde = {k: 2.8 * float(v.std()) for k, v in M["placebo"].items()}
        weeks = np.array([2, 4, 6, 8, 12, 16])
        with st.container(border=True):
            card_head("Planning the next test", "Smallest effect a test can detect (80% power, 5% significance), "
                                                "from the placebo spread. Longer and wider tests see smaller "
                                                "effects.")
            fig = go.Figure()
            for k, col in zip(mde, (ALT, MODEL, GOOD)):
                fig.add_trace(go.Scatter(x=weeks, y=mde[k] * np.sqrt(D["days"] / 7 / weeks),
                                         name=f"{k} treated regions", line=dict(color=col, width=3)))
            fig.add_hline(y=abs(lift), line_dash="dash", line_color=CONE, annotation_text="this test's effect")
            fig.update_yaxes(tickformat=".1%")
            plot(style(fig, "Test length (weeks)", "Smallest detectable effect", 340))
            st.caption("Next: generic search, where the effect is expected to be larger. Six regions for six weeks "
                       "would do; the business loses less while it learns.")
    walkthrough("Incrementality", f"{len(d):,} synthetic region-days. Placebo tests re-run the whole analysis 120 "
                                  "times for each design.")


def in_value(D) -> dict:
    cs = brand_case(D, D["M"]["lift"])
    lo, hi = D["ci"]
    return dict(
        value=cs["net"], cur="A$", value_sub="a year from cutting brand-keyword search to defensive cover",
        measure_sub=f"measured effect {D['M']['lift']:+.1%} of bookings (95% {lo:+.1%} to {hi:+.1%})",
        assumptions=[f"Margin per booking A${MARGIN_PER_BOOKING} (flights and attachments, Forecasting case)",
                     f"{DEFENSIVE_SHARE:.0%} of brand bidding kept where competitors bid on the name",
                     f"Brand search spend {aud(D['spend_yr'])} a year; effect scales linearly with the cut",
                     "No spill-over between regions; national bookings as in the test period"])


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
    value_strip("Trips", tr_value(D))
    zones, jan = D["zones"], D["jan"]
    label = {int(r.LocationID): f"{r.Zone} ({r.Borough})" for r in zones.itertuples()}
    ids = sorted(label, key=lambda k: label[k])
    keep(dict(tr_pu=161, tr_do=132, tr_dow="Tue", tr_hour=16))
    step = stepper("Trips", "tr_step", {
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
        finding("Distance is left out on purpose. The quote is made before pickup, from the route and the time of "
                "day alone.")
        kpis([("January trips", f"{len(jan):,}", "training sample of 3.5 million"),
              ("February trips", "300,000", "test sample, the next month"),
              ("Zones", f"{len(zones)}", "official taxi zones"),
              ("Routes seen", f"{D['n_pairs']:,}", "pickup–dropoff pairs in January")])
        with st.container(border=True):
            card_head("A sample of the data", "Distance is left out on purpose: it is not known exactly at quote time.")
            st.dataframe(jan.sample(8, random_state=1).round(1), hide_index=True, width="stretch")

    elif step == "Explore":
        finding("Trips take longest in the afternoon, and most routes have only a handful of trips, so a lookup "
                "table is often guessing.")
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Trips take longest in the afternoon peak", "Every January trip, all routes. The afternoon peak is the quote "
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
            card_head("Most routes are rare", f"{g.loc['1 trip', 'Routes']:.0%} of routes were seen once: a "
                                                    "lookup table has nothing to go on. Target encoding shrinks them "
                                                    "toward their zones.")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=g.index, y=g["Routes"], name="Share of routes", marker_color="#a9c6ee"))
            fig.add_trace(go.Bar(x=g.index, y=g["Trips"], name="Share of trips", marker_color=MODEL))
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "January trips on the route", "", 380))
            duck_note(r, f"{int(r['routes'].sum()):,} January routes")

    elif step == "Features":
        finding("Rare routes borrow from their pickup and dropoff zones, so a route seen twice still gets a "
                "sensible estimate.")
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
            card_head("The encoder separates slow pickup zones from quick ones", "Encoded value (shrunk mean minutes) for the slowest and quickest "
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
        finding(f"Gradient boosting wins: {D['cands'][TR_HGB][0].mean():.2f} minutes average error, against "
                f"{D['cands'][TR_LIN][0].mean():.2f} for ridge and {D['cands'][TR_DUMMY][0].mean():.2f} for one "
                "overall median.")
        sizes, tr_mae, va_mae = D["lc"]
        c = D["cands"]
        kpis([("Boosting, 400k rows", f"{c[TR_HGB][0].mean():.2f} min", "validation MAE, January hold-out"),
              ("TargetEncoder + ridge", f"{c[TR_LIN][0].mean():.2f} min", "same split, linear in hour"),
              ("Overall median", f"{c[TR_DUMMY][0].mean():.2f} min", "DummyRegressor: the floor to beat"),
              ("More data", f"{va_mae[0].mean() - va_mae[-1].mean():.2f} min",
               f"MAE saved going from {sizes[0]:,} to {sizes[-1]:,} rows")])
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Gradient boosting beats ridge and the overall median", "100,000 January trips held out twice (ShuffleSplit). Ridge "
                                                         "cannot bend for the rush hour; boosting can.")
            names = [TR_DUMMY, TR_LIN, TR_HGB]
            plot(candidate_bars(names, [c[k][0].mean() for k in names], [c[k][0].std() for k in names],
                                "Validation MAE, minutes (lower is better)", fmt=".2f"))
        with right, st.container(border=True):
            card_head("More training data still lowers the error", "learning_curve: is more data worth it? Validation error still falls at "
                                        "400,000 trips, so training on the full month pays.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sizes, y=tr_mae.mean(1), name="Training error", mode="lines+markers",
                                     line=dict(color=GREY, dash="dot")))
            fig.add_trace(go.Scatter(x=sizes, y=va_mae.mean(1), name="Validation error", mode="lines+markers",
                                     line=dict(color=MODEL, width=3)))
            fig.update_xaxes(type="log")
            plot(style(fig, "Training trips (log)", "MAE (minutes)", 330))

    elif step == "Evaluate":
        finding(f"On February trips the quote is off by {D['mae']:.1f} minutes on average, against "
                f"{D['mae_base']:.1f} for last month's route median. {D['coverage']:.0%} of trips land inside the "
                "80% range.")
        kpis([("Test MAE (February)", f"{D['mae']:.1f} min", "model median"),
              ("January route median", f"{D['mae_base']:.1f} min", "the lookup-table baseline"),
              ("Inside the 80% range", f"{D['coverage']:.0%}", "of February trips (target 80%)"),
              ("Pinball loss P10 · P50 · P90", " · ".join(f"{D['pinball'][q]:.1f}" for q in QS),
               "mean_pinball_loss, minutes")])
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head(f"The model beats the route median in {int((D['by_hour']['model'] < D['by_hour']['base']).sum())} of 24 hours", "Mean absolute error against the January route median.")
            bh = D["by_hour"]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=bh.index, y=bh["base"], name="January route median", marker_color="#a9c6ee"))
            fig.add_trace(go.Bar(x=bh.index, y=bh["model"], name="TargetEncoder + boosting", marker_color=MODEL))
            plot(style(fig, "Pickup hour", "MAE (minutes)", 420))
        with right, st.container(border=True):
            card_head(f"The range holds {D['cover_hour'].min():.0%} to {D['cover_hour'].max():.0%} of trips, hour by hour", "Share of February trips inside the P10–P90 quote, by "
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
        finding(f"Quote {P[0.5][hour]:.0f} minutes. Eight in ten trips like this take {P[0.1][hour]:.0f} to "
                f"{P[0.9][hour]:.0f} minutes.")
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
        finding(f"Quoting the median leaves {t.iloc[1, 0]:.0%} of riders waiting longer than promised. Quoting the "
                f"P90 cuts that to {t.iloc[2, 0]:.0%}, but over-quotes by {t.iloc[2, 1]:.1f} minutes on average.")
        kpis([("Quote the median", f"{t.iloc[1, 0]:.0%} late", "riders often wait longer than promised"),
              ("Quote the P90", f"{t.iloc[2, 0]:.0%} late", f"but {t.iloc[2, 1]:.1f} min over-quoted on average"),
              ("January route median", f"{t.iloc[0, 0]:.0%} late", "the lookup-table quote"),
              ("February trips", f"{len(y):,}", "every one quoted before pickup")])
        with st.container(border=True):
            card_head("A safer quote means fewer late rides but longer promises", "The median is the most accurate quote; the P90 is the one "
                                                        "riders can trust. Many apps show a range for this reason.")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=t.index, y=t.iloc[:, 0], name=t.columns[0], marker_color=BAD,
                                 text=[f"{v:.0%}" for v in t.iloc[:, 0]], textposition="outside"))
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "", "Trips that took longer than quoted", 400, legend=False))
        st.caption(f"These figures are {len(y):,} February test trips. Value at stake applies the drop in rides "
                   f"{LATE_MIN}+ minutes late to {TRIPS_A_YEAR / 1e6:.0f} million rides a year.")
    elif step == "Deploy":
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
    elif step == "Measure":
        y, q = D["y_test"], D["quotes"]
        m = float(np.mean(y > q["Model median (P50)"] + LATE_MIN))
        b = float(np.mean(y > q["January route median"] + LATE_MIN))
        n = ab_size(b, m)
        kpis([("Late rides, control", f"{b:.1%}", "lookup-table quote"),
              ("Late rides, model", f"{m:.1%}", "expected, from the February test"),
              ("Riders per arm", f"{n:,.0f}", "to detect it with 95% confidence and 80% power"),
              ("Time to read", f"{max(1, np.ceil(2 * n / (TRIPS_A_YEAR / 365))):.0f} day(s)",
               "at New York volume; run two weeks to cover every weekday")])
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
    """Dollars as people say them: exact below A$10k, then A$767k or A$2.6m."""
    return money(x) if abs(x) >= 10_000 else ("−A$" if x < 0 else "A$") + f"{abs(x):,.0f}"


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
LENSES = {"Executive": ["Frame", "Act", "Measure"], "Practitioner": ["Frame", *STEPS, "Measure"]}
LENS_BLURBS = {
    "Frame": "The brief, agreed before any data is pulled: the decision, who owns it, how success is measured, "
             "and the judgment calls the library cannot make.",
    "Measure": "After launch: how the value is proven against a control, who watches it, and when to switch it "
               "off.",
}


def keep(defaults: dict):
    """Keep a tab's Predict settings while other steps are on screen (widgets then read them from state)."""
    for k, v in defaults.items():
        st.session_state[k] = st.session_state.get(k, v)


def lens() -> str:
    return st.session_state.get("lens") or "Executive"


def _lens_fix():
    st.session_state["lens"] = st.session_state.get("lens") or "Executive"


def lens_toggle():
    left, right = st.columns([5, 2], vertical_alignment="center")
    left.markdown('<div class="lens-note"><b>Executive</b>: the brief, the decision and how the value is proven. '
                  '<b>Practitioner</b>: the full build in ten steps.</div>', unsafe_allow_html=True)
    right.segmented_control("View", list(LENSES), key="lens", label_visibility="collapsed", width="stretch",
                            on_change=_lens_fix)


def stepper(name: str, key: str, blurbs: dict) -> str:
    """The project flow. Executive: Frame, Act, Measure. Practitioner: Frame, the eight build steps, Measure."""
    view = lens()
    steps = LENSES[view]
    labels = [f"{i} · {s}" for i, s in enumerate(steps, 1)]
    pick = st.segmented_control("Step", labels, default=labels[0], key=f"{key}_{view[:4].lower()}",
                                label_visibility="collapsed", width="stretch")
    step = steps[labels.index(pick)] if pick in labels else steps[0]
    st.markdown(f'<div class="step-blurb">{({**LENS_BLURBS, **blurbs})[step]}</div>', unsafe_allow_html=True)
    if step == "Frame":
        frame_step(name)
    elif step == "Measure":
        measure_step(name)
    return step


def card_rows(items) -> str:
    return "".join(f'<div class="card-row"><b>{k}</b><span>{gloss(str(v))}</span></div>' for k, v in items)


def frame_step(name: str):
    b = BRIEF[name]
    finding(b["frame_finding"])
    left, right = st.columns(2)
    with left, st.container(border=True):
        card_head("The brief", "Agreed with the owner before any data is pulled. The measure, baseline and owner "
                               "are in Value at stake above.")
        st.markdown(card_rows([("Decision", b["decision"]), ("Lever", b["lever"]), ("Value", b["value"])]),
                    unsafe_allow_html=True)
    with right, st.container(border=True):
        card_head("The judgment calls", "What no library decides.")
        st.markdown(card_rows([("Why this", b["chosen"]), ("Said no to", b["said_no"]),
                               ("Without ML", b["without_ml"]), ("Why not an LLM", b["llm"]),
                               ("Risks", b["risks"])]), unsafe_allow_html=True)


def measure_step(name: str):
    b = BRIEF[name]
    finding(b["measure_finding"])
    with st.container(border=True):
        card_head("Proving the value after launch", "A model is a cost until its benefit is measured against a "
                                                    "control.")
        st.markdown(card_rows([("Proof", b["proof"]), ("Measure", b["kpi"]), ("Early signal", b["leading"]),
                               ("Model health", b["health"]), ("Review", b["cadence"]),
                               ("Switch off", b["kill"]), ("Running it", b["run"])]),
                    unsafe_allow_html=True)


def value_strip(name: str, v: dict):
    """The money at the top of each case: value a year against the baseline, the measure, payback and owner."""
    build, run = BUILD_COST[name], RUN_COST[name]
    cur = v["cur"]
    net = v["value"] - run
    months = build / net * 12 if net > 0 else None
    pay = ("not on these numbers" if months is None else "under a month" if months < 1
           else f"{months:.0f} month{'' if round(months) == 1 else 's'}")
    rec = dict(value=round(float(v["value"]), -3), cur=cur)
    saved = json.loads(VALUE_FILE.read_text()) if VALUE_FILE.exists() else {}
    if saved.get(name) != rec:
        saved[name] = rec
        VALUE_FILE.parent.mkdir(parents=True, exist_ok=True)
        VALUE_FILE.write_text(json.dumps(saved, indent=1))
    b = BRIEF[name]
    base, _, base_sub = b["baseline"].partition(": ")
    tiles = [("Value a year", money(v["value"], cur), v["value_sub"], False),
             ("Measure", b["measure"].split(",")[0], v["measure_sub"], True),
             ("Baseline", base, base_sub, True),
             ("Payback", pay, f"build {money(build, cur)}, run {money(run, cur)} a year", False),
             ("Owner", b["owner"], b["lever"].lower(), True)]
    with st.container(border=True):
        st.markdown('<div class="eyebrow">Value at stake</div>', unsafe_allow_html=True)
        for col, (label, value, sub, txt) in zip(st.columns([1.1, 1.3, 1.3, 1, 1.1]), tiles):
            col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div>'
                         f'<div class="kpi-value{" txt" if txt else ""}">{value}</div>'
                         f'<div class="kpi-sub">{gloss(sub)}</div></div>', unsafe_allow_html=True)
        if v.get("note"):
            st.markdown(f'<div class="practice"><b>The call.</b> {v["note"]}</div>', unsafe_allow_html=True)
        items = "".join(f"<li>{gloss(x)}</li>" for x in v["assumptions"])
        st.markdown('<div class="assume"><div class="assume-h">Assumptions <span>· measured on data the models never '
                    f'saw; costs are illustrative and open to challenge</span></div><ul>{items}</ul></div>',
                    unsafe_allow_html=True)


LATE_MIN, LATE_COST_USD, TRIPS_A_YEAR = 5, 3.0, 40e6


def tr_value(D) -> dict:
    y, q = D["y_test"], D["quotes"]
    late = {k: float(np.mean(y > v + LATE_MIN)) for k, v in q.items()}
    m, b = late["Model median (P50)"], late["January route median"]
    return dict(
        value=(b - m) * TRIPS_A_YEAR * LATE_COST_USD, cur="US$", value_sub="fewer badly late rides than the lookup "
                                                                        "table",
        measure=f"Rides {LATE_MIN}+ min late", measure_sub=f"{m:.1%} with the model vs {b:.1%}",
        baseline="Last month's route median", baseline_sub="the lookup-table quote",
        assumptions=[f"A ride {LATE_MIN}+ minutes later than promised costs US${LATE_COST_USD:.0f} (support, "
                     "credits, riders who switch)",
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
    finding(f"Ready to ship: a {size_mb:.1f} MB file that loads in {load_s * 1000:.0f} ms and answers one "
            f"request in {np.median(lat):.1f} ms. The model card, input contract and drift check are below.")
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
                   "artefact with the scikit-learn release it was trained on, as this app's cache does.")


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
    value_strip("Lifetime value", lv_value(D))
    M, d, te = D["M"], D["d"], D["te"]
    step = stepper("Lifetime value", "lv_step", {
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
        finding(f"{D['base_rate']:.1%} of members leave within a year. The average member is worth "
                f"{aud(d['clv_3y'].mean())} over three years, but many older members cost the fund money.")
        kpis([("Members", f"{len(d):,}", "synthetic policies, one row each"),
              ("Features", f"{len(H_FEATS)}", f"{len(d.select_dtypes('category').columns)} categorical"),
              ("Lapsed within 12 months", f"{D['base_rate']:.1%}", "target 1, classification"),
              ("Three-year value", aud(d["clv_3y"].mean()), "average; target 2, regression")])
        with st.container(border=True):
            card_head("A sample of the data", "Policy, cover, price, claims and engagement at the snapshot; the last "
                                              "three columns are outcomes and are never used as features.")
            st.dataframe(d.sample(8, random_state=1), hide_index=True, width="stretch")

    elif step == "Explore":
        finding("Value falls with age because claims rise while premiums, which are community rated, do not. "
                "Members who joined through comparison sites leave most often.")
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_head("Value falls with age as claims rise", "Average value per member. Premiums are community rated, claims rise "
                                                 "with age, so the oldest members cost the fund money.")
            g = sql(f"SELECT CAST(ceil(age / 5.0) * 5 AS INT) AS hi, avg(clv_3y) AS v, count(*) AS members "
                    f"FROM {pq('health_members')} GROUP BY ALL ORDER BY hi")
            fig = go.Figure(go.Bar(x=[f"{h - 4}–{h}" for h in g["hi"]], y=g["v"],
                                   marker_color=[MODEL if v >= 0 else BAD for v in g["v"]]))
            fig.update_yaxes(tickprefix="A$", tickformat=",.0f")
            plot(style(fig, "Age", "Average three-year value", 380, legend=False))
            duck_note(g, f"{int(g['members'].sum()):,} members")
        with right, st.container(border=True):
            card_head("Comparison-site joiners leave most often", "Comparison-site joiners shop around again; corporate "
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
        top = [c.replace("_", " ") for c in pd.Series(M["mi"], index=H_FEATS).nlargest(2).index]
        finding(f"Nothing recorded after the snapshot date goes in. On their own, {top[0]} and {top[1]} say the most "
                "about who leaves.")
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
            card_head("A few columns carry most of the signal", "mutual_info_classif: how much each column tells us "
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
        finding(f"Tuned boosting ranks leavers best (ROC AUC {M['cands'][LV_HGB][0].mean():.3f}), just ahead of "
                f"logistic regression ({M['cands'][LV_LR][0].mean():.3f}). Both are far better than guessing (0.5).")
        c = M["cands"]
        kpis([("Configurations tried", f"{M['n_configs']}", f"× 3 stratified folds = {3 * M['n_configs']} fits"),
              ("Tuned boosting", f"{c[LV_HGB][0].mean():.3f}", "cross-validated ROC AUC"),
              ("Logistic regression", f"{c[LV_LR][0].mean():.3f}", "cross-validated ROC AUC"),
              ("Predict the base rate", f"{c[LV_DUMMY][0].mean():.3f}", "DummyClassifier: the floor")])
        left, right = st.columns(2)
        names = [LV_DUMMY, LV_LR, LV_HGB]
        with left, st.container(border=True):
            card_head("Tuned boosting ranks leavers best, just ahead of logistic regression", "StratifiedKFold keeps the 8% lapse rate in every fold. Higher is better; "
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
        caught10 = gains(te["lapsed_12m"].to_numpy(), D["p"]["Gradient boosting"])[1][10]
        finding(f"Contacting the riskiest 10% of members reaches {caught10:.0%} of those who leave, and the risk "
                "scores are calibrated: predicted chances match what happened.")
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
            card_head(f"The riskiest 10% of members include {caught[10]:.0%} of those who left", "Share of all leavers reached by contacting the riskiest x% of members.")
            fig = go.Figure()
            for (nm, p), col, dash in zip(D["p"].items(), [MODEL, INK], [None, "dot"]):
                fig.add_trace(go.Scatter(x=x, y=gains(te["lapsed_12m"].to_numpy(), p)[1], name=nm,
                                         line=dict(color=col, width=2.5, dash=dash)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color="#9aa08c", dash="dash")))
            fig.update_xaxes(tickformat=".0%")
            fig.update_yaxes(tickformat=".0%")
            plot(style(fig, "Share of members contacted", "Share of lapsers reached", 380))
        with right, st.container(border=True):
            card_head("Predicted risk matches what happened", "calibration_curve on held-out members: predicted risk "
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
        finding(f"This member is worth {aud(vals['mean'][j])} over three years and has a {pl[j]:.0%} chance of "
                f"leaving this year. Action: {name}.")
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
        finding(f"{(quad == 'Protect').mean():.0%} of members are both valuable and likely to leave: the Protect "
                "group. They get the retention call; the other groups get cheaper contact or none.")
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Four groups, four actions", f"3,000 held-out members. Lines at twice the portfolio lapse rate and the "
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

        st.caption(f"The grid and table show {len(te):,} test members, a quarter of the fund. Value at stake scales "
                   f"to all {len(d):,}.")
    elif step == "Deploy":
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
    elif step == "Measure":
        with st.container(border=True):
            card_head("Use and governance", "Australian private health insurance is community rated. What the "
                                            "scores may and may not be used for.")
            st.markdown(card_rows([
                ("Allowed", "Choosing who gets a retention call and a review of their cover before renewal."),
                ("Not allowed", "Price, eligibility, underwriting or claims decisions. Premiums cannot vary with a "
                                "member's health or claims; age enters price only through Lifetime Health Cover "
                                "loading, set by law."),
                ("Data", "Claims history is sensitive health information under the Privacy Act. The model uses "
                         "counts and totals only, never diagnoses."),
                ("Fairness", "Older members score as lower value because they claim more. The check below makes "
                             "sure the list does not quietly leave them out of service."),
                ("Sign-off", "The model card and this check go to the Risk and Compliance committee before each "
                             "renewal season.")]), unsafe_allow_html=True)
        p = D["p"]["Gradient boosting"]
        protect = (D["v"]["mean"] >= D["v_thr"]) & (p >= D["r_thr"])
        band = pd.cut(te["age"], [17, 30, 45, 60, 75, 120], labels=["18–30", "31–45", "46–60", "61–75", "76+"])
        y = te["lapsed_12m"].to_numpy()
        rows = []
        for b in band.cat.categories:
            m = (band == b).to_numpy()
            rows.append({"Age band": b, "Members": int(m.sum()), "Lapsed (actual)": y[m].mean(),
                         "Lapse (predicted)": p[m].mean(),
                         "ROC AUC": roc_auc_score(y[m], p[m]) if 0 < y[m].sum() < m.sum() else np.nan,
                         "On the Protect list": protect[m].mean()})
        with st.container(border=True):
            card_head("Fairness check by age band", "Is the lapse model as accurate and as well calibrated for every "
                                                    "age group, and who ends up on the Protect list?")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                "Lapsed (actual)": st.column_config.NumberColumn(format="percent"),
                "Lapse (predicted)": st.column_config.NumberColumn(format="percent"),
                "ROC AUC": st.column_config.NumberColumn(format="%.3f"),
                "On the Protect list": st.column_config.NumberColumn(format="percent")})
            st.caption("Predicted close to actual in every band means the scores are calibrated for each group. A "
                       "band missing from the Protect list is a service decision for the owner to make in the "
                       "open, not one to leave to the model.")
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
    value_strip("Upsell", up_value(D))
    M, d = D["M"], D["d"]
    keep(dict(up_parcels=90, up_growth=20, up_express=10, up_late=4, up_industry=d["industry"].cat.categories[0],
              up_platform=d["platform"].cat.categories[0], up_tickets=1, up_integrated=True, up_value=900, up_call=60))
    step = stepper("Upsell", "up_step", {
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
        finding(f"Half the accounts were called at random, so the effect of a call can be measured: "
                f"{D['ate'] * 100:+.1f} points of signing on average.")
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
        finding("A call helps some accounts and puts others off. Plain signing rates already show it.")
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
        finding("Called and not-called accounts look the same, so the randomisation held: any difference in "
                "signing comes from the call.")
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
        LL = D["learners"]
        finding(f"At a 30% call budget, both uplift designs beat the usual response list: "
                f"{LL['T-learner (two models)']:,.0f} and {LL['S-learner (one model)']:,.0f} extra contracts, against "
                f"{LL['Response model']:,.0f}.")
        L = D["learners"]
        kpis([("Called model", f"{M['arm_auc']['Called'].mean():.3f}", "ROC AUC, 3-fold CV on called accounts"),
              ("Not-called model", f"{M['arm_auc']['Not called'].mean():.3f}", "ROC AUC on the other arm"),
              ("T-learner, top 30%", f"{L['T-learner (two models)']:,.0f}", "extra signings on held-out accounts"),
              ("S-learner, top 30%", f"{L['S-learner (one model)']:,.0f}", "same budget, one model")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Both uplift designs beat the response list", "Extra contracts if the top 30% of held-out accounts were "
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
                "ahead at 30%. This case keeps the T-learner because each arm model can be validated on its own "
                "with `cross_validate`, which makes it easier to monitor and explain.")

    elif step == "Evaluate":
        LL, st_ = D["learners"], D["seg_tab"]
        finding(f"Calling the top 30% by uplift wins {LL['T-learner (two models)']:,.0f} extra contracts, against "
                f"{LL['Response model']:,.0f} for the usual list. "
                f"{st_.loc['Sleeping dog', 'size'] / st_['size'].sum():.0%} of accounts are sleeping dogs: a call "
                "makes them less likely to sign.")
        x, _, extra = D["curves"][up_name]
        k30 = int(0.3 * (len(x) - 1))
        kpis([("Extra signings, top 30%", f"{extra[k30]:,.0f}", "called by uplift score"),
              ("Response list, top 30%", f"{D['curves'][resp_name][2][k30]:,.0f}", "called by chance of signing"),
              ("Calling everyone", f"{extra[-1]:,.0f}", f"of {D['n_test']:,} held-out accounts"),
              ("Sleeping dogs", f"{D['seg_tab'].loc['Sleeping dog', 'size'] / D['seg_tab']['size'].sum():.0%}",
               "predicted to sign less if called")])
        left, right = st.columns([3, 2])
        with left, st.container(border=True):
            card_head("Ranking by uplift wins more signings than the response list",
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
        finding(f"A call moves this account from a {p0:.0%} to a {p1:.0%} chance of signing: "
                f"{(p1 - p0) * 100:+.1f} points.")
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
        finding(f"Call the top {profit[up_name][0][bu]:.0%} of accounts, ranked by uplift. Profit is "
                f"{aud(profit[up_name][2][bu])}, {aud(profit[up_name][2][bu] - profit[resp_name][2][br])} more than "
                "the usual list.")
        kpis([("Best campaign", f"Call the top {profit[up_name][0][bu]:.0%}", "ranked by uplift"),
              ("Profit, uplift list", aud(profit[up_name][2][bu]), f"{D['n_test']:,} held-out accounts"),
              ("Profit, response list", aud(profit[resp_name][2][br]),
               f"best at the top {profit[resp_name][0][br]:.0%}"),
              ("Calling everyone", aud(profit[up_name][2][-1]), "sleeping dogs included")])
        with st.container(border=True):
            card_head("Profit peaks well before calling everyone",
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
        sc = len(d) / D["n_test"]
        st.caption(f"These figures are the {D['n_test']:,} test accounts. Scaled to all {len(d):,} (×{sc:.1f}) at "
                   f"these settings, the uplift list earns {money(profit[up_name][2][bu] * sc)} a campaign against "
                   f"{money(profit[resp_name][2][br] * sc)}. Value at stake uses A${UP_MARGIN} a contract, "
                   f"A${UP_CALL} a call and {CAMPAIGNS} campaigns a year.")
    elif step == "Deploy":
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
    elif step == "Measure":
        te = D["te"]
        u = M["called"].predict_proba(te[U_FEATS])[:, 1] - M["not_called"].predict_proba(te[U_FEATS])[:, 1]
        top = u >= np.quantile(u, 0.7)
        t, yy = te["offered"].to_numpy() == 1, te["converted_90d"].to_numpy() == 1
        p1, p0 = float(yy[top & t].mean()), float(yy[top & ~t].mean())
        n = 1.96 ** 2 * (p1 * (1 - p1) + p0 * (1 - p0)) / 0.03 ** 2  # read the effect within ±3 points
        list_size = 0.3 * len(d)
        kpis([("Signing rate if called", f"{p1:.1%}", "top 30% by uplift, held-out accounts"),
              ("If not called", f"{p0:.1%}", "the same accounts in the random control"),
              ("Hold-out needed", f"{n:,.0f} accounts", "to read the call's effect within ±3 points"),
              ("Share of the call list", f"{n / list_size:.0%}", f"of {list_size:,.0f} accounts in the top 30%")])
        st.caption("The hold-out costs the margin those accounts would have added. It is the price of knowing the "
                   "campaign works, and of having fresh randomised data to retrain on.")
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


def _sticky(key: str):
    """Segmented controls can be clicked off; keep the last choice instead of showing nothing."""
    last = f"_{key}_last"
    if st.session_state.get(key) is None:
        st.session_state[key] = st.session_state.get(last)
    st.session_state[last] = st.session_state[key]


def _goto(name):
    if name in USE_CASES:
        st.session_state["case_pick"] = st.session_state["_case_pick_last"] = name
        name = "Cases"
    st.session_state["desk_tab"] = st.session_state["_desk_tab_last"] = name


def tab_start():
    st.markdown(
        '<div class="badge">Head of Data &amp; Analytics · Data strategy · AI/ML · Customer intelligence</div>'
        '<div class="hero">Models are cheap. Valuable decisions aren\'t.</div>'
        '<div class="hero-sub">scikit-learn makes a good model an afternoon\'s work. Getting value from it means '
        'solving two problems, in order. This site works through both, with six common machine learning problems '
        'as worked cases.</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    for col, (tag, title, body, target) in zip((left, right), (
            ("Problem 1", "Align to the levers that drive value",
             "Every business has a handful of levers: win, keep and grow customers, price, and the costs of "
             "serving, operating, marketing and risk. They weigh differently by industry. Choose the few problems "
             "where a better decision moves one of them, with an owner, a baseline and a way to prove it.",
             "1 · Value levers"),
            ("Problem 2", "Improve the levers with data and ML",
             "Most valuable ML falls into a few patterns: score and rank, who to treat, what a lever is worth, "
             "prove it worked, plan ahead, a number with a range. Each answers a different question and has its "
             "own trap.", "2 · ML patterns"))):
        with col, st.container(border=True):
            st.markdown(f'<div class="eyebrow">{tag}</div><div class="card-title" style="font-size:19px;'
                        f'margin:.2rem 0">{title}</div><div class="problem">{body}</div>', unsafe_allow_html=True)
            st.button(f"{target.split(' · ')[1]} →", key=f"go_{tag}", on_click=_goto, args=(target,))
    st.markdown('<div class="section-h">Six worked cases, each on one lever</div>', unsafe_allow_html=True)
    vals = saved_values()
    for row in (CASE_ORDER[:2], CASE_ORDER[2:4], CASE_ORDER[4:]):
        for col, name in zip(st.columns(2), row):
            meta, b = USE_CASES[name], BRIEF[name]
            rec = vals.get(name)
            worth = (f"{money(rec['value'], rec['cur'])} a year against {b['baseline'].split(':')[0].lower()}"
                     if rec else "open the case to compute it")
            with col, st.container(border=True):
                st.markdown(
                    f'<div class="eyebrow">{meta["industry"]}<span class="task">{b["lever"]}</span>'
                    f'<span class="task">{meta["task"]}</span></div>'
                    f'<div class="card-title" style="margin-top:.3rem">{meta["question"]}</div>'
                    + card_rows([("Decision", b["decision"]), ("Value", f'<b class="worth">{worth}</b>'),
                                 ("Owner", b["owner"])]), unsafe_allow_html=True)
                st.button(f"Open {name} →", key=f"go_{name}", on_click=_goto, args=(name,))
    left, right = st.columns(2)
    with left, st.container(border=True):
        card_head("Two ways to read each case")
        st.markdown(
            "**Executive view** (the default): three steps. *Frame* is the brief and the judgment calls, *Act* is the "
            "decision the model changes, *Measure* is how the value is proven and when to stop.\n\n"
            "**Practitioner view**: the full build in ten steps, from data and feature engineering to evaluation, "
            "deployment and drift monitoring, with the scikit-learn code.")
    with right, st.container(border=True):
        card_head("Under the hood")
        st.markdown("The scikit-learn toolkit across the six cases, how the app runs, the environment, the data "
                    "sources and a glossary of the terms with a dotted underline.")
        st.button("Under the hood →", key="go_hood", on_click=_goto, args=("Under the hood",))


def portfolio_rows() -> pd.DataFrame:
    vals = saved_values()
    rows = []
    for name in CASE_ORDER:
        rec = vals.get(name)
        v = in_aud(rec) if rec else np.nan
        fx = AUD_PER_USD if name == "Trips" else 1
        net = v - RUN_COST[name] * fx
        rows.append(dict(Idea=USE_CASES[name]["question"], Status="Built", Lever=BRIEF[name]["lever"],
                         Value=v, Weeks=BUILD_WEEKS[name],
                         Payback=BUILD_COST[name] * fx / net * 12 if net > 0 else np.nan,
                         Why=BRIEF[name]["chosen"], short=name,
                         Shown=(f"{money(rec['value'], rec['cur'])} ({money(v)})" if rec and rec["cur"] != "A$"
                                else money(v) if rec else "")))
    for x in DECLINED:
        rows.append(dict(Idea=x["name"], Status="Declined", Lever=x["lever"], Value=x["value"], Weeks=x["weeks"],
                         Payback=np.nan, Why=x["why"], short=x["name"],
                         Shown=money(x["value"]) if x["value"] > 0 else "none to measure"))
    return pd.DataFrame(rows)


LABEL_POS = {"Trips": "middle right", "Pricing": "middle left", "Forecasting": "middle right",
             "Lifetime value": "bottom center", "Upsell": "middle left", "Incrementality": "top center",
             "Real-time homepage personalisation": "top left", "Gen-AI chatbot for booking changes": "bottom center"}


def portfolio_view():
    t = portfolio_rows()
    with st.container(border=True):
        card_head("Built and declined, by value and effort", "Top left first. Value a year on a log scale; declined "
                                                             "ideas carry the value their sponsors claimed. Trips "
                                                             "is converted from US$ at 1.55.")
        fig = go.Figure()
        floor = 12_000
        for status, color, symbol in (("Built", CONE, "square"), ("Declined", "#9aa08c", "circle-open")):
            s = t[t["Status"] == status].dropna(subset=["Value"])
            fig.add_trace(go.Scatter(
                x=s["Weeks"], y=s["Value"].clip(lower=floor), mode="markers+text", name=status, text=s["short"],
                textposition=[LABEL_POS.get(n, "top center") for n in s["short"]], textfont=dict(color=INK, size=11),
                marker=dict(color=color, size=14, symbol=symbol, line=dict(color=OUTLINE, width=2))))
        fig.add_vline(x=12, line_dash="dash", line_color="#9aa08c")
        fig.add_hline(y=150_000, line_dash="dash", line_color="#9aa08c")
        fig.update_yaxes(type="log", tickprefix="A$", tickformat="~s", range=[np.log10(8_000), np.log10(2e7)],
                         tickvals=[floor, 1e5, 1e6, 1e7], ticktext=["none", "A$100k", "A$1m", "A$10m"])
        fig.update_xaxes(range=[3, 23])
        plot(style(fig, "Weeks to build", "Value a year", 400))
    with st.expander("The decisions: how each idea was scored, and why it was built or turned down"):
        body = "".join(
            f'<tr><td><b>{r.Idea}</b><br><span class="tag {r.Status.lower()}">{r.Status}</span> {r.Lever}</td>'
            f'<td>{r.Shown}</td><td>{r.Weeks}</td>'
            f'<td>{"" if pd.isna(r.Payback) else f"{r.Payback:.0f}"}</td><td>{r.Why}</td></tr>'
            for r in t.itertuples())
        st.markdown('<table class="ptable"><tr><th>Idea</th><th>Value a year</th><th>Weeks</th>'
                    f'<th>Payback (months)</th><th>Why</th></tr>{body}</table>', unsafe_allow_html=True)
        st.caption("Scoring rule: value a year × confidence that the measure can be read, ÷ weeks to build. A "
                   "problem with no named owner or no measurable outcome scores zero, however interesting it is.")


# ==========================================================================
# PROBLEM 1 (value levers) and PROBLEM 2 (ML patterns)
# ==========================================================================
INDUSTRIES = ["Travel", "Health insurance", "Logistics", "Grocery", "Ride-hailing"]
LEVER_TREE = [  # key, group, name, the decisions that move it, cases, weight 1-3 by industry, why it matters there
    ("acquire", "Revenue", "Win customers", "Which channels and offers bring new customers, at what cost",
     ["Incrementality"], (3, 2, 2, 1, 3),
     "Travel: most customers shop around every trip. Grocery: location decides most of it."),
    ("keep", "Revenue", "Keep customers", "Who gets a save offer, and when", ["Lifetime value"], (2, 3, 2, 2, 2),
     "Health insurance: a lapse loses years of premium; acquisition is costly and regulated."),
    ("grow", "Revenue", "Grow value per customer", "What to offer each customer next, and who to call",
     ["Upsell"], (2, 2, 3, 2, 1), "Logistics: a casual-rate shipper on contract is worth several times more."),
    ("price", "Revenue", "Price and margin", "Regular prices, promotions, discounts", ["Pricing"], (2, 1, 2, 3, 3),
     "Grocery: thin margins on huge volume, so a point of price is most of the profit. Health insurance: "
     "premiums are community rated, so this lever is mostly closed."),
    ("serve", "Cost", "Cost to serve", "Staffing, self-service, contact routing", [], (2, 3, 2, 1, 2),
     "Health insurance: claims and contact centres are the biggest controllable cost."),
    ("operate", "Cost", "Plan and operate", "Forecasts, capacity, stock, rosters, delivery promises",
     ["Forecasting", "Trips"], (3, 2, 3, 3, 3),
     "Logistics and ride-hailing: capacity is the product. Travel: every plan starts from the bookings forecast."),
    ("market", "Cost", "Marketing efficiency", "How the budget is split between channels and months",
     ["Incrementality", "Forecasting"], (3, 1, 1, 2, 2),
     "Travel: paid search is often the largest cost after people."),
    ("risk", "Cost", "Risk and loss", "Fraud checks, credit limits, claims review", [], (2, 3, 2, 1, 2),
     "Health insurance: claims integrity. Ride-hailing: payment fraud and safety."),
]
RUBRIC = [
    ("Lever", "Which business measure does it move?", "No lever, no project. Interesting is not a lever."),
    ("Decision", "Which decision changes, how often, and who makes it?", "Frequent decisions compound; a model "
                                                                         "nobody acts on is worth nothing."),
    ("Owner", "Which executive owns the measure and will act?", "The owner sets the threshold and signs off the "
                                                                "trade-offs."),
    ("Baseline", "What happens today without it?", "Value is the gap to the baseline, never the model's accuracy."),
    ("Measurability", "Can the gain be proven against a control?", "If it cannot be measured it cannot be "
                                                                   "defended at budget time."),
    ("Readiness", "Is the data there, and can the output reach the decision?", "Foundations first when they are "
                                                                                "missing; say so."),
]
TRAPS = [
    ("Accuracy is not value", "A model 95% accurate at a decision nobody makes is worth nothing. Value is the gap "
                              "to the baseline on the owner's measure.", "Every case's value strip"),
    ("Predicting the wrong thing", "Who is likely to buy is not who a call will change. Propensity lists pay for "
                                   "sure things and wake sleeping dogs.", "Upsell"),
    ("Correlation sold as cause", "History mixes a lever's effect with whatever drove it. Prices cut in peaks look "
                                  "more powerful than they are.", "Pricing"),
    ("Taking the platform's word", "Last-click credit counts customers who would have come anyway.",
     "Incrementality"),
    ("No owner, no decision", "Segments, dashboards and scores that change no decision are a cost, however "
                              "polished.", "Value levers: declined ideas"),
    ("One number, no range", "A single forecast hides risk; a plan needs the range and the drivers behind it.",
     "Forecasting, Trips"),
]
PATTERNS = {  # pattern: question, decision, measured by, trap, sklearn, cases
    "Score and rank": ("Who is most likely to do X?", "Who goes on a list, in what order",
                       "Hit rate in the top of the list against a hold-out",
                       "A score with no threshold, owner or capacity behind it",
                       "HistGradientBoostingClassifier, calibration_curve, roc_auc_score", ["Lifetime value"]),
    "Who to treat (uplift)": ("Whose outcome will our action change?", "Who gets the call, offer or discount",
                              "Profit of the targeted list against a random hold-out",
                              "Targeting the likely buyers, who would buy anyway",
                              "Two classifiers (T-learner) on a randomised campaign", ["Upsell"]),
    "What a lever is worth": ("How much does the outcome move when the lever moves?",
                              "Prices, budgets, discount depth", "A test that moves the lever on purpose",
                              "Reading the effect off a predictive model or a raw correlation",
                              "cross_val_predict with GroupKFold, then a residual-on-residual regression",
                              ["Pricing"]),
    "Prove it worked": ("What would have happened without it?", "Keep, cut or scale a lever",
                        "The experiment itself: randomised, with a counterfactual",
                        "Before-and-after, or comparing groups that differ anyway",
                        "RidgeCV with TimeSeriesSplit as a synthetic control; placebo tests",
                        ["Incrementality"]),
    "Plan ahead": ("What will happen, and what drives it?", "Budgets, targets, staffing, stock",
                   "Error on the total that the plan is set on, against last year plus growth",
                   "A black-box forecast nobody can reconcile or steer by",
                   "PoissonRegressor with SplineTransformer in a ColumnTransformer", ["Forecasting"]),
    "A number with a range": ("How long, how much, how many, and how sure?", "Promises, quotes, buffers",
                              "Share of outcomes beyond the promise", "Quoting the average when the decision needs "
                                                                      "a percentile",
                              "HistGradientBoostingRegressor(loss='quantile'), TargetEncoder", ["Trips"]),
    "Group and recommend": ("Which customers or products belong together?", "What to show or offer next",
                            "Click-through or basket size against a hold-out",
                            "Segments that change no decision; recommending best-sellers",
                            "KMeans, NearestNeighbors on item vectors", []),
    "Optimise a decision": ("Given the predictions, what is the best choice under constraints?",
                            "Budget splits, prices, routes, stock", "The chosen plan against the current rule",
                            "Optimising on estimates outside the range history has seen",
                            "A grid or solver on top of any model; guardrails as constraints",
                            ["Forecasting", "Pricing"]),
}
MATRIX_COLS = ["Win", "Keep", "Grow", "Price", "Serve", "Operate", "Market", "Risk"]
MATRIX = {  # (pattern, column): example; built cases in CASE_ORDER are linked
    ("Score and rank", "Win"): "Lead scoring", ("Score and rank", "Keep"): "Lifetime value",
    ("Score and rank", "Serve"): "Contact triage", ("Score and rank", "Risk"): "Fraud alerts",
    ("Who to treat (uplift)", "Keep"): "Save offers", ("Who to treat (uplift)", "Grow"): "Upsell",
    ("Who to treat (uplift)", "Win"): "First-order offers",
    ("What a lever is worth", "Price"): "Pricing", ("What a lever is worth", "Market"): "Response curves",
    ("What a lever is worth", "Grow"): "Discount depth",
    ("Prove it worked", "Market"): "Incrementality", ("Prove it worked", "Price"): "Store price tests",
    ("Prove it worked", "Serve"): "Self-service rollout",
    ("Plan ahead", "Operate"): "Forecasting", ("Plan ahead", "Serve"): "Contact volumes",
    ("Plan ahead", "Market"): "Budget phasing",
    ("A number with a range", "Operate"): "Trips", ("A number with a range", "Risk"): "Claims reserving",
    ("A number with a range", "Serve"): "Handle time",
    ("Group and recommend", "Grow"): "Next best product", ("Group and recommend", "Win"): "Lookalikes",
    ("Optimise a decision", "Market"): "Budget split", ("Optimise a decision", "Price"): "Markdowns",
    ("Optimise a decision", "Operate"): "Stock and routes",
}


def lever_page():
    st.markdown('<div class="badge">Problem 1</div>'
                '<div class="hero" style="font-size:30px">Aligning to the levers that drive value</div>'
                '<div class="hero-sub">Every business has a handful of levers that decide whether it does well. '
                'They differ by industry, so a project list copied from elsewhere usually misses. Data and ML '
                'earn their keep only when they change a decision that moves one of these levers, owned by '
                'someone who reports the result.</div>', unsafe_allow_html=True)
    keep(dict(lever_ind=INDUSTRIES[0], _lever_ind_last=INDUSTRIES[0]))
    ind = st.segmented_control("Industry", INDUSTRIES, key="lever_ind", label_visibility="collapsed",
                               on_change=_sticky, args=("lever_ind",)) or INDUSTRIES[0]
    k = INDUSTRIES.index(ind)
    st.markdown(f'<div class="card-cap">Profit = revenue (win, keep, grow, price) − cost (serve, operate, '
                f'market, risk). Dots show how much each lever matters in <b>{ind}</b>.</div>',
                unsafe_allow_html=True)
    for group in ("Revenue", "Cost"):
        st.markdown(f'<div class="section-h" style="margin-top:.6rem">{group}</div>', unsafe_allow_html=True)
        for col, (key, grp, name, dec, cases, w, why) in zip(
                st.columns(4), [x for x in LEVER_TREE if x[1] == group]):
            with col, st.container(border=True):
                dots = "".join(f'<span class="dot{" on" if i < w[k] else ""}"></span>' for i in range(3))
                tags = "".join(f'<span class="tag built">{c}</span> ' for c in cases) or \
                    '<span class="tag declined">no case yet</span>'
                st.markdown(f'<div class="lever{" top" if w[k] == 3 else ""}"><div class="card-title">{name}'
                            f'</div><div class="dots">{dots}</div><div class="card-cap">{dec}</div>'
                            f'<div style="margin-top:.3rem">{tags}</div></div>', unsafe_allow_html=True)
    with st.expander(f"Why the levers weigh differently in {ind}"):
        st.markdown(card_rows([(x[2], x[6]) for x in LEVER_TREE]), unsafe_allow_html=True)

    st.markdown('<div class="section-h">Choosing what to build</div>', unsafe_allow_html=True)
    left, right = st.columns([2, 3])
    with left, st.container(border=True):
        card_head("Six questions before any data is pulled", "An idea that fails one is fixed or dropped.")
        st.markdown(card_rows([(f"{a}", f"<b>{q}</b> {w}") for a, q, w in RUBRIC]), unsafe_allow_html=True)
    with right:
        portfolio_view()

    st.markdown('<div class="section-h">Common traps</div>', unsafe_allow_html=True)
    for row in (TRAPS[:3], TRAPS[3:]):
        for col, (title, body, where) in zip(st.columns(3), row):
            with col, st.container(border=True):
                st.markdown(f'<div class="card-title">{title}</div><div class="card-cap">{body}</div>'
                            f'<div class="eyebrow" style="margin-top:.3rem">Shown in: {where}</div>',
                            unsafe_allow_html=True)


def pattern_page():
    st.markdown('<div class="badge">Problem 2</div>'
                '<div class="hero" style="font-size:30px">Improving the levers with data and ML</div>'
                '<div class="hero-sub">Most valuable ML falls into a few patterns. Each answers a different '
                'question, supports a different decision, and has its own classic trap. The library maps them '
                'against the levers; the cases work six of them end to end.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        card_head("Patterns against levers", "Orange: a worked case in this app. Grey: a common use of the same "
                                             "pattern.")
        head = "".join(f"<th>{c}</th>" for c in MATRIX_COLS)
        body = ""
        for p in PATTERNS:
            cells = ""
            for c in MATRIX_COLS:
                v = MATRIX.get((p, c), "")
                cls = "built" if v in CASE_ORDER else "declined" if v else ""
                span = f'<span class="tag {cls}">{v}</span>' if v else ""
                cells += f"<td>{span}</td>"
            body += f"<tr><td><b>{p}</b></td>{cells}</tr>"
        st.markdown(f'<table class="ptable matrix"><tr><th>Pattern</th>{head}</tr>{body}</table>',
                    unsafe_allow_html=True)
    keep(dict(pattern_pick=list(PATTERNS)[0], _pattern_pick_last=list(PATTERNS)[0]))
    pick = st.segmented_control("Pattern", list(PATTERNS), key="pattern_pick", label_visibility="collapsed",
                                on_change=_sticky, args=("pattern_pick",)) or list(PATTERNS)[0]
    q, dec, meas, trap, sk, cases = PATTERNS[pick]
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        card_head(pick, q)
        st.markdown(card_rows([("Decision", dec), ("Measured by", meas), ("Classic trap", trap),
                               ("scikit-learn", f"<code>{sk}</code>")]), unsafe_allow_html=True)
    with right, st.container(border=True):
        if cases:
            card_head("Worked case" + ("s" if len(cases) > 1 else ""))
            for c in cases:
                st.markdown(f'<div class="card-title" style="margin-top:.4rem">{USE_CASES[c]["question"]}</div>'
                            f'<div class="card-cap">{USE_CASES[c]["industry"]} · {BRIEF[c]["lever"]}</div>',
                            unsafe_allow_html=True)
                st.button(f"Open {c} →", key=f"pat_{pick}_{c}", on_click=_goto, args=(c,))
        else:
            card_head("Not built here", "A common pattern without a worked case yet. The method is the same as "
                                        "the others: a lever, a decision, an owner, a baseline and a test.")


def tab_cases():
    keep(dict(case_pick=CASE_ORDER[0], _case_pick_last=CASE_ORDER[0]))
    pick = st.segmented_control("Case", CASE_ORDER, key="case_pick", label_visibility="collapsed", width="stretch",
                                on_change=_sticky, args=("case_pick",))
    CASE_TABS[pick or st.session_state["_case_pick_last"]]()


def tab_hood():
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
    with st.container(border=True):
        card_head("The scikit-learn toolkit in this app", "Which estimators, transformers, splitters and metrics "
                                                            "each case uses (Practitioner view).")
        rows = {}
        for name in CASE_ORDER:
            for path, _ in USE_CASES[name]["tools"]:
                rows.setdefault(path, set()).add(name)
        table = pd.DataFrame([{"Module": p.split(".")[1], "Tool": p.rsplit(".", 1)[1],
                               **{n: "●" if n in used else "" for n in CASE_ORDER}} for p, used in rows.items()]
                             ).sort_values(["Module", "Tool"])
        st.dataframe(table, hide_index=True, width="stretch", height=38 + 35 * len(table))
    with st.container(border=True):
        card_head("How the app runs")
        st.markdown(
            "The Trips case downloads NYC taxi data the first time it is opened; the other five read parquet files "
            "committed in `data/synthetic`. Explore charts are aggregated by DuckDB straight from those parquet "
            "files (all 3.5 million January taxi trips in well under a second). Each case trains its models once and "
            "saves them to `data/cache` with joblib, the pattern of training offline and loading at start. After "
            "that a case opens in seconds and every control re-scores the saved models in well under a second.")
    with st.container(border=True):
        card_head("Glossary", "The terms with a dotted underline elsewhere in the app. Hover over them for the "
                              "same definitions.")
        st.dataframe(pd.DataFrame(list(GLOSSARY.items()), columns=["Term", "Meaning"]), hide_index=True,
                     width="stretch", column_config={"Meaning": st.column_config.TextColumn(width="large")})
    tab_versions()


def tab_versions():
    import plotly
    import scipy

    with st.container(border=True):
        card_head("Environment", "What the app is running on right now.")
        st.dataframe(pd.DataFrame({
            "Package": ["Python", "scikit-learn", "numpy", "scipy", "pandas", "duckdb", "streamlit", "plotly"],
            "Version": [platform.python_version(), SK_VERSION, np.__version__, scipy.__version__, pd.__version__,
                        duckdb.__version__, st.__version__, plotly.__version__],
        }), hide_index=True, width="stretch")
    with st.container(border=True):
        card_head("Recent scikit-learn features on show")
        st.dataframe(pd.DataFrame([
            ("1.0", "SplineTransformer(extrapolation='periodic')", "Forecasting"),
            ("0.24", "cross_val_predict with GroupKFold for cross-fitting (double ML)", "Pricing"),
            ("0.18", "RidgeCV with TimeSeriesSplit as a synthetic control", "Incrementality"),
            ("0.23", "PoissonRegressor in a ColumnTransformer pipeline", "Forecasting"),
            ("1.4", "HistGradientBoosting categorical_features='from_dtype'", "Lifetime value, Upsell"),
            ("1.3", "TargetEncoder", "Trips"),
            ("1.1", "HistGradientBoostingRegressor(loss='quantile')", "Trips, Lifetime value"),
            ("1.0", "get_feature_names_out on pipelines", "Forecasting, Lifetime value"),
            ("0.24", "RandomizedSearchCV with several metrics, refit on one", "Lifetime value"),
        ], columns=["Since", "Feature", "Used in"]), hide_index=True, width="stretch")
    with st.container(border=True):
        card_head("Data sources")
        st.dataframe(pd.DataFrame([
            ("Forecasting", "Synthetic TravelBooker bookings, levers and attachments (fictional company), make_synthetic_data.py",
             "Synthetic, this repo", None),
            ("Trips", "NYC Taxi and Limousine Commission trip records", "NYC open data",
             "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"),
            ("Lifetime value", "Synthetic health fund members, make_synthetic_data.py", "Synthetic, this repo", None),
            ("Upsell", "Synthetic parcel shippers and campaign, make_synthetic_data.py", "Synthetic, this repo", None),
            ("Pricing", "Synthetic Harvest Lane grocery prices and sales, make_synthetic_data.py", "Synthetic, this repo", None),
            ("Incrementality", "Synthetic TravelBooker regional test, make_synthetic_data.py", "Synthetic, this repo", None),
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
    '<div class="brand"><div class="brand-left"><div class="brand-tile">V</div><div>'
    '<div class="brand-word">The Value Case</div>'
    '<div class="brand-sub">Machine learning that moves business measures: align to the levers that drive value, '
    'then improve them with data and ML</div></div></div>'
    '<div class="brand-right"><div><div class="brand-name">Conor Curley</div>'
    '<div class="brand-role">Head of Data &amp; Analytics</div></div>'
    '<div class="brand-links"><a href="https://www.linkedin.com/in/ccurleyds" target="_blank">LinkedIn</a>'
    '<a href="https://github.com/ConorCurleyIrl" target="_blank">GitHub</a></div></div></div>',
    unsafe_allow_html=True)
keep(dict(lens="Executive"))
CASE_TABS = {"Upsell": tab_upsell, "Lifetime value": tab_clv, "Pricing": tab_pricing,
             "Incrementality": tab_incrementality, "Forecasting": tab_forecast, "Trips": tab_trips}
TABS = {"Start here": tab_start, "1 · Value levers": lever_page, "2 · ML patterns": pattern_page,
        "Cases": tab_cases, "Under the hood": tab_hood}
keep(dict(desk_tab="Start here", _desk_tab_last="Start here"))
with st.container(key="mainnav"):
    page = st.segmented_control("Section", list(TABS), key="desk_tab", label_visibility="collapsed",
                                width="stretch", on_change=_sticky, args=("desk_tab",))
TABS.get(page or st.session_state["_desk_tab_last"], tab_start)()

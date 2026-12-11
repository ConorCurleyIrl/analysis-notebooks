"""Generate the synthetic datasets used by The Value Case.

    python make_synthetic_data.py      # writes data/synthetic/*.parquet

Five seeded generators, modelled on the public structure of Australian
industries. The company names used in the app are fictional. None of them
contains or is derived from any real company's or customer's data.

health_members.parquet
    60,000 private health insurance policies at a 30 June 2025 snapshot, with
    what happened over the next three years. Hospital tiers (Gold, Silver,
    Bronze, Basic), extras, excess, Lifetime Health Cover loading, the age-based
    discount for under-30s and the income-tested government rebate follow the
    Australian market design. Lapse rates (~9% a year) and a benefits ratio of
    roughly 85% of premium are in line with published industry statistics.
    Targets: lapsed_12m and clv_3y (discounted three-year margin, AUD).

parcel_shippers.parquet
    50,000 small-business accounts of a national parcel carrier that still pay
    casual (retail) rates. In Q4 2025 half of them, chosen at random, were
    called by an account manager and offered a contract with an Express bundle.
    Targets: offered (the randomised treatment) and converted_90d. The
    treatment effect differs by customer, so it supports uplift modelling.

travelbooker_daily.parquet
    Daily flight bookings at TravelBooker, a fictional Australian online travel
    agent, for five financial years (FY22 to FY26, July to June), plus the FY27
    plan inputs with bookings left blank. Bookings are split into new, returning
    and recovered customers, each responding differently to paid search, brand
    advertising (with carry-over), discounts, airfares, route capacity and the
    active customer base. Also: the promotional calendar, public and school
    holidays, a launched capability (pay later), last-click attribution counts,
    hotel, insurance and car attachments, and the FY26 plan as set in June 2025.

grocery_prices.parquet
    Two years of weekly unit sales, prices, promotions and displays for 48
    products in 40 stores of Harvest Lane, a fictional Australian grocery chain.
    Prices follow the pricing team's rules (discount into peaks, price up in
    affluent stores, pass on cost rises), so price is confounded with demand.
    The true elasticity of each product is included to check the models.

travelbooker_geo.parquet
    Daily bookings in 40 Australian regions, October 2025 to April 2026, with
    an eight-week test from 2 March 2026 in which brand-keyword search was
    switched off in 12 regions chosen at random within size bands.

Every effect that drives the outcomes is written out below, so the models'
explanations can be checked against the truth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "data" / "synthetic"

STATES = ["NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT"]
STATE_P = [.32, .26, .20, .11, .07, .02, .015, .005]


def _softmax_choice(rng, logits: np.ndarray, labels: list[str]) -> np.ndarray:
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    u = rng.random((len(p), 1))
    return np.asarray(labels)[(u > p.cumsum(axis=1)).sum(axis=1)]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --------------------------------------------------------------------------
# Health insurance members
# --------------------------------------------------------------------------
HOSPITAL = ["None", "Basic", "Bronze", "Silver", "Gold"]
EXTRAS = ["None", "Basic", "Mid", "Top"]
MEMBERSHIP = ["Single", "Couple", "Family", "Single parent"]
CHANNELS = ["Online", "Contact centre", "Retail store", "Comparison site", "Corporate"]
REBATE = ["Base", "Tier 1", "Tier 2", "Tier 3"]
LIFE_EVENTS = ["None", "New partner", "New baby", "Dependant aged out", "Retired", "Moved state"]


def make_health_members(n: int = 60_000, seed: int = 2025) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(np.round(rng.normal(46, 16, n)), 18, 85).astype(int)

    # membership depends on life stage
    stage = np.select([age < 30, age < 50, age < 65], [0, 1, 2], 3)
    stage_p = np.array([[.70, .25, .04, .01], [.30, .20, .40, .10], [.35, .45, .15, .05], [.40, .58, .01, .01]])
    membership = _softmax_choice(rng, np.log(stage_p[stage]), MEMBERSHIP)
    state = rng.choice(STATES, n, p=STATE_P)
    metro = rng.random(n) < np.where(np.isin(state, ["TAS", "NT"]), .45, .72)
    rebate_tier = rng.choice(REBATE, n, p=[.55, .20, .15, .10])
    income_idx = pd.Series(rebate_tier).map({r: i for i, r in enumerate(REBATE)}).to_numpy()
    couple_or_family = np.isin(membership, ["Couple", "Family"])

    # hospital tier: older, families and higher incomes buy more cover
    logit = np.tile(np.array([-.4, .35, .55, .6, .15]), (n, 1))
    logit[:, 4] += .045 * (age - 40) + .35 * couple_or_family + .3 * income_idx
    logit[:, 3] += .3 * couple_or_family + .1 * income_idx
    logit[:, 1] += -.03 * (age - 40) + .35 * (income_idx >= 1) * (age < 35)  # avoid the Medicare levy surcharge
    logit[:, 0] += -.012 * (age - 40) - .35 * income_idx
    hospital = _softmax_choice(rng, logit, HOSPITAL)

    elog = np.tile(np.array([0., .3, .55, .05]), (n, 1))
    elog[:, 3] += .5 * (membership == "Family") + .3 * (age >= 65) + .2 * income_idx
    elog[:, 2] += .3 * couple_or_family
    elog[:, 0] += .4 * (age < 30)
    elog[hospital == "None", 0] = -50  # extras-only policies must hold extras
    extras = _softmax_choice(rng, elog, EXTRAS)

    excess_p = {"None": [1, 0, 0, 0], "Basic": [.05, .2, .45, .3], "Bronze": [.1, .25, .45, .2],
                "Silver": [.2, .3, .4, .1], "Gold": [.35, .3, .3, .05]}
    excess = np.zeros(n, int)
    for tier, p in excess_p.items():
        m = hospital == tier
        excess[m] = rng.choice([0, 250, 500, 750], m.sum(), p=p)

    tenure = np.minimum(age - 18, rng.gamma(1.5, 5.5, n)).round(1)
    join_age = age - tenure
    has_lhc = (join_age > 31) & (rng.random(n) < .55) & (tenure < 10) & (hospital != "None")
    lhc_loading = np.where(has_lhc, np.minimum(2 * (np.floor(join_age) - 30), 70), 0).astype(int)
    channel = rng.choice(CHANNELS, n, p=[.32, .22, .14, .18, .14])
    payment = _softmax_choice(rng, np.column_stack([np.full(n, .9), np.full(n, -1.2), .03 * (age - 45)]),
                              ["Monthly", "Quarterly", "Annual"])

    # gross monthly premium (what the fund receives, before the government rebate)
    hosp_base = pd.Series(hospital).map({"None": 0, "Basic": 105, "Bronze": 150, "Silver": 205, "Gold": 265}).to_numpy()
    extras_base = pd.Series(extras).map({"None": 0, "Basic": 22, "Mid": 42, "Top": 70}).to_numpy()
    mult = pd.Series(membership).map({"Single": 1, "Couple": 2, "Family": 2, "Single parent": 1.75}).to_numpy()
    state_f = pd.Series(state).map(dict(zip(STATES, [1.04, 1.0, 1.02, .97, 1.03, .98, 1.0, .93]))).to_numpy()
    excess_f = pd.Series(excess).map({0: 1, 250: .95, 500: .89, 750: .84}).to_numpy()
    youth = np.where(age < 30, np.minimum(2 * (30 - np.maximum(join_age, 18)), 10) / 100, 0)
    corp = np.where(channel == "Corporate", .92, 1.0)
    premium = (hosp_base * excess_f * (1 - youth) * (1 + lhc_loading / 100) + extras_base) * mult * state_f * corp
    premium = premium.round(2)
    rebate_pct = pd.Series(rebate_tier).map({"Base": .246, "Tier 1": .164, "Tier 2": .082, "Tier 3": 0}).to_numpy()
    rebate_pct = rebate_pct * np.select([age >= 70, age >= 65], [1.33, 1.17], 1.0)
    net_premium = (premium * (1 - rebate_pct)).round(2)

    # claims in the last 12 months; persons covered drive volume, a hidden frailty drives both past and future
    persons = pd.Series(membership).map({"Single": 1, "Couple": 2, "Family": 3.6, "Single parent": 2.4}).to_numpy()
    frailty = rng.gamma(2.0, .5, n)
    cover = pd.Series(hospital).map({"None": 0, "Basic": .35, "Bronze": .6, "Silver": .85, "Gold": 1.0}).to_numpy()
    adm_rate = (.12 + .009 * np.maximum(age - 40, 0) + .18 * (age >= 65)) * cover * np.minimum(persons, 2.2) * frailty
    hospital_admissions = rng.poisson(adm_rate)
    cost_per_adm = 7600 * np.exp(.012 * (age - 40)) * (.7 + .3 * cover)
    hospital_benefits = (hospital_admissions * cost_per_adm * rng.lognormal(0, .5, n)).round(0)
    extras_rate = pd.Series(extras).map({"None": 0, "Basic": 2.5, "Mid": 5, "Top": 8}).to_numpy() * persons
    extras_claims = rng.poisson(extras_rate * rng.gamma(2.5, .4, n))
    limit = pd.Series(extras).map({"None": 0, "Basic": 600, "Mid": 1400, "Top": 2800}).to_numpy() * persons
    extras_benefits = np.minimum(extras_claims * rng.lognormal(np.log(58), .4, n), limit).round(0)

    registered = rng.random(n) < np.where(age < 50, .78, np.where(age < 65, .62, .42))
    app_logins = np.where(registered, rng.poisson(1.5 + .35 * extras_claims), 0)
    complaints = rng.poisson(.06 + .05 * hospital_admissions + .03 * (extras_claims > 8))
    price_increase = np.round(rng.normal(3.7, .7, n) + .6 * (hospital == "Gold") - .4 * (hospital == "Basic"), 1)
    ev_p = np.column_stack([
        np.full(n, 1.3),
        np.where(age < 45, -.8, -3),
        np.where((age >= 25) & (age <= 42), -.9, -9),
        np.where((age >= 48) & (age <= 62) & (membership == "Family"), -.5, -9),
        np.where((age >= 60) & (age <= 70), -.9, -9),
        np.full(n, -1.4),
    ])
    life_event = _softmax_choice(rng, ev_p, LIFE_EVENTS)
    responded = rng.random(n) < .4
    nps = np.clip(np.round(rng.normal(7.6, 1.8, n) - 2.0 * (complaints > 0) - .35 * (price_increase - 3.7)
                           + .5 * (extras_claims > 0)), 0, 10)
    nps = np.where(responded, nps, np.nan)

    # ---- truth: annual lapse hazard ----
    lapse_logit = (
        -2.35 + .9 * (age < 31) + .35 * ((age >= 31) & (age < 40)) - .055 * np.minimum(tenure, 20)
        + .65 * (channel == "Comparison site") + .25 * (channel == "Online") - .45 * (channel == "Corporate")
        - .35 * (extras_claims > 0) - .3 * (hospital_admissions > 0)
        + .3 * (price_increase - 3.7) + .7 * (complaints > 0)
        - .3 * registered - .04 * np.minimum(app_logins, 10)
        + .45 * (hospital == "None") + .35 * ((lhc_loading == 0) & (age < 31) & (hospital != "None"))
        + .55 * (life_event == "Moved state") - .45 * (life_event == "New baby") + .3 * (life_event == "Retired")
        + np.where(responded, -.35 * (nps >= 9) + .55 * (nps <= 6), 0)
        + .15 * (payment == "Monthly") + .2 * (net_premium / persons > 220)
    )
    # ---- truth: three years of margin, month by month ----
    exp_hosp = (.12 + .009 * np.maximum(age - 40, 0) + .18 * (age >= 65)) * cover * np.minimum(persons, 2.2) \
        * cost_per_adm * 1.15
    exp_extras = extras_rate * 1.0 * np.minimum(58, limit / np.maximum(extras_rate, 1e-9))
    fut_hosp = (.45 * hospital_benefits + .55 * exp_hosp * frailty) * 1.0
    fut_extras = .55 * extras_benefits + .45 * np.minimum(exp_extras, limit)
    months_retained = np.full(n, 36)
    clv = np.zeros(n)
    alive = np.ones(n, bool)
    for year in range(3):
        hazard = _sigmoid(lapse_logit + rng.normal(0, .35, n) + .05 * year)
        lapse_now = alive & (rng.random(n) < hazard)
        month_out = rng.integers(1, 13, n)
        months = np.where(lapse_now, month_out - 1, 12) * alive
        prem_y = premium * 12 * (1.037 ** year)
        claims_y = (fut_hosp * rng.lognormal(-.12, .5, n) + fut_extras * rng.lognormal(-.03, .25, n)) * (1.04 ** year)
        margin_y = prem_y - claims_y - (.085 * prem_y + 60 * persons)
        clv += margin_y * months / 12 / (1.07 ** (year + .5))
        months_retained = np.where(lapse_now, year * 12 + month_out - 1, months_retained)
        alive &= ~lapse_now
    lapsed_12m = months_retained < 12

    df = pd.DataFrame({
        "member_id": np.arange(100001, 100001 + n),
        "age": age, "state": state, "metro": metro, "membership": membership,
        "hospital_tier": hospital, "extras_tier": extras, "excess": excess,
        "tenure_years": tenure, "lhc_loading_pct": lhc_loading, "rebate_tier": rebate_tier,
        "channel": channel, "payment_frequency": payment,
        "premium_monthly": premium, "net_premium_monthly": net_premium, "price_increase_pct": price_increase,
        "hospital_admissions_12m": hospital_admissions, "hospital_benefits_12m": hospital_benefits,
        "extras_claims_12m": extras_claims, "extras_benefits_12m": extras_benefits,
        "app_registered": registered, "app_logins_90d": app_logins, "complaints_12m": complaints,
        "nps": nps, "life_event_12m": life_event,
        "lapsed_12m": lapsed_12m, "months_retained_36m": months_retained, "clv_3y": clv.round(0),
    })
    for c in ["state", "membership", "hospital_tier", "extras_tier", "rebate_tier", "channel", "payment_frequency",
              "life_event_12m"]:
        df[c] = df[c].astype("category")
    return df


# --------------------------------------------------------------------------
# Parcel shippers and the upsell campaign
# --------------------------------------------------------------------------
INDUSTRIES = ["Fashion & apparel", "Health & beauty", "Home & garden", "Electronics", "Books & hobbies",
              "Food & beverage", "B2B supplies", "Marketplace seller"]
PLATFORMS = ["Shopify", "WooCommerce", "eBay", "Amazon", "Other platform", "None (manual)"]


def make_parcel_shippers(n: int = 50_000, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    industry = rng.choice(INDUSTRIES, n, p=[.18, .14, .12, .09, .10, .07, .12, .18])
    state = rng.choice(STATES, n, p=STATE_P)
    metro = rng.random(n) < .78
    platform = rng.choice(PLATFORMS, n, p=[.30, .15, .15, .08, .07, .25])
    platform = np.where((industry == "Marketplace seller") & (rng.random(n) < .7),
                        rng.choice(["eBay", "Amazon"], n), platform)
    integrated = (platform != "None (manual)") & (rng.random(n) < .8)
    account_age = np.clip(np.round(rng.gamma(2.0, 14, n)), 1, 180).astype(int)
    ind_vol = pd.Series(industry).map({"Fashion & apparel": 45, "Health & beauty": 40, "Home & garden": 30,
                                       "Electronics": 35, "Books & hobbies": 25, "Food & beverage": 30,
                                       "B2B supplies": 55, "Marketplace seller": 50}).to_numpy()
    parcels = np.clip(np.round(rng.lognormal(np.log(ind_vol) - .2 + .3 * integrated, 1.0, n)), 1, 1500).astype(int)
    growth = np.clip(rng.normal(.10 + .12 * (platform == "Shopify") - .002 * account_age, .32, n), -.8, 2.0).round(2)
    weight = rng.lognormal(np.log(pd.Series(industry).map({
        "Fashion & apparel": .6, "Health & beauty": .5, "Home & garden": 3.0, "Electronics": 1.4,
        "Books & hobbies": .9, "Food & beverage": 2.2, "B2B supplies": 4.5, "Marketplace seller": 1.2}).to_numpy()),
        .5, n).round(2)
    express = np.clip(rng.beta(1.3, 9, n) + .08 * np.isin(industry, ["Health & beauty", "Electronics"]), 0, 1).round(3)
    intl = np.clip(rng.beta(.6, 12, n) + .05 * np.isin(industry, ["Fashion & apparel", "Marketplace seller"]), 0, 1).round(3)
    returns = np.clip(rng.beta(1.5, 20, n) + .12 * (industry == "Fashion & apparel"), 0, 1).round(3)
    regional = np.clip(rng.beta(2, 5, n) + .15 * ~metro, 0, 1).round(3)
    late = np.clip(rng.beta(1.6, 26, n) + .05 * regional, 0, 1).round(3)
    tickets = rng.poisson(.35 + 6 * late + .002 * parcels)
    price = 10.5 + 2.8 * weight + 9 * express + 28 * intl
    spend = (parcels * 12 * price * rng.lognormal(0, .1, n)).round(0)

    offered = rng.random(n) < .5
    # ---- truth: conversion without a call, and the effect of the call ----
    # accounts already integrated, large and express-heavy tend to sign anyway (sure things);
    # the call changes the mind of mid-sized, growing accounts not yet integrated (persuadables);
    # accounts with open problems resent a sales call (sleeping dogs)
    base = -3.4 + .8 * np.log(parcels / 35) + 1.0 * growth + 3.0 * express + 1.1 * integrated
    mid = np.exp(-((np.log(parcels) - np.log(90)) / .8) ** 2)  # strongest effect around 90 parcels a month
    persuadable = mid * (.6 + 1.0 * (1 - integrated) + .6 * (growth > .1))
    annoyed = 1.3 * (tickets >= 3) + 2.5 * np.maximum(late - .07, 0) / .1
    tau = 1.5 * persuadable - annoyed
    p0 = _sigmoid(base)
    p1 = _sigmoid(base + tau)
    converted = rng.random(n) < np.where(offered, p1, p0)

    df = pd.DataFrame({
        "account_id": np.arange(500001, 500001 + n),
        "industry": industry, "state": state, "metro": metro, "platform": platform, "integrated": integrated,
        "account_age_months": account_age, "parcels_per_month": parcels, "growth_yoy": growth,
        "avg_weight_kg": weight, "express_share": express, "international_share": intl, "returns_rate": returns,
        "regional_share": regional, "late_delivery_rate": late, "support_tickets_90d": tickets,
        "spend_12m": spend, "offered": offered, "converted_90d": converted,
        "true_uplift": (p1 - p0).round(4),
    })
    for c in ["industry", "state", "platform"]:
        df[c] = df[c].astype("category")
    return df


# --------------------------------------------------------------------------
# TravelBooker: daily flight bookings of a fictional online travel agent
# --------------------------------------------------------------------------
def _easter(year: int) -> pd.Timestamp:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    return pd.Timestamp(year, month, (h + l - 7 * m + 114) % 31 + 1)


def make_travelbooker_daily(seed: int = 7) -> pd.DataFrame:
    """Five financial years of actuals (FY22 to FY26, July to June) and the FY27 plan inputs.

    Bookings are generated separately for new, returning and recovered (lapsed 12+ months) customers. Each
    segment responds differently to paid search, brand, discounts, fares and the active customer base.
    FY26 rows also carry the plan that was set in June 2025, so a plan-versus-actual variance can be shown.
    FY27 rows carry only plan inputs: bookings are blank there.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-07-01", "2027-06-30", freq="D")
    n = len(dates)
    actual = dates < pd.Timestamp("2026-07-01")
    fy26 = (dates >= pd.Timestamp("2025-07-01")) & actual
    fy27 = ~actual
    t = np.arange(n) / 365.25
    doy, dow, years = dates.day_of_year.to_numpy(), dates.day_of_week.to_numpy(), range(2021, 2028)
    month = dates.month.to_numpy()

    holidays = set()
    for y in years:
        e = _easter(y)
        holidays |= {pd.Timestamp(y, 1, 1), pd.Timestamp(y, 1, 26), e - pd.Timedelta(days=2),
                     e + pd.Timedelta(days=1), pd.Timestamp(y, 4, 25), pd.Timestamp(y, 12, 25)}
    public_holiday = dates.isin(list(holidays)).astype(int)
    school = np.zeros(n, int)  # approximate NSW/VIC school holidays
    for y in years:
        e = _easter(y)
        for s, length in [(pd.Timestamp(y, 1, 1), 28), (e - pd.Timedelta(days=4), 14),
                          (pd.Timestamp(y, 6, 29), 15), (pd.Timestamp(y, 9, 22), 15),
                          (pd.Timestamp(y, 12, 19), 13)]:
            school[(dates >= s) & (dates < s + pd.Timedelta(days=length))] = 1

    sale = np.full(n, "None", dtype=object)  # the promotional calendar, planned a year ahead
    for y in years:
        sale[(dates >= pd.Timestamp(y, 12, 26)) & (dates <= pd.Timestamp(y, 12, 31))] = "Boxing Day sale"
        bf = pd.Timestamp(y, 11, 30) - pd.Timedelta(days=(pd.Timestamp(y, 11, 30).day_of_week - 4) % 7)
        sale[(dates >= bf) & (dates <= bf + pd.Timedelta(days=3))] = "Black Friday"
        sale[(dates >= pd.Timestamp(y, 5, 20)) & (dates <= pd.Timestamp(y, 5, 26))] = "Mid-year sale"
    on_sale = sale != "None"

    # ---- levers (A$ thousands a day). Budgets move month to month, which is what lets a model tell them apart
    mkey = dates.year * 12 + month
    shake = lambda lo, hi: pd.Series(mkey).map(dict(zip(np.unique(mkey), rng.uniform(lo, hi, len(np.unique(mkey))))))  # noqa: E731
    paid_search = (24 + 5 * np.sin(2 * np.pi * (doy - 10) / 365.25) + 10 * on_sale) * (1.05 ** t) \
        * shake(.65, 1.35).to_numpy()
    discount = (7 + 16 * on_sale) * shake(.5, 1.6).to_numpy()
    discount[(dates >= pd.Timestamp("2024-07-01")) & (dates < pd.Timestamp("2025-01-01"))] *= 1.6  # a discount push
    brand = np.zeros(n)
    for start in rng.choice(np.arange(0, n - 21, 7), 30, replace=False):
        brand[start:start + 14] = rng.choice([40, 60, 80])
    # FY27: last year's plan, aligned on weekday (364 days), search +5%, brand and discounts flat
    src = np.flatnonzero(fy27) - 364
    paid_search[fy27] = paid_search[src] * 1.05
    discount[fy27] = discount[src]
    brand[fy27] = brand[src]
    paid_search, discount = np.round(paid_search, 1), np.round(discount, 1)
    brand_adstock = pd.Series(brand).ewm(halflife=10).mean().to_numpy()  # brand works for weeks

    # ---- market and supply: airfares (index, FY22 = 100), routes (capacity index), the active customer base
    fare = 100 + 9 * np.clip((t - 1) / 1.2, 0, 1) + np.cumsum(rng.normal(0, .08, n))   # post-reopening fare rise
    fare[fy27] = fare[np.flatnonzero(fy27)[0] - 1] + np.linspace(0, 4.5, fy27.sum())   # FY27 plan: +4.5 points
    fare = np.round(fare, 1)
    route = np.full(n, 100.0)
    for when, size, ramp in [("2023-11-01", -4, 1), ("2025-02-01", 5, 120), ("2026-10-01", 6, 120),
                             ("2027-02-01", -3, 1)]:
        k = np.flatnonzero(dates >= pd.Timestamp(when))
        route[k] += size * np.clip(np.arange(len(k)) / ramp, 0, 1)                   # new routes ramp up
    # active customers: grows in fits and starts (retention pushes, a lost partner), so it is not just the trend
    steps = rng.normal(.005, .012, len(np.unique(mkey)))
    active = 380 * np.exp(pd.Series(mkey).map(dict(zip(np.unique(mkey), np.cumsum(steps)))).to_numpy())
    active = pd.Series(active).rolling(30, min_periods=1).mean().to_numpy().copy()
    first27 = np.flatnonzero(fy27)[0]
    active[fy27] = active[first27 - 1] * np.exp(.05 * (t[fy27] - t[first27]))
    active = np.round(active, 1)
    pay_later = np.clip((dates - pd.Timestamp("2025-03-01")).days / 60, 0, 1)        # a launched capability

    # ---- the FY26 plan, as it was set in June 2025
    plan_search, plan_discount, plan_fare, plan_route = (np.full(n, np.nan) for _ in range(4))
    plan_search[fy26] = np.where(dates[fy26] >= pd.Timestamp("2026-01-01"), paid_search[fy26] / .8, paid_search[fy26])
    plan_discount[fy26] = discount[fy26] * .75          # discounts overspent against plan
    plan_fare[fy26] = fare[fy26] - np.linspace(0, 3.5, fy26.sum())   # fares rose faster than planned
    plan_route[fy26] = route[fy26]
    k = fy26 & (dates >= pd.Timestamp("2025-11-01")) & (dates < pd.Timestamp("2026-02-01"))
    plan_route[k] += 3  # a new route planned for November opened in February

    # ---- truth, by customer segment (log scale)
    season = .16 * np.cos(2 * np.pi * (doy - 15) / 365.25) + .06 * np.cos(4 * np.pi * (doy - 60) / 365.25)
    cal = (np.array([.10, .07, .03, 0, -.06, -.16, .02])[dow] - .22 * public_holiday + .06 * school
           - .5 * (month == 12) * (dates.day >= 20) * ~on_sale
           + pd.Series(sale).map({"None": 0, "Black Friday": .18, "Mid-year sale": .12,
                                  "Boxing Day sale": .22}).to_numpy())
    ls, ld = np.log1p(paid_search), np.log1p(discount)
    seg = {  # level, paid search, brand (per A$10k adstock), discount, search x discount, fare elasticity, active base
        "new":       (1200, .16, .040, .03, .0, -1.3, 0.0),
        "returning": (1500, .05, .015, .06, .0, -.7, 1.0),
        "recovered": (240, .08, .025, .10, .0, -1.0, .4),
    }
    ar = np.zeros(n)
    eps = rng.normal(0, .02, n)
    for i in range(1, n):
        ar[i] = .6 * ar[i - 1] + eps[i]  # demand shocks persist for days
    out = {}
    for name, (lvl, b_s, b_b, b_d, b_x, el, b_a) in seg.items():
        eta = (np.log(lvl) + .03 * t + season + cal + b_s * ls + b_b * brand_adstock / 10 + b_d * ld
               + b_x * ls * ld + el * np.log(fare / 100) + .9 * np.log(route / 100) + .03 * pay_later
               + b_a * np.log(active / 380))
        out[name] = rng.poisson(np.exp(eta + ar)).astype(float)
    bookings = out["new"] + out["returning"] + out["recovered"]

    # what last-click attribution records: discount-code and paid-search-click bookings
    code_bookings = rng.binomial(bookings.astype(int), np.clip(.02 + .011 * discount, 0, .6)).astype(float)
    search_click = rng.binomial(bookings.astype(int), np.clip(.08 + .006 * paid_search, 0, .5)).astype(float)

    # attachments: hotel, travel insurance and car hire per booking
    new_share = out["new"] / np.maximum(bookings, 1)
    disc_share = code_bookings / np.maximum(bookings, 1)
    summer = np.cos(2 * np.pi * (doy - 15) / 365.25)
    rates = {"hotel_attach": .13 + .02 * summer + .03 * new_share - .05 * disc_share,
             "insurance_attach": .19 + .015 * summer - .03 * disc_share,
             "car_attach": .06 + .02 * summer + .01 * new_share}
    attach = {k: rng.binomial(bookings.astype(int), np.clip(r, .01, .9)).astype(float) for k, r in rates.items()}
    avg_fare = np.round(320 * fare / 100 * np.exp(rng.normal(0, .01, n)), 2)

    blank = lambda a: np.where(actual, a, np.nan)  # noqa: E731
    return pd.DataFrame({
        "date": dates, "fy": np.where(month >= 7, dates.year + 1, dates.year),
        "bookings": blank(bookings), "new_bookings": blank(out["new"]),
        "returning_bookings": blank(out["returning"]), "recovered_bookings": blank(out["recovered"]),
        "discount_code_bookings": blank(code_bookings), "paid_search_click_bookings": blank(search_click),
        **{k: blank(v) for k, v in attach.items()},
        "public_holiday": public_holiday, "school_holidays": school,
        "sale": pd.Categorical(sale, categories=["None", "Black Friday", "Mid-year sale", "Boxing Day sale"]),
        "paid_search_k": paid_search, "brand_k": brand, "discount_k": discount,
        "fare_index": fare, "avg_fare_aud": avg_fare, "route_index": np.round(route, 2),
        "active_customers_k": active, "pay_later": np.round(pay_later, 3),
        "plan_paid_search_k": np.round(plan_search, 1), "plan_discount_k": np.round(plan_discount, 1),
        "plan_fare_index": np.round(plan_fare, 1), "plan_route_index": plan_route,
    })


CATEGORIES = {  # true price elasticity, base units a store-week, unit cost (A$), seasonal peak week
    "Staples": (-0.5, 60, 2.10, None), "Dairy": (-0.8, 45, 2.60, None), "Produce": (-1.2, 50, 1.80, 2),
    "Snacks": (-1.9, 30, 1.90, 51), "Drinks": (-1.6, 35, 1.40, 3), "Premium": (-2.5, 12, 6.50, 51),
}
MARKUP = {"Staples": 1.35, "Dairy": 1.4, "Produce": 1.6, "Snacks": 2.1, "Drinks": 2.7, "Premium": 2.0}  # today's rules


def make_grocery_prices(seed: int = 11) -> pd.DataFrame:
    """Two years of weekly unit sales and prices at Harvest Lane, a fictional Australian grocery chain.

    48 products in six categories, 40 stores, July 2024 to June 2026. Prices are not random: the pricing team
    discounts into seasonal peaks, prices higher in affluent stores that also sell more, and passes cost rises
    on. So price is correlated with demand, which is what makes a naive elasticity wrong. Every driver of price
    is recorded, so it can be controlled for.
    """
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2024-07-01", periods=104, freq="W-MON")
    stores = pd.DataFrame({"store": [f"S{i:02d}" for i in range(40)],
                           "affluence": np.round(rng.normal(0, 1, 40), 2),
                           "size": np.round(np.exp(rng.normal(0, .35, 40)), 2)})
    prods = []
    for cat, (el, base, cost, _) in CATEGORIES.items():
        for j in range(8):
            prods.append(dict(product=f"{cat[:3].upper()}-{j + 1}", category=cat,
                              true_elasticity=round(el + rng.normal(0, .15), 2),
                              base=base * np.exp(rng.normal(0, .3)), cost=round(cost * np.exp(rng.normal(0, .15)), 2)))
    prods = pd.DataFrame(prods)
    g = (prods.merge(stores, how="cross").merge(pd.DataFrame({"week": weeks}), how="cross"))
    n = len(g)
    woy = g["week"].dt.isocalendar().week.to_numpy().astype(int)
    peak = g["category"].map({k: v[3] for k, v in CATEGORIES.items()}).to_numpy()
    season = np.where(pd.isna(peak), 0, .35 * np.cos(2 * np.pi * (woy - np.nan_to_num(peak.astype(float))) / 52))
    holiday = np.isin(woy, [51, 52, 1, 13, 14]).astype(int)           # Christmas, New Year, Easter
    cost_index = 100 + 6 * (g["week"] - weeks[0]).dt.days.to_numpy() / 728 + rng.normal(0, .5, n)  # food inflation
    comp = np.round(100 + rng.normal(0, 2.5, n), 1)

    # how the pricing team sets prices (the confounding)
    markup = g["category"].map(MARKUP).to_numpy()
    regular = g["cost"].to_numpy() * markup * cost_index / 100 * np.exp(.04 * g["affluence"].to_numpy())
    promo_p = 1 / (1 + np.exp(-(-2.4 + 2.2 * season + 1.2 * holiday)))             # promote into peaks
    promo = rng.random(n) < promo_p
    depth = np.where(promo, rng.choice([.15, .2, .25, .3, .35], n), 0)
    display = (promo & (rng.random(n) < .7)).astype(int)                            # most promos get a display
    price = np.round(regular * (1 - depth) * np.exp(rng.normal(0, .02, n)), 2)

    # truth
    el = g["true_elasticity"].to_numpy()
    log_u = (np.log(g["base"].to_numpy() * g["size"].to_numpy()) + .25 * g["affluence"].to_numpy()
             + season + .3 * holiday + .35 * display
             + el * np.log(price / (g["cost"].to_numpy() * markup))
             - .6 * el * np.log(comp / 100)                                         # dearer rivals help us
             + rng.normal(0, .12, n))
    units = rng.poisson(np.exp(log_u))
    return pd.DataFrame({
        "week": g["week"], "store": g["store"], "product": g["product"], "category": g["category"],
        "units": units, "price": price, "regular_price": np.round(regular, 2), "promo": promo.astype(int),
        "promo_depth": depth, "display": display, "unit_cost": np.round(g["cost"].to_numpy() * cost_index / 100, 2),
        "cost_index": np.round(cost_index, 1), "competitor_index": comp, "store_affluence": g["affluence"],
        "store_size": g["size"], "holiday": holiday, "true_elasticity": g["true_elasticity"],
    })


REGIONS = ["Sydney City", "Sydney North", "Sydney South", "Sydney West", "Central Coast", "Newcastle", "Hunter",
           "Illawarra", "NSW North Coast", "NSW Regional", "Canberra", "Melbourne City", "Melbourne East",
           "Melbourne North", "Melbourne West", "Melbourne South", "Geelong", "Ballarat", "Bendigo",
           "VIC Regional", "Brisbane City", "Brisbane North", "Brisbane South", "Gold Coast", "Sunshine Coast",
           "Toowoomba", "Townsville", "Cairns", "QLD Regional", "Adelaide North", "Adelaide South", "SA Regional",
           "Perth North", "Perth South", "Mandurah", "WA Regional", "Hobart", "Launceston", "Darwin",
           "Alice Springs"]


def make_travelbooker_geo(seed: int = 23) -> pd.DataFrame:
    """A regional hold-out test at TravelBooker: brand-keyword search switched off in 12 of 40 regions.

    Daily bookings by region from October 2025 to April 2026. From 2 March 2026, for eight weeks, brand-keyword
    paid search was turned off in 12 regions chosen at random within size bands. Last-click reporting credits
    brand search with about one booking in six; most of those customers were searching for TravelBooker by name
    and would have booked anyway. The true incremental effect is about 1.5% of bookings.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-10-01", "2026-04-26", freq="D")
    test_start, test_end = pd.Timestamp("2026-03-02"), pd.Timestamp("2026-04-26")
    size = np.sort(np.exp(rng.normal(0, .9, len(REGIONS))))[::-1] * 95          # bookings a day, largest first
    band = np.arange(len(REGIONS)) // 10                                          # four size bands of ten
    treated = np.zeros(len(REGIONS), int)
    for b in range(4):
        treated[rng.choice(np.flatnonzero(band == b), 3, replace=False)] = 1
    doy, dow = dates.day_of_year.to_numpy(), dates.day_of_week.to_numpy()
    national = (.16 * np.cos(2 * np.pi * (doy - 15) / 365.25) + np.array([.10, .07, .03, 0, -.06, -.16, .02])[dow])
    shock = np.zeros(len(dates))
    for i in range(1, len(dates)):
        shock[i] = .7 * shock[i - 1] + rng.normal(0, .03)                         # national demand shocks
    state = np.array([r.split()[0] if r.split()[0] in ("NSW", "VIC", "QLD", "SA", "WA") else
                      {"Sydney": "NSW", "Central": "NSW", "Newcastle": "NSW", "Hunter": "NSW", "Illawarra": "NSW",
                       "Canberra": "ACT", "Melbourne": "VIC", "Geelong": "VIC", "Ballarat": "VIC", "Bendigo": "VIC",
                       "Brisbane": "QLD", "Gold": "QLD", "Sunshine": "QLD", "Toowoomba": "QLD", "Townsville": "QLD",
                       "Cairns": "QLD", "Adelaide": "SA", "Perth": "WA", "Mandurah": "WA", "Hobart": "TAS",
                       "Launceston": "TAS", "Darwin": "NT", "Alice": "NT"}[r.split()[0]] for r in REGIONS])
    state_shock = {s: np.convolve(rng.normal(0, .02, len(dates)), np.ones(7) / 7, "same") for s in set(state)}
    rows = []
    for k, region in enumerate(REGIONS):
        local = rng.normal(0, .04) * np.sin(2 * np.pi * (doy + rng.integers(0, 365)) / 365.25)
        off = (treated[k] == 1) & (dates >= test_start) & (dates <= test_end)
        mu = size[k] * np.exp(national + shock + state_shock[state[k]] + local - .015 * off)
        b = rng.poisson(mu)
        brand_spend = np.where(off, 0, np.round(size[k] * .0025 * np.exp(rng.normal(0, .05, len(dates))), 3))
        last_click = np.where(off, 0, rng.binomial(b, .17))                       # what the ad platform reports
        rows.append(pd.DataFrame({"date": dates, "region": region, "state": state[k], "size_band": band[k] + 1,
                                  "treated": treated[k], "bookings": b, "brand_search_spend_k": brand_spend,
                                  "brand_search_last_click": last_click}))
    d = pd.concat(rows, ignore_index=True)
    d["period"] = np.where(d["date"] < test_start, "Before", "Test")
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("health_members", make_health_members), ("parcel_shippers", make_parcel_shippers),
                     ("travelbooker_daily", make_travelbooker_daily),
                     ("grocery_prices", make_grocery_prices), ("travelbooker_geo", make_travelbooker_geo)]:
        df = fn()
        path = OUT / f"{name}.parquet"
        df.to_parquet(path, index=False, compression="zstd")
        print(f"{path.name}: {len(df):,} rows, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

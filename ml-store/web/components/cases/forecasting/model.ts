// The FY27 planner, exactly as scenario(), decompose() and optimise_budget() in models.py. Each customer type's model
// is a Poisson GLM, so log bookings is the rest of the model plus one term per driver:
//   c_search log1p(search) + c_discount log1p(discount) + c_brand adstock + c_fare log(fare) + c_route log(route).
// export_data.py writes the rest per day (model/forecasting/plan.parquet) and the coefficients (case JSON), and
// checks that this arithmetic rebuilds the Python scenarios to 1e-9 before it writes them.

export type PlanRow = {
  date: string; month: string; m: number; search: number; discount: number; brand: number;
  a_hist: number; a_plan: number; fare: number; route: number; ramp: number;
  rest_new: number; rest_returning: number; rest_recovered: number;
  att_hotel: number; att_insurance: number; att_car: number;
};
type Coef = { search: number; discount: number; brand: number; fare: number; route: number };
export type Model = {
  coef: Record<string, Coef>; // by segment label: New, Returning, Recovered
  attach: { col: string; name: string; margin: number; new_share: number; disc: number }[];
  route_prev: number; ref: { fare_index: number; route_index: number };
};
export type Consts = { commission: number; fee: number; contact: number; handle: number };
export type Args = { search: number; brand: number; discount: number; fare: number; routes: boolean; init: boolean; init_size: number };
export const PLAN_ARGS: Args = { search: 0, brand: 0, discount: 0, fare: 0, routes: true, init: true, init_size: 2 };

const SEG: [string, keyof PlanRow][] = [["New", "rest_new"], ["Returning", "rest_returning"], ["Recovered", "rest_recovered"]];
export const BRIDGE = ["Base", "Paid search", "Discounts", "Search and discount together", "Brand", "Price pressure",
  "Route changes", "New initiatives"] as const;

export type Scenario = {
  bookings: number; margin: number; spend: number; contribution: number;
  bridge: Record<string, number>;
  daily: { forecast: number[]; attach: number[]; margin: number[]; seg: Record<string, number[]> };
};

export function scenario(rows: PlanRow[], M: Model, K: Consts, a: Args, withBridge = true): Scenario {
  const n = rows.length;
  const bridge: Record<string, number> = Object.fromEntries(BRIDGE.map((k) => [k, 0]));
  const seg: Record<string, number[]> = Object.fromEntries(SEG.map(([s]) => [s, new Array(n)]));
  const forecast = new Array(n), attach = new Array(n), margin = new Array(n);
  const lf0 = Math.log(M.ref.fare_index), lr0 = Math.log(M.ref.route_index);
  let bookings = 0, mTot = 0, spend = 0;
  for (let i = 0; i < n; i++) {
    const r = rows[i];
    const S = r.search * (1 + a.search / 100), D = r.discount * (1 + a.discount / 100);
    const A = r.a_hist + (1 + a.brand / 100) * r.a_plan, F = r.fare + a.fare;
    const R = a.routes ? r.route : M.route_prev;
    const up = a.init ? (a.init_size / 100) * r.ramp : 0;
    const lS = Math.log1p(S), lD = Math.log1p(D), lF = Math.log(F), lR = Math.log(R);
    let pred = 0;
    for (const [s, k] of SEG) {
      const c = M.coef[s];
      const f = (r[k] as number) + c.search * lS + c.discount * lD + c.brand * A + c.fare * lF + c.route * lR;
      const p = Math.exp(f);
      pred += p;
      seg[s][i] = p * (1 + up);
      if (!withBridge) continue;
      // decompose(): each driver's log effect, the gap to the base shared out in proportion to it
      const sa = c.search * lS, sb = c.discount * lD, br = c.brand * A, pr = c.fare * (lF - lf0), ro = c.route * (lR - lr0);
      const total = sa + sb + br + pr + ro;
      const base = p * Math.exp(-total);
      const share = Math.abs(total) > 1e-9 ? (p - base) / total : 0;
      bridge["Base"] += base;
      bridge["Brand"] += br * share;
      bridge["Price pressure"] += pr * share;
      bridge["Route changes"] += ro * share;
      const lev = (sa + sb) * share;
      const rs = 1 - Math.exp(-sa), rd = 1 - Math.exp(-sb), rsd = 1 - Math.exp(-sa - sb);
      const w = rsd > 1e-9 ? 1 / rsd : 0;
      bridge["Paid search"] += lev * (rsd - rd) * w;
      bridge["Discounts"] += lev * (rsd - rs) * w;
      bridge["Search and discount together"] += lev * (rs + rd - rsd) * w;
    }
    const tot = pred * (1 + up);
    bridge["New initiatives"] += pred * up;
    const share = seg["New"][i] / tot;
    let att = 0, attM = 0;
    for (const x of M.attach) {
      const rate = Math.min(1, Math.max(0, (r[`att_${x.col}` as keyof PlanRow] as number) + x.new_share * share + x.disc * lD));
      att += rate * tot;
      attM += rate * tot * x.margin;
    }
    const mg = tot * ((320 * F) / 100 * K.commission + K.fee) + attM;
    forecast[i] = tot; attach[i] = att; margin[i] = mg;
    bookings += tot; mTot += mg;
    spend += (S + r.brand * (1 + a.brand / 100) + D) * 1000;
  }
  return { bookings, margin: mTot, spend, contribution: mTot - spend, bridge, daily: { forecast, attach, margin, seg } };
}

/** optimise_budget(): the same total budget split differently, each lever within ±50% of the plan. */
export function optimise(rows: PlanRow[], M: Model, K: Consts, fare: number, routes: boolean) {
  const sum = (k: "search" | "brand" | "discount") => rows.reduce((t, r) => t + r[k], 0);
  const S = sum("search"), B = sum("brand"), Dc = sum("discount");
  const fixed = { fare, routes, init: false, init_size: 0 };
  const base = scenario(rows, M, K, { search: 0, brand: 0, discount: 0, ...fixed }, false).contribution;
  let best = { c: base, search: 0, brand: 0, discount: 0 };
  for (let s = -50; s <= 50; s += 10) {
    for (let b = -50; b <= 50; b += 10) {
      const rest = S + B + Dc - S * (1 + s / 100) - B * (1 + b / 100);
      const dd = (rest / Dc - 1) * 100;
      if (dd < -50 || dd > 50) continue;
      const c = scenario(rows, M, K, { search: s, brand: b, discount: dd, ...fixed }, false).contribution;
      if (c > best.c) best = { c, search: s, brand: b, discount: dd };
    }
  }
  return { gain: best.c - base, search: best.search, brand: best.brand, discount: best.discount };
}

/** Monthly totals in plan order (July first), keyed by the "Jul 26" labels. */
export function byMonth(rows: PlanRow[], v: number[]) {
  const out = new Map<string, number>();
  rows.forEach((r, i) => out.set(r.month, (out.get(r.month) ?? 0) + v[i]));
  return [...out].map(([month, value]) => ({ month, value }));
}

/** What the plan hands to other teams: rostering, the fare sensitivity, the months paid search pays most. */
export function handoffs(rows: PlanRow[], M: Model, K: Consts, a: Args, sc: Scenario) {
  const months = byMonth(rows, sc.daily.forecast);
  const peak = months.reduce((x, y) => (y.value > x.value ? y : x));
  const quiet = months.reduce((x, y) => (y.value < x.value ? y : x));
  const bump = scenario(rows, M, K, { ...a, fare: a.fare + 1 }, false);
  // Extra bookings a day from A$1k more paid search on each day of a calendar month (no initiative uplift)
  const extra = new Array(13).fill(0), days = new Array(13).fill(0);
  for (const r of rows) {
    const S = r.search * (1 + a.search / 100), D = r.discount * (1 + a.discount / 100);
    const A = r.a_hist + (1 + a.brand / 100) * r.a_plan, F = r.fare + a.fare, R = a.routes ? r.route : M.route_prev;
    for (const [s, k] of SEG) {
      const c = M.coef[s];
      const f = (r[k] as number) + c.search * Math.log1p(S) + c.discount * Math.log1p(D) + c.brand * A + c.fare * Math.log(F) + c.route * Math.log(R);
      extra[r.m] += Math.exp(f) * (Math.exp(c.search * (Math.log1p(S + 1) - Math.log1p(S))) - 1);
    }
    days[r.m] += 1;
  }
  const NAMES = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const best = [...Array(12).keys()].map((i) => i + 1).sort((x, y) => extra[y] / days[y] - extra[x] / days[x]).slice(0, 3);
  const hours = (b: number) => (b * K.contact * K.handle) / 60;
  return {
    peakMonth: peak.month, peakHours: hours(peak.value), quietHours: hours(quiet.value),
    perFarePoint: sc.bookings - bump.bookings, bestMonths: best.map((m) => NAMES[m]),
  };
}

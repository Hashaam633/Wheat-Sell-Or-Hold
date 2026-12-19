"""
Safety-first farmer (exploratory, v1.15; suggested by Cory Walters, University of Nebraska-Lincoln, December 2026).

A safety-first farmer cares first about not selling below a reference point: the cost of producing the grain (breakeven),
or breakeven plus a set return. Rule SF is Telser's safety-first rule with Roy's rule as fallback, decided each month like
rule B (decisions_v3.decide):
  options: sell now, or wait until month k + h (h = 1 .. 8 - k). For each option the forecast gives the value V as in rule B
  (value(R, k, r, lam): the sale price after loss in store, storage cost and interest, in units of the May price) and the
  chance P(V < b) that the sale falls short of the reference point b = reference price / May price (both Rs per 40 kg).
  An option is safe if P(V < b) <= alpha. Among safe options the farmer takes the one with the highest expected value. If no
  option is safe, he takes the one with the lowest P(V < b) (Roy's rule; ties: highest expected value), or, in one variant,
  simply the highest expected value. He sells if 'sell now' is chosen (ties between selling now and waiting: sell, as in rule B).
  Point advice treats the median as certain, so its P(V < b) is 0 or 1; probabilistic advice uses the same 100 draws per
  forecast as rule B. Without a reference point (b = -inf) rule SF is rule B for a risk-neutral farmer (checked below).
  Discounting the sale to May and comparing it with the cost is the same as letting the breakeven grow with the interest on
  the cost while the grain is held.
Reference price: the Agriculture Policy Institute's (API) cost of production of wheat in the Punjab at the market or
procurement centre, with land rent (main) or without it (variant), for the crop harvested in the season
(data/compiled/wheat_cost_of_production.csv). API published no estimate for the 2024-25 crop, so 2025 carries the 2023-24
figure forward, checked at 10 percent lower and higher. The farmer knows his own cost by harvest, so the reference point is
known at every decision. The Punjab cost is used for all five markets.
Settings (all at base costs: credit spread 5 points, loss 0.3 percent a month, storage 0.3 percent of the May price a month):
  main      breakeven (cost with land rent), alpha 0.10, Roy fallback
  a05, a20  alpha 0.05 and 0.20
  m110      a 10 percent return above breakeven (cost x 1.1)
  norent    cost without land rent
  fbmean    fallback: highest expected value
  c25lo/hi  the 2025 cost 10 percent lower / higher
  ms67, ms56, ms41  (v1.17; Walters, December 19, 2026, asked whether breakeven fits farmers who eat part of their grain)
            an owner who keeps part of the crop for home use and seed and must pay the cost of the whole crop, without land
            rent, out of the part he sells: reference = cost without land rent / share sold. ms67: keeps one third, sells two
            thirds (Competition Commission of Pakistan, 2020, policy note on the wheat sector: 'almost 1/3rd of the total wheat
            is kept by the farmers for their domestic consumption'). ms56: keeps 44 percent (Punjab: 40 percent retained for
            consumption, 4 percent as seed; Davies, Ejaz, Akram and Ali, 2026, IFPRI presentation, chart credited to IFC,
            https://hdl.handle.net/10568/181059). ms41: sells 41 percent ('Of the total 24.4 mmt produced, only 41% (9.9 mmt)
            was sold'; Davies and Ejaz, 2025, IFPRI report, https://hdl.handle.net/10568/179396).
  ms67_13lo/hi, ms56_13lo/hi, ms41_13lo/hi  the same with the 2013 cost without land rent 10 percent lower / higher (that
            value, 774, is not confirmed; see data/compiled/wheat_cost_of_production.csv)
Also written: the support price's margin over the cost with land rent, 2013-2024 (data/compiled/support_prices.csv), the
guide for the margin of m110.
Forecasters: the paper's 24 (12 approaches, raw and recalibrated); primary panel; seasons 2013-2025. Main contrast: the
recalibrated ensemble (the forecaster of the plan's H1).
Outcomes per market-season: realized V, whether it fell short of the reference (V < b), by how much (b - V, if positive), sale
month. Season-level comparisons of probabilistic and point advice use the exact sign-flip test, as in the paper.
For reference: sale at harvest (May) and the paper's CRRA farmer (rule B, gamma 2).

Outputs (results/): safety_first_rows.csv.gz, safety_first_summary.csv, safety_first_tests.csv, safety_first.json
"""
import itertools
import json

import numpy as np
import pandas as pd

from decisions_v3 import build_cases, load, to100, value, decide, tier, COSTS
from paths import COMPILED, RESULTS

B = RESULTS
BASE_MODELS = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']
FORECASTERS = BASE_MODELS + [m + '+R' for m in BASE_MODELS]
# name: (cost basis, multiple of cost, alpha, fallback, scale of the 2025 cost[, scale of the 2013 cost])
SETTINGS = {'main': ('with_rent', 1.0, 0.10, 'roy', 1.0), 'a05': ('with_rent', 1.0, 0.05, 'roy', 1.0),
            'a20': ('with_rent', 1.0, 0.20, 'roy', 1.0), 'm110': ('with_rent', 1.1, 0.10, 'roy', 1.0),
            'norent': ('without_rent', 1.0, 0.10, 'roy', 1.0), 'fbmean': ('with_rent', 1.0, 0.10, 'mean', 1.0),
            'c25lo': ('with_rent', 1.0, 0.10, 'roy', 0.9), 'c25hi': ('with_rent', 1.0, 0.10, 'roy', 1.1)}
SOLD = {'ms67': 2 / 3, 'ms56': 0.56, 'ms41': 0.41}                     # v1.17: share of the crop sold (the rest kept for home use and seed)
for _n, _s in SOLD.items():
    SETTINGS[_n] = ('without_rent', 1 / _s, 0.10, 'roy', 1.0)
    SETTINGS[_n + '_13lo'] = ('without_rent', 1 / _s, 0.10, 'roy', 1.0, 0.9)
    SETTINGS[_n + '_13hi'] = ('without_rent', 1 / _s, 0.10, 'roy', 1.0, 1.1)
SHOW = ['ens+R', 'm5+R', 'sarima+R', 'ens', 'm5', 'sarima']


def decide_sf(R, DIST, r, lam, form, b, alpha, fallback='roy', kbar=8):
    """Rule SF for one market-season: realized V and the sale month."""
    for km in range(0, kbar):
        v0 = float(np.maximum(value(R[km], km, r, lam), 1e-6))
        opts = [(1.0 if v0 < b else 0.0, v0, 0)]                     # (chance of a shortfall, expected value, horizon)
        dist = DIST[form][km]
        for h in range(1, kbar - km + 1):
            V = np.maximum(value(R[km] * dist[h - 1], km + h, r, lam), 1e-6)
            opts.append((float((V < b).mean()), float(V.mean()), h))
        safe = [o for o in opts if o[0] <= alpha + 1e-12]
        if safe:
            cands = safe
        elif fallback == 'roy':
            pmin = min(o[0] for o in opts)
            cands = [o for o in opts if o[0] <= pmin + 1e-12]
        else:
            cands = opts
        best_wait = max((o[1] for o in cands if o[2] > 0), default=-np.inf)
        if any(o[2] == 0 for o in cands) and v0 >= best_wait:
            return value(R[km], km, r, lam), km
    return value(R[kbar], kbar, r, lam), kbar


def signflip(x):
    """One-sided exact sign-flip p-value for a positive mean."""
    x = np.asarray(x, float); sg = np.array(list(itertools.product([-1.0, 1.0], repeat=len(x))))
    return float(((sg * x).mean(1) >= x.mean() - 1e-12).mean())


if __name__ == '__main__':
    C = pd.read_csv(COMPILED + 'wheat_cost_of_production.csv')
    cost = {'with_rent': dict(zip(C.season, C.cost_market_with_rent_rs40kg)),
            'without_rent': dict(zip(C.season, C.cost_market_without_rent_rs40kg))}
    SP = pd.read_csv(COMPILED + 'support_prices.csv').set_index('harvest_year').support_price_rs40
    support_margin = {int(y): float(100 * (SP[y] / cost['with_rent'][y] - 1)) for y in range(2013, 2025)}   # 2025: no support price
    D, price, pol = load()
    D = D[D.model.isin(FORECASTERS)]
    cases = build_cases(D, price)
    spread, lam = COSTS['base']
    rows, worst = [], 0.0
    for (m, uid, s), (R, F) in cases.items():
        if tier(uid) != 'primary' or not 2013 <= s <= 2025:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
        p_may = price[(uid, pd.Period(f'{s}-05', 'M'))]
        DIST = {'point': {km: np.exp(F[km][:, 9:10]) for km in F}, 'prob': {km: np.exp(to100(F[km])) for km in F}}
        for form in ['point', 'prob']:
            # check: with no reference point, rule SF is rule B for a risk-neutral farmer
            Vc, kc = decide_sf(R, DIST, r, lam, form, -np.inf, 0.10)
            Vb, kb = decide(R, DIST, 0, r, lam, form, 'B', 8)
            worst = max(worst, abs(Vc - Vb) + abs(kc - kb))
            Vg, kg = decide(R, DIST, 2, r, lam, form, 'B', 8)          # the paper's CRRA farmer, for reference
            for name, (basis, mult, alpha, fb, sc25, *sc13) in SETTINGS.items():
                b = mult * (sc25 if s == 2025 else sc13[0] if (s == 2013 and sc13) else 1.0) * cost[basis][s] / p_may
                V, k = decide_sf(R, DIST, r, lam, form, b, alpha, fb)
                rows.append((m, form, uid, s, name, b, V, k, Vg, kg))
    assert worst < 1e-12, worst
    X = pd.DataFrame(rows, columns=['model', 'form', 'unique_id', 'season', 'setting', 'b', 'V', 'k', 'V_crra2', 'k_crra2'])
    X.to_csv(B + 'safety_first_rows.csv.gz', index=False, compression='gzip', float_format='%.8f')
    X['short'] = (X.V < X.b - 1e-12).astype(float)
    X['depth'] = 100 * np.maximum(X.b - X.V, 0)
    X['short_crra2'] = (X.V_crra2 < X.b - 1e-12).astype(float)
    X['short_may'] = (1.0 < X.b - 1e-12).astype(float)                  # selling in May: V = 1

    def summ(d):
        return pd.Series({'shortfall_pct': 100 * d.short.mean(), 'depth_pct': d.depth.mean(), 'mean_gain_pct': 100 * (d.V.mean() - 1),
                          'mean_month': d.k.mean(), 'shortfall_may_pct': 100 * d.short_may.mean(),
                          'shortfall_crra2_pct': 100 * d.short_crra2.mean(), 'n': len(d)})
    S = X.groupby(['setting', 'model', 'form']).apply(summ).reset_index()
    S.to_csv(B + 'safety_first_summary.csv', index=False, float_format='%.10g')

    # season-level comparisons, probabilistic minus point
    tests = []
    for (name, m), d in X.groupby(['setting', 'model']):
        j = d[d.form == 'prob'].set_index(['unique_id', 'season']).join(d[d.form == 'point'].set_index(['unique_id', 'season']),
                                                                         lsuffix='_prob', rsuffix='_point')
        bys = j.groupby(level='season').agg(sp=('short_prob', 'mean'), sq=('short_point', 'mean'), dp=('depth_prob', 'mean'),
                                            dq=('depth_point', 'mean'), vp=('V_prob', 'mean'), vq=('V_point', 'mean'))
        fewer = bys.sq - bys.sp                                           # positive: fewer shortfalls with the distribution
        shallower = bys.dq - bys.dp                                       # positive: smaller shortfalls with the distribution
        gain = 100 * (bys.vp - bys.vq)                                    # positive: higher mean value with the distribution
        tests.append(dict(setting=name, model=m, seasons=len(bys), market_seasons=len(j),
                          shortfall_point_pct=100 * j.short_point.mean(), shortfall_prob_pct=100 * j.short_prob.mean(),
                          fewer_shortfalls_pp=100 * fewer.mean(), p_fewer=signflip(fewer), p_more=signflip(-fewer),
                          seasons_fewer=int((fewer > 1e-12).sum()), seasons_more=int((fewer < -1e-12).sum()),
                          depth_point_pct=j.depth_point.mean(), depth_prob_pct=j.depth_prob.mean(),
                          shallower_pp=shallower.mean(), p_shallower=signflip(shallower),
                          mean_value_diff_pp=gain.mean(), p_value_higher=signflip(gain), p_value_lower=signflip(-gain),
                          same_month_pct=100 * (j.k_prob == j.k_point).mean(),
                          **{f'fewer_{y}': fewer.get(y, np.nan) for y in range(2013, 2026)},
                          **{f'gain_{y}': gain.get(y, np.nan) for y in range(2013, 2026)}))
    T = pd.DataFrame(tests)
    T.to_csv(B + 'safety_first_tests.csv', index=False, float_format='%.10g')

    def pick(name, m):
        return T[(T.setting == name) & (T.model == m)].iloc[0]
    main = X[(X.setting == 'main') & (X.model == 'ens+R') & (X.form == 'prob')]
    J = {'check_rule_b_risk_neutral_max_abs': worst,
         'cost_with_rent_rs40kg': {int(k): float(v) for k, v in cost['with_rent'].items()},
         'cost_without_rent_rs40kg': {int(k): float(v) for k, v in cost['without_rent'].items()},
         'share_sold': SOLD,
         'support_margin_pct': support_margin,
         'support_margin_median_pct': float(np.median(list(support_margin.values()))),
         'market_seasons': int(len(main)),
         'may_below_cost_by_season': {int(k): int(v) for k, v in main.groupby('season').short_may.sum().items()},
         'markets_by_season': {int(k): int(v) for k, v in main.groupby('season').size().items()},
         'b_range_by_season': {int(k): [float(v.min()), float(v.max())] for k, v in main.groupby('season').b},
         'ref_above_may': {nm: [int((X[(X.setting == nm) & (X.model == 'ens+R') & (X.form == 'prob')].b > 1 + 1e-12).sum()), int(len(main))]
                           for nm in ['main', 'm110'] + list(SOLD)},          # market-seasons whose reference is above the May price
         'by_setting': {}}
    for name in SETTINGS:
        Tn = T[T.setting == name]
        J['by_setting'][name] = {
            'models': {m: {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in pick(name, m).to_dict().items()}
                       for m in SHOW},
            'n_forecasters': int(len(Tn)),
            'n_fewer': int((Tn.fewer_shortfalls_pp > 1e-9).sum()), 'n_more': int((Tn.fewer_shortfalls_pp < -1e-9).sum()),
            'n_fewer_pooled': int((Tn.shortfall_prob_pct < Tn.shortfall_point_pct - 1e-9).sum()),
            'n_more_pooled': int((Tn.shortfall_prob_pct > Tn.shortfall_point_pct + 1e-9).sum()),
            'mean_fewer_pp': float(Tn.fewer_shortfalls_pp.mean()), 'n_p_fewer_lt_05': int((Tn.p_fewer < 0.05).sum()),
            'n_value_higher': int((Tn.mean_value_diff_pp > 1e-9).sum()), 'mean_value_diff_pp': float(Tn.mean_value_diff_pp.mean()),
            'mean_same_month_pct': float(Tn.same_month_pct.mean())}
    J['summary_main'] = {f"{r.model}|{r.form}": {k: float(getattr(r, k)) for k in ['shortfall_pct', 'depth_pct', 'mean_gain_pct', 'mean_month',
                                                                                  'shortfall_may_pct', 'shortfall_crra2_pct', 'n']}
                         for r in S[(S.setting == 'main') & S.model.isin(SHOW)].itertuples()}
    e = X[(X.setting == 'main') & (X.model == 'ens+R')]
    ep, eq = e[e.form == 'prob'].set_index(['unique_id', 'season']), e[e.form == 'point'].set_index(['unique_id', 'season'])
    J['ens_R_main_counts'] = {'point_short': int(eq.short.sum()), 'prob_short': int(ep.short.sum()),
                              'avoided': int(eq.short.sum() - ep.short.sum()),
                              'avoided_2025': int(eq.xs(2025, level='season').short.sum() - ep.xs(2025, level='season').short.sum()),
                              'seasons_fewer': [int(y) for y in range(2013, 2026) if pick('main', 'ens+R')[f'fewer_{y}'] > 1e-12]}
    # 2025 in detail (recalibrated ensemble): sale months, prices, and the chances of a shortfall seen in May
    det = {}
    for (m, uid, s), (R, F) in cases.items():
        if m != 'ens+R' or s != 2025 or tier(uid) != 'primary':
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
        p_may = price[(uid, pd.Period(f'{s}-05', 'M'))]
        b = cost['with_rent'][s] / p_may
        DIST = {'point': {0: np.exp(F[0][:, 9:10])}, 'prob': {0: np.exp(to100(F[0]))}}
        pw = {f: min(float((np.maximum(value(R[0] * DIST[f][0][h - 1], h, r, lam), 1e-6) < b).mean()) for h in range(1, 9)) for f in DIST}
        det[uid.replace('wfp_wheat_', '')] = {'b': float(b), 'may_price': float(p_may), 'oct_price': float(price[(uid, pd.Period(f'{s}-10', 'M'))]),
                                              'change_may_oct_pct': float(100 * (price[(uid, pd.Period(f'{s}-10', 'M'))] / p_may - 1)),
                                              'k_point': int(eq.loc[(uid, s), 'k']), 'k_prob': int(ep.loc[(uid, s), 'k']),
                                              'V_point': float(eq.loc[(uid, s), 'V']), 'V_prob': float(ep.loc[(uid, s), 'V']),
                                              'min_chance_short_waiting_may_point': pw['point'], 'min_chance_short_waiting_may_prob': pw['prob']}
    J['detail_2025_ens_R'] = det
    with open(B + 'safety_first.json', 'w') as fh:
        json.dump(J, fh, indent=1, default=float)

    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print('check (rule SF without a reference point = rule B, risk-neutral):', worst)
    print('market-seasons with the May price below cost (main):', J['may_below_cost_by_season'])
    print('markets by season:', J['markets_by_season'])
    print(S[(S.setting == 'main') & S.model.isin(SHOW)].round(2).to_string(index=False))
    cols = ['setting', 'model', 'shortfall_point_pct', 'shortfall_prob_pct', 'fewer_shortfalls_pp', 'p_fewer', 'p_more', 'seasons_fewer',
            'seasons_more', 'depth_point_pct', 'depth_prob_pct', 'mean_value_diff_pp', 'p_value_higher', 'p_value_lower', 'same_month_pct']
    print(T[T.model.isin(['ens+R', 'm5+R', 'sarima+R'])][cols].round(3).to_string(index=False))
    for name in SETTINGS:
        g = J['by_setting'][name]
        print(f"{name}: 24 forecasters, fewer shortfalls with the distribution for {g['n_fewer']}, more for {g['n_more']}; mean "
              f"{g['mean_fewer_pp']:.2f} pp; p<0.05 for {g['n_p_fewer_lt_05']}; value higher for {g['n_value_higher']}, mean "
              f"{g['mean_value_diff_pp']:.2f} pp; same month {g['mean_same_month_pct']:.1f}%")
    t = pick('main', 'ens+R')
    print('ens+R main by season, fewer shortfalls (pp):', {y: round(100 * t[f'fewer_{y}'], 1) for y in range(2013, 2026)})
    print('ens+R main by season, value gain (pp):', {y: round(t[f'gain_{y}'], 2) for y in range(2013, 2026)})
    print('ens+R main counts:', J['ens_R_main_counts'])
    for u, v in J['detail_2025_ens_R'].items():
        print(u, {k: round(x, 3) for k, x in v.items()})

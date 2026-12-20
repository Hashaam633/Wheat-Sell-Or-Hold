"""
Exploratory (added in v1.18, after an outside review of v1.17): a storage cost in rupees that does not move with the price of
wheat.

In the main analysis the storage cost is 0.3 percent of the May price per month (decisions_v3.py: C_STORE in units of the May
price), so all costs scale with the season's wheat price and decisions do not depend on the price level. A real storage cost
(warehouse rent, bags, labor, fumigation) moves with farm costs, not with the wheat price. Here it is 0.3 percent of the season's
cost of production (Agriculture Policy Institute, cost at the market with land rent; 2025 carried forward, as in
safety_first.py) per 40 kg per month, i.e. c = 0.003 x cost / May price in units of the May price. It is higher than in the main
analysis when wheat is cheap relative to its cost (2025) and lower when wheat is dear (2022-2023).
Everything else as in decisions_v3.py: rule B, gamma 2, base costs otherwise, primary panel, seasons 2013-2025, the 24
forecasters, season-level CE differences and the exact one-sided sign-flip test. With c = 0.003 the code reproduces every
stored decision of decisions_v3_rows.csv.gz (checked below).
Output: results/fixed_storage.json, results/fixed_storage_rows.csv.gz
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
from paths import COMPILED, RESULTS

FORECASTERS = [m + r for m in ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens'] for r in ['', '+R']]


def value_c(R, k, r, lam, c):
    return (R * (1 - lam) ** k - c * k) / (1 + r) ** (k / 12)


def decide_b(R, DIST, g, r, lam, form, c, kbar=8):
    """Rule B of decisions_v3.decide with a storage cost c (units of the May price per month)."""
    u = DV.u
    for km in range(0, kbar):
        now = u(np.array([value_c(R[km], km, r, lam, c)]), g).mean()
        dist = DIST[form][km]
        fut = max(u(value_c(R[km] * dist[h - 1], km + h, r, lam, c), g).mean() for h in range(1, kbar - km + 1))
        if now >= fut:
            return value_c(R[km], km, r, lam, c), km
    return value_c(R[kbar], kbar, r, lam, c), kbar


if __name__ == '__main__':
    C = pd.read_csv(COMPILED + 'wheat_cost_of_production.csv')
    cost = dict(zip(C.season, C.cost_market_with_rent_rs40kg))
    assert cost[2025] == cost[2024]                                   # carried forward, as in safety_first.py
    D, price, pol = DV.load()
    D = D[D.model.isin(FORECASTERS)]
    cases = DV.build_cases(D, price)
    spread, lam = DV.COSTS['base']
    S = pd.read_csv(RESULTS + 'decisions_v3_rows.csv.gz')
    S = S[(S.gamma == 2) & (S.costs == 'base') & (S.rule == 'B') & (S.kbar == 8)].set_index(['model', 'form', 'unique_id', 'season'])
    rows, worst = [], 0.0
    for (m, uid, s), (R, F) in cases.items():
        if DV.tier(uid) != 'primary' or not 2013 <= s <= 2025:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
        p_may = price[(uid, pd.Period(f'{s}-05', 'M'))]
        c_fix = DV.C_STORE * cost[s] / p_may
        DIST = {'point': {km: np.exp(F[km][:, 9:10]) for km in F}, 'prob': {km: np.exp(DV.to100(F[km])) for km in F}}
        for form in ['point', 'prob']:
            Vb, kb = decide_b(R, DIST, 2, r, lam, form, DV.C_STORE)      # check against the stored main analysis
            st = S.loc[(m, form, uid, s)]
            worst = max(worst, abs(Vb - st.V) + abs(kb - st.k))
            V, k = decide_b(R, DIST, 2, r, lam, form, c_fix)
            rows.append((m, form, uid, s, c_fix, V, k, Vb, kb))
    assert worst < 1e-7, worst
    X = pd.DataFrame(rows, columns=['model', 'form', 'unique_id', 'season', 'c_store', 'V', 'k', 'V_main', 'k_main'])
    X.to_csv(RESULTS + 'fixed_storage_rows.csv.gz', index=False, compression='gzip', float_format='%.8f')

    def season_ce(d, col):
        return d.groupby('season')[col].apply(lambda v: DV.u_inv(DV.u(v.to_numpy(), 2).mean(), 2) - 1)

    def pooled_ce(d, col):
        return 100 * (DV.u_inv(DV.u(d[col].to_numpy(), 2).mean(), 2) - 1)

    out = {'c_store_by_season': {int(s_): [float(v.min()), float(v.max())] for s_, v in X[X.model == 'ens+R'].groupby('season').c_store},
           'c_store_mean': float(X[X.model == 'ens+R'].c_store.mean())}
    for col, tag in [('V', 'fixed'), ('V_main', 'main')]:
        sel = lambda m, f: X[(X.model == m) & (X.form == f)]
        h1 = 100 * (season_ce(sel('ens+R', 'prob'), col) - season_ce(sel('ens+R', 'point'), col))
        h1l = 100 * (sel('ens+R', 'prob').groupby('season')[col].mean() - sel('ens+R', 'point').groupby('season')[col].mean())
        h6 = 100 * (season_ce(sel('m5', 'prob'), col) - season_ce(sel('sarima', 'prob'), col))
        gaps = {m: 100 * (season_ce(sel(m, 'prob'), col) - season_ce(sel(m, 'point'), col)) for m in FORECASTERS}
        out[tag] = {'H1_ce': {'mean': float(h1.mean()), 'p': DV.signflip_p(h1), 'nonzero': int((h1.abs() > 1e-9).sum())},
                    'H1_plan': {'mean': float(h1l.mean()), 'p': DV.signflip_p(h1l)},
                    'H6': {'mean': float(h6.mean()), 'p': DV.signflip_p(h6), 'better': int((h6 > 1e-9).sum()), 'worse': int((h6 < -1e-9).sum())},
                    'pooled_ce': {f'{m} {f}': pooled_ce(sel(m, f), col) for m in ['ens+R', 'm5', 'sarima'] for f in ['point', 'prob']},
                    'forecasters_prob_better': int(sum(g.mean() > 1e-9 for g in gaps.values())),
                    'forecasters_prob_worse': int(sum(g.mean() < -1e-9 for g in gaps.values())),
                    'forecasters_p_lt_05': int(sum(DV.signflip_p(g) < 0.05 for g in gaps.values()))}
    d = X[X.model == 'ens+R']
    out['share_same_month_as_main'] = float((d.k == d.k_main).mean())
    # the stored main results must be reproduced exactly
    PT = pd.read_csv(RESULTS + 'primary_test.csv').set_index('test')
    assert abs(out['main']['H1_ce']['mean'] - PT.loc['H1 primary: ens+R prob vs point, gamma 2, rule B', 'mean_diff_pp']) < 1e-6
    assert abs(out['main']['H6']['mean'] - PT.loc['H6: M5 vs SARIMA (prob), gamma 2, rule B', 'mean_diff_pp']) < 1e-6
    json.dump(out, open(RESULTS + 'fixed_storage.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'c_store_by_season'}, indent=1))
    print({k: [round(a, 4), round(b, 4)] for k, (a, b) in out['c_store_by_season'].items()})

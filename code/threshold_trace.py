"""
Exploratory (added in v1.24; defined in docs/analysis_spec_v1.24.md, part 1, before it was run): the waiting threshold, sale by sale.

Every month the farmer waits only if the highest certainty equivalent of waiting exceeds the value of selling now by more than a threshold
of 0, 0.25, 0.5, 1 or 2 percent (the grid of theory_checks.py, part 4). Rule B, gamma 2, base costs; M = the median treated as certain,
D = the recalibrated distribution, R = the median plus the errors of the last 36 months; 60 market-seasons.

1 Lahore and Multan in 2025: for every threshold the sales of M, D and R, and the promised gain from waiting in every month until the sale
  without a threshold.
2 All 60 sales: how many change, R minus D with its interval, and which sales and harvests make it up.
A threshold can only bring a sale forward: the forecasts of a month do not depend on it, and the farmer sells in the first month in which
the promised gain is not above it.
Outputs: results/threshold_trace.json, results/threshold_sales.csv
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import paired_tests as PT
import rebuild_ways as RW
import score_benchmark as SB
from decision_accounting import MONTH, city
from paths import RESULTS

KEY = ['season', 'unique_id']
M, D, R = 'median', 'recal', 'pr36'
GRID = (0.0, 0.0025, 0.005, 0.01, 0.02)
SPREAD, LAM = DV.COSTS['base']
G = 2


def gains(Rk, dist, r):
    """For May to December: the value of selling now, the best certainty equivalent of waiting, and the month it aims for."""
    out = []
    for km in range(8):
        ce = [DV.u_inv(DV.u(DV.value(Rk[km] * dist[km][h - 1], km + h, r, LAM), G).mean(), G) for h in range(1, 9 - km)]
        out.append((DV.value(Rk[km], km, r, LAM), max(ce), km + int(np.argmax(ce)) + 1))
    return out


def sale(path, tol):
    return next((km for km, (now, wait, _) in enumerate(path) if now * (1 + tol) >= wait), 8)


def paths(Q=None, price=None, pol=None):
    """{(season, series): (value of a sale in every month, {way: gains})}, for the paper's own run or for other forecasts Q (rebuild_ways.quantiles)."""
    if Q is None:
        F = SB.load(); _, price, pol = DV.load(); Q = RW.quantiles(F); RW.check(RW.sales(Q, price, pol))
    out = {}
    cases = {w: DV.build_cases(Q[q].assign(model=w), price) for w, q in (('raw', 'raw'), (D, 'recal'), (R, 'pr36'))}
    for (_, u, s) in sorted(cases['raw']):
        r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD; Rk = cases['raw'][('raw', u, s)][0]
        dist = {w: {km: np.exp(DV.to100(q)) for km, q in cases[w][(w, u, s)][1].items()} for w in (D, R)}
        dist[M] = {km: np.exp(q[:, 9:10]) for km, q in cases['raw'][('raw', u, s)][1].items()}
        out[(s, u)] = ([DV.value(Rk[k], k, r, LAM) for k in range(9)], {w: gains(Rk, dist[w], r) for w in (M, D, R)})
    return out


def main():
    P = paths(); assert len(P) == 60
    X = pd.DataFrame([(100 * t, w, s, u, sale(p[w], t), V[sale(p[w], t)]) for (s, u), (V, p) in P.items() for t in GRID for w in (M, D, R)], columns=['threshold_pct', 'way', 'season', 'unique_id', 'k', 'V'])
    X['V'] = X.V.round(8); X['market'] = X.unique_id.map(city); X['month'] = X.k.map(lambda k: MONTH[k])
    X[['threshold_pct', 'way', 'season', 'market', 'month', 'k', 'V']].to_csv(RESULTS + 'threshold_sales.csv', index=False, float_format='%.8f')
    old = json.load(open(RESULTS + 'theory_checks.json'))['near_ties']; J = {'all 60 sales': {}, '2025': {}}
    n = X[(X.threshold_pct == 0) & (X.way == M)].groupby('season').size(); w = pd.Series({i: 1 / (len(n) * n[i[0]]) for i in P}); w.index = pd.MultiIndex.from_tuples(w.index, names=KEY)
    T = {(t, a): d.set_index(KEY).sort_index() for (t, a), d in X.groupby(['threshold_pct', 'way'])}
    for t in [100 * g for g in GRID]:
        o = {'changed against no threshold': {a: int((T[(t, a)].k != T[(0.0, a)].k).sum()) for a in (M, D, R)}, 'later than without a threshold': int(sum((T[(t, a)].k > T[(0.0, a)].k).sum() for a in (M, D, R)))}
        for lab, a, b in (('R - D', R, D), ('D - M', D, M), ('R - M', R, M)):
            x = 100 * (T[(t, a)].V - T[(t, b)].V); x = x.where(x.abs() > 1e-6, 0.0); y = x.groupby(level=0).mean(); d = PT.describe(y.to_numpy(), list(y.index), 1.0); c = x * w
            o[lab] = {'mean': d['mean'], 'ci90': d['ci90'], 'sales that differ': int((T[(t, a)].k != T[(t, b)].k).sum()), 'by_season': {int(s): float(v) for s, v in y.items()}}
            if lab == 'R - D':
                two = float(c[[(2025, 'wfp_wheat_Lahore'), (2025, 'wfp_wheat_Multan')]].sum())
                o[lab] |= {'from Lahore and Multan 2025': two, 'from the rest of 2025': float(c.loc[2025].sum() - two), 'from all other harvests': float(c.sum() - c.loc[2025].sum()),
                           'largest single sales': [dict(market=city(u), season=int(s), contribution=float(v), difference=float(x[(s, u)]), recent_errors=T[(t, a)].month[(s, u)], distribution=T[(t, b)].month[(s, u)]) for (s, u), v in c.loc[c.abs().sort_values(ascending=False).index[:5]].items()]}
        q = old[f'{t:g} percent']; assert abs(q['pr36 - recal']['mean'] - o['R - D']['mean']) < 1e-9 and abs(q['recal - median']['mean'] - o['D - M']['mean']) < 1e-9 and 60 - q['pr36_recal_same'] == o['R - D']['sales that differ']
        J['all 60 sales'][f'{t:g} percent'] = o
    for c in ('Lahore', 'Multan'):
        V, p = P[(2025, f'wfp_wheat_{c}')]
        J['2025'][c] = {'value of a sale in each month': dict(zip(MONTH, [float(v) for v in V])),
                        'promised gain from waiting (percent)': {a: {MONTH[km]: {'gain': 100 * float(wait / now - 1), 'aims for': MONTH[aim]} for km, (now, wait, aim) in enumerate(p[a]) if km <= sale(p[a], 0.0)} for a in (M, D, R)},
                        'sales': {f'{100 * g:g} percent': {a: {'month': MONTH[sale(p[a], g)], 'value': float(V[sale(p[a], g)])} for a in (M, D, R)} | {'R - D': 100 * float(V[sale(p[R], g)] - V[sale(p[D], g)])} for g in GRID}}
    json.dump(J, open(RESULTS + 'threshold_trace.json', 'w'), indent=1)
    for t, o in J['all 60 sales'].items():
        rd = o['R - D']; print(f"{t}: changed {o['changed against no threshold']}, R-D {rd['mean']:+.2f} ({rd['ci90'][0]:+.2f} to {rd['ci90'][1]:+.2f}), differ {rd['sales that differ']}; two sales {rd['from Lahore and Multan 2025']:+.2f}, rest of 2025 {rd['from the rest of 2025']:+.2f}, others {rd['from all other harvests']:+.2f}")
        print('    ', [(z['market'], z['season'], round(z['contribution'], 2), z['recent_errors'], z['distribution']) for z in rd['largest single sales']])
    for c, o in J['2025'].items():
        print(c, {a: {m: round(v['gain'], 2) for m, v in x.items()} for a, x in o['promised gain from waiting (percent)'].items()})
        for t, x in o['sales'].items():
            print('    ', t, {a: (x[a]['month'], round(x[a]['value'], 3)) for a in (M, D, R)}, round(x['R - D'], 1))


if __name__ == '__main__':
    main()

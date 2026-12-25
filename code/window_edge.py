"""
Exploratory (added in v1.27 after an outside audit; defined in docs/analysis_spec_v1.27.md, part 1): the first month of the window of
recent errors.

The recent errors of a window of W months are those of forecasts issued later than W months before the decision, with a known outcome
(point_risk.py: o' > o - W and o' + h <= o). The window therefore ends with the decision month and starts W - 1 months before it. "The
previous W months" can also be read with the forecasts issued exactly W months before. This script repeats the sales of the paper with that
month counted as well (with whole months, o' > o - (W + 1)), for W = 24, 36, 48 and 60. The paper keeps the definition of the program.
Rule B, gamma 2, base costs, and the safety-first rule with its own and with the shared fallback; 60 market-seasons.
Output: results/window_edge.json
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import deep_refits as DR
import paired_tests as PT
import point_risk as PR
import rebuild_ways as RW
import score_benchmark as SB
from decision_accounting import MONTH, city
from paths import RESULTS

SIZES = (24, 36, 48, 60)
KEY = ['season', 'unique_id']


def difference(V, a, b):
    """Way a minus way b: season means in points of the May price, the mean with its interval, and the mean without 2025."""
    x = 100 * (V[a] - V[b]); y = x.where(x.abs() > 1e-6, 0.0).groupby(level=0).mean(); d = PT.describe(y.to_numpy(), list(y.index), 1.0)
    return {'mean': d['mean'], 'ci90': d['ci90'], 'without_2025': float(y.drop(2025).mean())}


def main():
    PR.WINDOWS = {f'pr{w}{e}': w + (e == '+') for w in SIZES for e in ('', '+')}
    F = SB.load(); _, price, pol = DV.load(); Q = RW.quantiles(F)
    X = RW.sales(Q, price, pol).merge(DR.shared_fallback(Q, price, pol), on=['way', 'unique_id', 'season'], validate='one_to_one')
    RW.check(X[X.way.isin(['median', 'raw', 'recal', 'pr36'])])
    V, K = [X.pivot(index=KEY, columns='way', values=c) for c in ('V_B', 'k_B')]; assert len(V) == 60
    J = {}
    for w in SIZES:
        J[str(w)] = {}
        for lab, way in (('window of the paper', f'pr{w}'), ('with the month at the edge', f'pr{w}+')):
            d = X[X.way == way]
            J[str(w)][lab] = {'minus the distribution': difference(V, way, 'recal'), 'minus the median': difference(V, way, 'median'), 'same month as the distribution': int((K[way] == K.recal).sum()),
                              'below cost, own fallback': int((d.V_SF < d.b - 1e-12).sum()), 'below cost, shared fallback': int((d.V_shared < d.b - 1e-12).sum())}
        ch = K.index[K[f'pr{w}'] != K[f'pr{w}+']]
        J[str(w)]['sales in another month'] = [dict(market=city(u), season=int(s), month=MONTH[K.loc[(s, u), f'pr{w}']], month_with_edge=MONTH[K.loc[(s, u), f'pr{w}+']],
                                                    difference=100 * float(V.loc[(s, u), f'pr{w}+'] - V.loc[(s, u), f'pr{w}'])) for s, u in ch]
        J[str(w)]['safety-first sales in another month'] = {c: int((X[X.way == f'pr{w}'].set_index(KEY)[c].sort_index() != X[X.way == f'pr{w}+'].set_index(KEY)[c].sort_index()).sum()) for c in ('k_SF', 'k_shared')}
    J['issued, months before the decision'] = 'for a waiting time of h months: h to W - 1; with the edge: h to W'
    json.dump(J, open(RESULTS + 'window_edge.json', 'w'), indent=1)
    for w in SIZES:
        a, b = J[str(w)]['window of the paper'], J[str(w)]['with the month at the edge']; f = lambda d: f"{d['mean']:+.2f} ({d['ci90'][0]:+.2f} to {d['ci90'][1]:+.2f}), without 2025 {d['without_2025']:+.2f}"
        print(f"{w} months: R-D {f(a['minus the distribution'])} | with the edge {f(b['minus the distribution'])}; R-M {a['minus the median']['mean']:+.2f} | {b['minus the median']['mean']:+.2f}; "
              f"below cost own {a['below cost, own fallback']} | {b['below cost, own fallback']}, shared {a['below cost, shared fallback']} | {b['below cost, shared fallback']}")
        print('    ', [(c['market'], c['season'], c['month'], c['month_with_edge'], round(c['difference'], 2)) for c in J[str(w)]['sales in another month']], J[str(w)]['safety-first sales in another month'])


if __name__ == '__main__':
    main()

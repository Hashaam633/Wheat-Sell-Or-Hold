"""
Exploratory (added in v1.23; defined in docs/analysis_spec_v1.23.md, part 8): the error of the approximation of Equation 7 where it matters,
in the months in which the median and the distribution act differently.

M = value of a waiting time at the median forecast, C = its certainty equivalent under the distribution (gamma 2), Z = log net payoff:
  ln M - ln C  ~  median(Z) - mean(Z) + (gamma - 1) var(Z) / 2                                                    (Equation 7)
Every market-month (May to December) of the 60 market-seasons, for the paper's 24 forecasters (11,520) and for the recalibrated ensemble (480):
absolute error at the waiting time that the distribution values most, wrong actions, and the 60 (1,440) sale months when rule B uses the
approximation in place of C.
Outputs: results/switch_errors.json, results/switch_errors_months.csv (the months of the recalibrated ensemble in which the two act differently)
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import paired_tests as PT
from paths import RESULTS

G = 2
BASE = ['snaive', 'm0', 'sarima', 'ets', 'ecm', 'msar', 'lgbm', 'qrf', 'deepar', 'tft', 'm5', 'ens']
SPREAD, LAM = DV.COSTS['base']
MONTH = ['May', 'June', 'July', 'August', 'September', 'October', 'November', 'December', 'January']


def month(R, q, km, r):
    """Value of selling now and, for every waiting time, ln M, ln C and the approximation of their difference."""
    now = DV.value(R[km], km, r, LAM); Y = DV.to100(q); M, C, A = [], [], []
    for h in range(1, 9 - km):
        X = np.maximum(DV.value(R[km] * np.exp(Y[h - 1]), km + h, r, LAM), 1e-6); m = np.log(max(DV.value(R[km] * np.exp(q[h - 1, 9]), km + h, r, LAM), 1e-6)); Z = np.log(X)
        M.append(m); C.append(np.log(DV.u_inv(DV.u(X, G).mean(), G))); A.append(m - Z.mean() + (G - 1) * Z.var() / 2)
    return np.log(max(now, 1e-6)), np.array(M), np.array(C), np.array(A)


def spread_of(e):
    return {'months': len(e), 'median': float(e.median()), 'p90': float(e.quantile(0.9)), 'largest': float(e.max())} if len(e) else {'months': 0}


def main():
    D, price, pol = DV.load(); D = D[D.unique_id.isin(DV.PRIMARY)]
    cases = {k: v for k, v in DV.build_cases(D[D.model.isin(BASE + [b + '+R' for b in BASE])], price).items() if 2013 <= k[2] <= 2025}
    rows, sales = [], []
    for (m, u, s), (R, F) in cases.items():
        r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD; k = {}
        for km in range(8):
            now, M, C, A = month(R, F[km], km, r); h = int(C.argmax()); sell = {'median': now >= M.max(), 'exact': now >= C.max(), 'approx': now >= (M - A).max()}
            rows.append((m, u, s, km, 100 * abs(A[h] - (M[h] - C[h])), 100 * (M[h] - C[h]), 100 * (C.max() - now), h + 1, sell['median'], sell['exact'], sell['approx']))
            for w, x in sell.items():
                if x:
                    k.setdefault(w, km)
        for w in ('median', 'exact', 'approx'):
            kk = k.get(w, 8); sales.append((m, w, u, s, kk, float(DV.value(R[kk], kk, r, LAM))))
    X = pd.DataFrame(rows, columns=['model', 'unique_id', 'season', 'km', 'error', 'exact_gap', 'best_gain', 'best_wait', 'sell_median', 'sell_exact', 'sell_approx'])
    S = pd.DataFrame(sales, columns=['model', 'way', 'unique_id', 'season', 'k', 'V']); assert len(X) == 11520 and len(S) == 3 * 1440
    st = pd.read_csv(RESULTS + 'risk_pair_rows.csv'); st = st[(st.timing == 'base') & (st.gamma == G)].pivot(index=['unique_id', 'season'], columns='way', values='k')
    ens = S[S.model == 'ens+R'].pivot(index=['unique_id', 'season'], columns='way', values='k'); assert (ens['median'] == st['median']).all() and (ens.exact == st.recal).all()
    J = {}
    for lab, d, sl in (('recalibrated ensemble', X[X.model == 'ens+R'], S[S.model == 'ens+R']), ('24 forecasters', X, S)):
        diff = d.sell_median != d.sell_exact; K = sl.pivot(index=['model', 'unique_id', 'season'], columns='way', values='k'); o = J[lab] = {}
        for g, x in (('act alike', d[~diff]), ('act differently', d[diff])):
            o[g] = {**spread_of(x.error), 'wrong actions of the approximation': int((x.sell_exact != x.sell_approx).sum())}
        first = K['median'] != K.exact; path = d.merge(K[first].min(axis=1).rename('split').reset_index(), on=['model', 'unique_id', 'season']); path = path[(path.km == path.split)]
        o['first month in which the two sales part'] = spread_of(path.error)
        o['sales'] = {'number': len(K), 'median and distribution differ': int(first.sum()), 'approximation changes the sale month': int((K.approx != K.exact).sum()), 'approximation finds the same changes': int(((K.approx != K['median']) == first).sum())}
        h1 = {}
        for w in ('exact', 'approx'):
            h1[w] = float(np.mean([100 * (e[e.way == w].groupby('season').V.mean() - e[e.way == 'median'].groupby('season').V.mean()).mean() for _, e in sl.groupby('model')]))
        o['distribution minus median, mean value in points'] = h1
    E = X[(X.model == 'ens+R') & (X.sell_median != X.sell_exact)].copy(); E['market'] = E.unique_id.str.split('_').str[-1]; E['month'] = E.km.map(lambda k: MONTH[k])
    E.sort_values(['season', 'market', 'km'])[['season', 'market', 'month', 'best_wait', 'best_gain', 'exact_gap', 'error', 'sell_median', 'sell_exact', 'sell_approx']].to_csv(RESULTS + 'switch_errors_months.csv', index=False, float_format='%.5f')
    json.dump(J, open(RESULTS + 'switch_errors.json', 'w'), indent=1); print(json.dumps(J, indent=1)); print(E[['season', 'market', 'month', 'best_wait', 'best_gain', 'exact_gap', 'error', 'sell_exact', 'sell_approx']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()

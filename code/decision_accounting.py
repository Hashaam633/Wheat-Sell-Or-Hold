"""
Exploratory (added in v1.23; defined in docs/analysis_spec_v1.23.md, parts 3 to 5): whose advice changed the sale, how much single
harvests matter, and why the error window matters in 2025.

M = the median treated as certain, D = the recalibrated distribution, R = the median plus the errors of the last 36 months; all from the
recalibrated ensemble, rule B, gamma 2, 60 market-seasons. The sales are the stored ones (results/risk_pair_rows.csv, risk_pair.py).

3  five patterns: all three ways sell in the same month; only R, only D, or R and D together differ from the others; all three differ.
   Contribution of a sale to a season-weighted mean = its difference x 1/13 x 1/(markets of the season).
4  means of D - M, R - D and R - M without every season and without every pair of seasons.
5  error windows of 24, 36, 48 and 60 months and all errors, each minus D; and, for Lahore and Multan in 2025, the first month in which the
   24- and the 36-month rules act differently, with the value of selling and of waiting under every description of risk.
Outputs: results/decision_accounting.json, results/three_way_cases.csv, results/window_split.csv
"""
import itertools
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import paired_tests as PT
import point_risk as PR
from paths import RESULTS

KEY = ['season', 'unique_id']
M, D, R = 'median', 'recal', 'pr36'
WINDOWS = {'pr24': 24, 'pr36': 36, 'pr48': 48, 'pr60': 60, 'pr': None}
MONTH = ['May', 'June', 'July', 'August', 'September', 'October', 'November', 'December', 'January']
SPREAD, LAM = DV.COSTS['base']
G = 2


def city(u):
    return u.split('_')[-1]


def tables():
    """Value and sale month of every way, market-seasons in rows."""
    p = pd.read_csv(RESULTS + 'risk_pair_rows.csv'); p = p[(p.timing == 'base') & (p.gamma == G)]
    V, K = [p.pivot(index=KEY, columns='way', values=c).sort_index() for c in ('V', 'k')]
    assert len(V) == 60 and V[[M, D, *WINDOWS]].notna().all().all() and V.groupby(level=0).size().tolist() == [4] * 5 + [5] * 8
    return V, K.astype(int)


def annual(V, a, b):
    x = (100 * (V[a] - V[b])).groupby(level=0).mean()
    return x.where(x.abs() > 1e-6, 0.0)


def three_way(V, K):
    same_dm, same_rm, same_rd = K[D].eq(K[M]), K[R].eq(K[M]), K[R].eq(K[D])
    pat = pd.Series('all three differ', index=K.index)
    pat[same_dm & same_rm] = 'all the same'; pat[same_dm & ~same_rm] = 'only the recent errors'
    pat[same_rm & ~same_dm] = 'only the distribution'; pat[same_rd & ~same_dm] = 'both together'
    w = 1 / (V.index.get_level_values(0).nunique() * K.groupby(level=0)[M].transform('size'))
    T = pd.DataFrame({'pattern': pat, 'median': K[M].map(lambda k: MONTH[k]), 'distribution': K[D].map(lambda k: MONTH[k]), 'recent_errors': K[R].map(lambda k: MONTH[k]),
                      'k_median': K[M], 'k_distribution': K[D], 'k_recent_errors': K[R]})
    for lab, a, b in (('r_minus_d', R, D), ('d_minus_m', D, M), ('r_minus_m', R, M)):
        x = 100 * (V[a] - V[b]); T[lab] = x.where(x.abs() > 1e-6, 0.0); T['contribution_' + lab] = T[lab] * w
    order = ['all the same', 'only the recent errors', 'only the distribution', 'both together', 'all three differ']
    J = {'patterns': {p: {'cases': int((T.pattern == p).sum()), **{c: float(T[T.pattern == p]['contribution_' + c].sum()) for c in ('r_minus_d', 'd_minus_m', 'r_minus_m')}} for p in order}}
    for c, a, b in (('r_minus_d', R, D), ('d_minus_m', D, M), ('r_minus_m', R, M)):
        x, y = T[c][K[a] != K[b]], annual(V, a, b)
        J[c] = {'mean': float(y.mean()), 'by_season': {int(s): float(v) for s, v in y.items()},
                'sales': {'changed': len(x), 'better': int((x > 0).sum()), 'worse': int((x < 0).sum()), 'equal': int((x == 0).sum()), 'later': int((K[a] > K[b]).sum()), 'earlier': int((K[a] < K[b]).sum())},
                'seasons': {'better': int((y > 0).sum()), 'worse': int((y < 0).sum()), 'equal': int((y == 0).sum())}}
        J[c]['mean_when_seasons_differ'] = float(y[y != 0].mean())
    y = annual(V, R, D); T25 = T.loc[2025]
    J['2025'] = {'contribution': {city(u): float(v) for u, v in T25.contribution_r_minus_d.items()}, 'difference': {city(u): float(v) for u, v in T25.r_minus_d.items()},
                 'share_of_net_mean': float(y[2025] / y.sum()), 'share_of_absolute_changes': float(abs(y[2025]) / y.abs().sum())}
    return J, T


def influence(V):
    out = {}
    for lab, a, b in (('d_minus_m', D, M), ('r_minus_d', R, D), ('r_minus_m', R, M)):
        y = annual(V, a, b); full = float(y.mean()); o = {'mean': full}
        for n in (1, 2):
            z = {s: float(y.drop(list(s)).mean()) for s in itertools.combinations(y.index, n)}; lo, hi = sorted(z, key=z.get)[:2], max(z, key=z.get)
            o[f'without {n}'] = {'sets': len(z), 'lowest': z[lo[0]], 'lowest_without': [int(s) for s in lo[0]], 'second_lowest': z[lo[1]], 'second_lowest_without': [int(s) for s in lo[1]],
                                 'highest': z[hi], 'highest_without': [int(s) for s in hi], 'same_sign': int(sum(v * full > 0 for v in z.values()))}
        out[lab] = o
    return out


def windows(V, K):
    out = {}
    for w in WINDOWS:
        y = annual(V, w, D); d = PT.describe(y.to_numpy(), list(y.index), 1.0)
        out[w] = {'mean': d['mean'], 'ci90': d['ci90'], 'without_2025': float(y.drop(2025).mean()), 'differ': int((K[w] != K[D]).sum()), 'later': int((K[w] > K[D]).sum()), 'earlier': int((K[w] < K[D]).sum()),
                  '2025': {c: MONTH[K.loc[(2025, f'wfp_wheat_{c}'), w]] for c in ('Lahore', 'Multan')}}
    n = K[list(WINDOWS)].nunique(axis=1).value_counts()
    out['different sale months among the five windows'] = {int(k): int(v) for k, v in n.sort_index().items()}
    return out


# ------------------------------------------------------------------------------------------------ the split in 2025
def pool(E, o, h, newest, oldest):
    """Errors at lead h known at o, of forecasts issued fewer than `oldest` and at least `newest` months before o."""
    e = E[(E.h == h) & (E.t <= o) & (E.o <= o - newest)]
    return (e if oldest is None else e[e.o > o - oldest]).e.to_numpy()


def split(E, Q, price, pol, u, s=2025):
    """The first month in which the rules with 24 and 36 months of errors act differently, and what each description of risk says then."""
    may = pd.Period(f'{s}-05', 'M'); r = pol.get(may) + SPREAD; q = {w: d[d.unique_id == u] for w, d in Q.items()}
    P = {'errors of 24 months': (0, 24), 'errors of 36 months': (0, 36), 'errors of 48 months': (0, 48), 'errors of 60 months': (0, 60), 'all past errors': (0, None), 'only the 12 extra months': (24, 36)}
    for km in range(8):
        o = may + km; Rk = price[(u, o)] / price[(u, may)]; now = DV.value(Rk, km, r, LAM); med = q['raw'][q['raw'].o == o].sort_values('h')['q0.50'].to_numpy()[: 8 - km]
        ce = lambda x, h: DV.u_inv(DV.u(DV.value(Rk * np.exp(x), km + h, r, LAM), G).mean(), G)
        best = {'median': [ce(np.array([m]), h) for h, m in enumerate(med, 1)]}
        rec = q['recal'][q['recal'].o == o].sort_values('h')[DV.QC].to_numpy()[: 8 - km]; best['distribution'] = [ce(DV.to100(rec[h - 1])[0], h) for h in range(1, len(med) + 1)]
        for lab, (new, old) in P.items():
            v = []
            for h, m in enumerate(med, 1):
                e = pool(E, o, h, new, old); e = e - np.median(e); v.append(ce(DV.to100(m + np.quantile(e, DV.QL))[0], h))
            best[lab] = v
        act = {k: bool(now >= max(v)) for k, v in best.items()}
        if act['errors of 24 months'] == act['errors of 36 months']:
            continue
        h = int(np.argmax(best['errors of 36 months'])) + 1; rows = []
        for lab, v in best.items():
            j = int(np.argmax(v)) + 1; row = dict(market=city(u), month=MONTH[km], description=lab, sell_now=now, best_wait=max(v), best_month=MONTH[km + j], gain_pct=100 * (max(v) / now - 1), sells=act[lab], value_at_common_month=v[h - 1], common_month=MONTH[km + h])
            if lab in P:
                e = pool(E, o, h, *P[lab]); c = e - np.median(e)
                row.update(errors=len(e), median_error=np.median(e), p10=np.quantile(e, .1), p90=np.quantile(e, .9), p10_centered=np.quantile(c, .1), p90_centered=np.quantile(c, .9))
            rows.append(row)
        return rows
    raise RuntimeError('the two windows never act differently')


def main():
    import rebuild_ways as RW
    import score_benchmark as SB
    V, K = tables(); J, T = three_way(V, K); J['influence'] = influence(V); J['windows'] = windows(V, K)
    T = T.reset_index(); T['market'] = T.unique_id.map(city)
    T[T.pattern != 'all the same'].drop(columns='unique_id').to_csv(RESULTS + 'three_way_cases.csv', index=False, float_format='%.6f')
    _, price, pol = DV.load(); Q = RW.quantiles(SB.load()); E = PR.past_errors(); E = E[E.model == 'ens']
    S = pd.DataFrame([x for c in ('Lahore', 'Multan') for x in split(E, Q, price, pol, f'wfp_wheat_{c}')]); S.to_csv(RESULTS + 'window_split.csv', index=False, float_format='%.6f')
    J['split'] = {c: {'month': d.month.iloc[0], 'common_month': d.common_month.iloc[0], **{x.description: {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in x._asdict().items() if k not in ('Index', 'market', 'month', 'description', 'common_month')} for x in d.itertuples()}}
                  for c, d in S.groupby('market')}
    json.dump(J, open(RESULTS + 'decision_accounting.json', 'w'), indent=1, default=float)
    print(pd.DataFrame(J['patterns']).T.round(3).to_string()); print({k: J[k]['sales'] | {'seasons': J[k]['seasons']} for k in ('r_minus_d', 'd_minus_m')}); print(J['2025'])
    for k, o in J['influence'].items():
        print(k, round(o['mean'], 3), {n: (round(o[n]['lowest'], 3), o[n]['lowest_without'], round(o[n]['highest'], 3), o[n]['highest_without'], f"{o[n]['same_sign']}/{o[n]['sets']}") for n in ('without 1', 'without 2')})
    print(pd.DataFrame({w: J['windows'][w] for w in WINDOWS}).T.to_string()); print(J['windows']['different sale months among the five windows'])
    print(T[T.pattern != 'all the same'][['season', 'market', 'pattern', 'median', 'distribution', 'recent_errors', 'r_minus_d', 'd_minus_m', 'contribution_r_minus_d']].round(3).to_string(index=False))
    print(S.round(4).to_string(index=False))


if __name__ == '__main__':
    main()

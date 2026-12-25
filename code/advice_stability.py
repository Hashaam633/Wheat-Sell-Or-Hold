"""
Exploratory (added in v1.27 after an outside audit; defined in docs/analysis_spec_v1.27.md, part 3, before it was run): how often does the
advice change with the random start of the two neural networks, what is a change worth, and can the forecast itself tell which advice is
fragile?

The 15 trainings of DeepAR and the transformer (results/deep_refits_sales.csv: five random starts each with the paper's settings, without the
Lahore-Multan average, and with larger networks) give 15 sales for each of the 60 market-seasons and each way of giving advice (rule B,
gamma 2, base costs): M = the median treated as certain, D = the recalibrated distribution, R = the median plus recent errors.
  change   market-seasons with at least two sale months; mean absolute difference between the values of two runs, over all pairs of runs
  close    the smallest absolute gain promised by waiting, in percent, over the months until the sale in the paper's own run
           (threshold_trace.py); a close call is below 1 percent (also 0.5 and 2)
The last part gives the size of the differences between two ways in the paper's own run. The runs share the 13 harvests and nine of the eleven
models, so this describes one source of change, and nothing is tested.
Outputs: results/advice_stability.json, results/advice_stability.csv (one row per market-season and way)
"""
import itertools
import json

import numpy as np
import pandas as pd

from decision_accounting import city
from paths import RESULTS
from threshold_trace import paths, sale

KEY = ['season', 'unique_id']
WAYS = {'median': 'M', 'recal': 'D', 'pr36': 'R'}
LIMITS = (0.5, 1.0, 2.0)


def pairwise(V):
    """Mean absolute difference between two columns (runs), over all pairs, in points; and highest minus lowest."""
    a = 100 * V.to_numpy()
    return np.mean([np.abs(a[:, i] - a[:, j]) for i, j in itertools.combinations(range(a.shape[1]), 2)], axis=0), a.max(axis=1) - a.min(axis=1)


def main():
    S = pd.read_csv(RESULTS + 'deep_refits_sales.csv'); S = S[S.way.isin(WAYS)]; P = paths()
    runs = sorted(r for r in S.run.unique() if '_seed' in r); assert len(runs) == 15
    groups = {'five': [r for r in runs if r.startswith('paper_')], 'fifteen': runs}; assert len(groups['five']) == 5
    rows = []
    for w in WAYS:
        X = S[S.way == w]; K, V = [X.pivot(index=KEY, columns='run', values=c) for c in ('k_B', 'V_B')]; assert len(K) == 60
        t = pd.DataFrame({'way': w}, index=K.index)
        for g, rr in groups.items():
            t[f'months_{g}'] = K[rr].nunique(axis=1); t[f'difference_{g}'], t[f'range_{g}'] = pairwise(V[rr])
        call = {}
        for i in K.index:
            p = P[i][1][w]; k = sale(p, 0.0); assert k == K.loc[i, 'stored'], (w, i)
            call[i] = min(abs(100 * (wait / now - 1)) for now, wait, _ in p[:k + 1])
        t['closest_call'] = pd.Series(call); rows.append(t.reset_index())
    T = pd.concat(rows, ignore_index=True); T['market'] = T.unique_id.map(city)
    T[['season', 'market', 'way'] + [f'{c}_{g}' for g in groups for c in ('months', 'difference', 'range')] + ['closest_call']].to_csv(RESULTS + 'advice_stability.csv', index=False, float_format='%.6f')
    J = {'runs': {g: len(r) for g, r in groups.items()}, 'change': {}, 'close calls': {}, 'two ways in the run of the paper': {}}
    for w in WAYS:
        d = T[T.way == w]; J['change'][w] = {}; J['close calls'][w] = {}
        for g in groups:
            ch = d[f'months_{g}'] > 1
            J['change'][w][g] = {'market_seasons': int(ch.sum()), 'most_months': int(d[f'months_{g}'].max()), 'difference_when_changing': float(d.loc[ch, f'difference_{g}'].mean()), 'difference_all': float(d[f'difference_{g}'].mean()),
                                 'range_when_changing': float(d.loc[ch, f'range_{g}'].mean()), 'largest_range': float(d[f'range_{g}'].max())}
            for x in LIMITS:
                c = d.closest_call < x
                J['close calls'][w].setdefault(f'{x:g} percent', {'close': int(c.sum()), 'other': int((~c).sum())})[g] = {'changing_if_close': int((c & ch).sum()), 'changing_if_not': int((~c & ch).sum())}
        J['close calls'][w]['median closest call, changing / not, five'] = [float(d.closest_call[d.months_five > 1].median()), float(d.closest_call[d.months_five == 1].median())]
    st = S[S.run == 'stored']; K, V = [st.pivot(index=KEY, columns='way', values=c) for c in ('k_B', 'V_B')]
    for a, b in (('recal', 'median'), ('pr36', 'recal'), ('pr36', 'median')):
        x = 100 * (V[a] - V[b])[K[a] != K[b]]
        J['two ways in the run of the paper'][f'{a} - {b}'] = {'different': int(len(x)), 'better': int((x > 0).sum()), 'worse': int((x < 0).sum()), 'mean_absolute': float(x.abs().mean()), 'first_season': int(x.index.get_level_values(0).min())}
    first = S[S.way.isin(['recal', 'median'])].pivot(index=['run'] + KEY, columns='way', values='k_B'); early = first[(first.recal != first['median']) & (first.index.get_level_values(1) < 2020)]
    J['runs in which distribution and median differ before 2020'] = int(sum(r in set(early.index.get_level_values(0)) for r in runs))
    json.dump(J, open(RESULTS + 'advice_stability.json', 'w'), indent=1)
    for w, lab in WAYS.items():
        print(lab, J['change'][w]); print('   ', J['close calls'][w])
    print(J['two ways in the run of the paper'], '| runs that differ before 2020:', J['runs in which distribution and median differ before 2020'])


if __name__ == '__main__':
    main()

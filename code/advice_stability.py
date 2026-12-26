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
Added in v1.28 after a review (docs/analysis_spec_v1.28.md, parts 1 and 2):
  timing   for the cases in which the five trainings with the paper's settings have more than one sale month: does the first close call in the
           paper's own run come before the earliest of these sale months (in which the trainings first part), in that month, after it, or never?
  weight   the mean absolute difference between two trainings with every case counted and the harvests weighted equally, for each of the
           three settings, also with one harvest left out
  pairs    (part 8) over the ten pairs of the five trainings: how often two trainings sell in different months, how far apart the two sales lie
           in months and in points when they do, and how long each way stores on average; harvests weighted equally
  share    (part 8) how much of the weighted mean absolute difference falls on the cases whose first close call comes before the trainings
           part, in that month, after it, or never; also with each of the five trainings as the one that gives the warning for the other four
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
SETTINGS = {'paper': 'the settings of the paper', 'larger': 'larger networks', 'no_average': 'without the Lahore-Multan average'}


def pairwise(V):
    """Mean absolute difference between two columns (runs), over all pairs, in points; and highest minus lowest."""
    a = 100 * V.to_numpy()
    return np.mean([np.abs(a[:, i] - a[:, j]) for i, j in itertools.combinations(range(a.shape[1]), 2)], axis=0), a.max(axis=1) - a.min(axis=1)


def label(first_close, first_sale):
    """The first close call against the month in which the trainings first part."""
    return 'never' if first_close < 0 else 'before' if first_close < first_sale else 'same month' if first_close == first_sale else 'after'


def timing(T):
    c = T[T.months_five > 1]; lab = [label(a, b) for a, b in zip(c.first_close_call, c.first_sale_five)]; may = T.first_close_call == 0
    count = lambda v: {x: int(sum(y == x for y in v)) for x in ('before', 'same month', 'after', 'never')}
    return {**{w: count([y for y, v in zip(lab, c.way) if v == w]) for w in WAYS}, 'all': count(lab), 'cases': int(len(c)),
            'market-seasons behind the cases': int(c[KEY].drop_duplicates().shape[0]), 'close calls': int((T.first_close_call >= 0).sum()),
            'close calls that did not change': int(((T.first_close_call >= 0) & (T.months_five == 1)).sum()),
            'market-seasons with a close call': int(T[T.first_close_call >= 0][KEY].drop_duplicates().shape[0]),
            'May alone': {'close calls': int(may.sum()), 'changing': int((may & (T.months_five > 1)).sum())}}


def weight(T):
    out = {}
    for s in SETTINGS:
        Y = T.pivot_table(index='season', columns='way', values=f'difference_{s}'); A = T.groupby('way')[f'difference_{s}'].mean(); assert len(Y) == 13
        less = {int(y): Y.drop(index=y).mean() for y in Y.index}; q = {}
        for w in WAYS:
            q[w] = {'market_seasons_equal': float(A[w]), 'harvests_equal': float(Y[w].mean()), 'without_2025': float(less[2025][w])}
        q['harvests without which the distribution is not the steadiest'] = [y for y, m in less.items() if m['recal'] >= min(m['median'], m['pr36'])]
        out[s] = q
    return out


def pairs(T):
    """Two trainings compared: every market-season has ten pairs, the markets of a harvest and the harvests count equally."""
    even = lambda c, v: float(v.groupby(c.season).mean().mean()); out = {}
    for w in WAYS:
        c = T[T.way == w]; p = even(c, c.pairs_apart / 10); assert len(c) == 60
        out[w] = {'pairs in different months': int(c.pairs_apart.sum()), 'of': 600, 'share_pct': 100 * p, 'months apart when different': even(c, c.months_apart / 10) / p,
                  'points apart when different': even(c, c.difference_paper) / p, 'points apart, all pairs': even(c, c.difference_paper), 'months stored': even(c, c.stored)}
    return out


def shares(T, lab):
    """Percent of the mean absolute difference (ways, markets of a harvest and harvests weighted equally) by the time of the first close call."""
    w = T.difference_paper / T.groupby(['way', 'season']).season.transform('size'); lab = pd.Series(lab, index=T.index); tot = w.sum()
    return {x: float(100 * w[(lab == x) & (T.months_five > 1)].sum() / tot) for x in ('before', 'same month', 'after', 'never')}


def rotation(S, runs):
    """Each training in turn gives the warning (its own path up to its own sale); the other four say whether and when the advice parts."""
    import deep_refits as DR
    import rebuild_ways as RW
    F, price, pol, _, _ = DR.stored(); out = {}
    for r in runs:
        N = pd.read_csv(RESULTS + f'deep_refits/{r}.csv.xz'); P = paths(RW.quantiles(DR.replace(F, DR.as_log_ratios(N, price))), price, pol); rest = [x for x in runs if x != r]; rows = []
        for w in WAYS:
            X = S[S.way == w]; K, V = [X.pivot(index=KEY, columns='run', values=c) for c in ('k_B', 'V_B')]; dif = pd.Series(pairwise(V[rest])[0], index=V.index)
            for i in K.index:
                p = P[i][1][w]; k = sale(p, 0.0); assert k == K.loc[i, r], (r, w, i)
                g = next((m for m, (now, wait, _) in enumerate(p[:k + 1]) if abs(100 * (wait / now - 1)) < 1), -1)
                rows.append((w, i[0], K.loc[i, rest].nunique(), label(g, int(K.loc[i, rest].min())), dif[i]))
        T = pd.DataFrame(rows, columns=['way', 'season', 'months_five', 'lab', 'difference_paper']); out[r] = shares(T, T.lab)
    return out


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
        call, first = {}, {}
        for i in K.index:
            p = P[i][1][w]; k = sale(p, 0.0); assert k == K.loc[i, 'stored'], (w, i)
            gaps = [abs(100 * (wait / now - 1)) for now, wait, _ in p[:k + 1]]; call[i] = min(gaps); first[i] = next((m for m, g in enumerate(gaps) if g < 1), -1)
        t['closest_call'] = pd.Series(call); t['first_close_call'] = pd.Series(first)                 # month 0 is May; -1: no close call up to the sale
        t['first_sale_five'] = K[groups['five']].min(axis=1).astype(int)
        for s in SETTINGS:
            t[f'difference_{s}'] = pairwise(V[[r for r in runs if r.startswith(s + '_seed')]])[0]
        months = K[groups['five']].to_numpy(); two = list(itertools.combinations(range(5), 2))
        t['pairs_apart'] = [sum(a[i] != a[j] for i, j in two) for a in months]; t['months_apart'] = [sum(abs(a[i] - a[j]) for i, j in two) for a in months]; t['stored'] = months.mean(axis=1)
        t['most_moved'] = [[int((K[r] != K['stored']).sum()) for r in groups['five']]] * len(t); rows.append(t.reset_index())
    T = pd.concat(rows, ignore_index=True); T['market'] = T.unique_id.map(city)
    T[['season', 'market', 'way'] + [f'{c}_{g}' for g in groups for c in ('months', 'difference', 'range')] + ['closest_call', 'first_close_call', 'first_sale_five'] + [f'difference_{s}' for s in SETTINGS]].to_csv(RESULTS + 'advice_stability.csv', index=False, float_format='%.6f')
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
    J['timing of the first close call'], J['weight of the changes'] = timing(T), weight(T)
    J['pairs of trainings'] = pairs(T); J['share of the differences'] = {'warning from the run of the paper': shares(T, [label(a, b) for a, b in zip(T.first_close_call, T.first_sale_five)]), 'warning from one training for the other four': rotation(S, groups['five'])}
    J['sales that one training moves against the run of the paper'] = {w: T[T.way == w].most_moved.iloc[0] for w in WAYS}
    json.dump(J, open(RESULTS + 'advice_stability.json', 'w'), indent=1)
    for w, lab in WAYS.items():
        print(lab, J['change'][w]); print('   ', J['close calls'][w])
    print(J['pairs of trainings']); print(J['share of the differences'])
    print(J['timing of the first close call']); print(J['weight of the changes']); print(J['sales that one training moves against the run of the paper'])
    print(J['two ways in the run of the paper'], '| runs that differ before 2020:', J['runs in which distribution and median differ before 2020'])


if __name__ == '__main__':
    main()

"""
Numbers that describe the result of the U.S. test and are not part of its registered output. They were chosen on December 26, 2026,
after the result was known, so they explain it and support no claim of their own. It is not one of the 21 registered files.

  agreement     in how many state-seasons the median, the model distribution and the recent errors sell in the same month, and what
                the sales earned where two of them differ (rule B, gamma 2, base costs)
  shortfall     safety-first rule: the average distance of a sale below the reference price over all sales (a sale at or above it counts
                as zero), so the share of sales below the price and their depth in one number, for both fallbacks
  forecasts     what the median's advice earned over a sale in the harvest month, and what the best of the nine months would have earned
Averages are taken as in the test: states of a crop, then the three crops, then the 42 harvest years. Intervals: sign flips of whole
harvest years (code/paired_tests.py).
Input: results/us_rows.csv.gz, data/us_panel.csv, data/fedfunds.csv        Output: results/us_extra.json
"""
import json
import os

import numpy as np
import pandas as pd

from us_config import CREDIT_SPREAD, HERE
import paired_tests as PT

RES, DATA = os.path.join(HERE, 'results'), os.path.join(HERE, 'data')
CASE = ['crop', 'unique_id', 'season']


def yearly(s):
    """States, then crops: one number per harvest year from a value per state-season."""
    return s.groupby(level=['season', 'crop']).mean().unstack('crop').mean(axis=1)


def line(x):
    lo, hi = PT.ci(x.to_numpy())
    return {'mean': float(x.mean()), 'median': float(x.median()), 'ci90': [lo, hi], 'positive': int((x > 1e-9).sum()), 'negative': int((x < -1e-9).sum())}


def split(a, b, ka, kb):
    """Where the two sell in different months: who sells first, who earns more, and by how much (points of the harvest price)."""
    d = 100 * (a - b)[ka != kb]
    return {'different': int(len(d)), 'first_earlier': int((ka < kb).sum()), 'first_later': int((ka > kb).sum()), 'first_better': int((d > 1e-9).sum()), 'first_worse': int((d < -1e-9).sum()),
            'mean_gain_when_better': float(d[d > 1e-9].mean()), 'mean_loss_when_worse': float(d[d < -1e-9].mean()), 'mean_absolute': float(d.abs().mean()), 'share_over_10_points': float((d.abs() > 10).mean())}


def main():
    X = pd.read_csv(os.path.join(RES, 'us_rows.csv.gz')); X = X[X.forecaster == 'ens']
    B = X[(X.rule == 'B') & (X.variant == 'base') & (X.gamma == 2)]
    V, K = [B.pivot(index=CASE, columns='way', values=c) for c in ('V', 'k')]
    out = {'agreement': {'state_seasons': len(V), 'all_three_same': int(((K['median'] == K.recal) & (K.recal == K.pr36)).sum()), 'distribution_as_median': int((K['median'] == K.recal).sum()),
                         'recent_errors_as_median': int((K['median'] == K.pr36).sum()), 'recent_errors_as_distribution': int((K.recal == K.pr36).sum()),
                         'pr36 - recal': split(V.pr36, V.recal, K.pr36, K.recal), 'recal - median': split(V.recal, V['median'], K.recal, K['median'])}}
    out['shortfall'] = {}
    for var in ('base', 'common fallback'):
        S = X[(X.rule == 'SF') & (X.variant == var)]; Z = S.assign(z=100 * np.maximum(S.b - S.V, 0)).pivot(index=CASE, columns='way', values='z')
        below = S.assign(z=100.0 * (S.V < S.b - 1e-12)).pivot(index=CASE, columns='way', values='z'); fb = S.assign(z=100.0 * S.fallback.astype(float)).pivot(index=CASE, columns='way', values='z')
        T = {w: {'average': float(yearly(Z[w]).mean()), 'below_pct': float(yearly(below[w]).mean()), 'fallback_pct': float(yearly(fb[w]).mean())} for w in ('median', 'pr', 'pr36', 'raw', 'recal')}
        out['shortfall'][var] = {'state_seasons': len(Z), 'ways': T, **{f'{a} - {b}': line(yearly(Z[a] - Z[b])) for a, b in (('recal', 'median'), ('pr36', 'median'), ('pr36', 'recal'))}}
    P = pd.read_csv(os.path.join(DATA, 'us_panel.csv')); F = pd.read_csv(os.path.join(DATA, 'fedfunds.csv')); F.columns = ['date', 'rate']
    price = {(r.unique_id, int(r.ym[:4]) * 12 + int(r.ym[5:]) - 1): r.y for r in P.itertuples()}; base = P.drop_duplicates('unique_id').set_index('unique_id').base
    rate = {int(d[:4]) * 12 + int(d[5:7]) - 1: x / 100 + CREDIT_SPREAD for d, x in zip(F.date, F.rate)}; best = {}
    for c, u, s in V.index:
        t = 12 * s + int(base[u]) - 1
        best[(c, u, s)] = max((price[(u, t + k)] / price[(u, t)] * 0.997 ** k - 0.003 * k) / (1 + rate[t]) ** (k / 12) for k in range(9))
    best = pd.Series(best); best.index.names = CASE
    out['forecasts'] = {'median over a harvest sale': line(yearly(100 * (V['median'] - 1))), 'distribution over a harvest sale': line(yearly(100 * (V.recal - 1))), 'best month in hindsight over a harvest sale': float(yearly(100 * (best - 1)).mean()),
                        'sold in the harvest month': {w: int((K[w] == 0).sum()) for w in ('median', 'recal', 'pr36')}}
    json.dump(out, open(os.path.join(RES, 'us_extra.json'), 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

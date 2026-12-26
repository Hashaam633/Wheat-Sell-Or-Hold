"""
Described (added in v1.29 after the result of the test was known; defined in docs/analysis_spec_v1.29.md, part 3, before it was run): how far
do the results of the U.S. test carry to other costs of waiting, to other prices than the monthly average, and to single states? Not one of
the 21 registered files; the registered test, its margin and its reading are not touched, and nothing here is a test.

(a) months stored by each way, and what one more point of cost a month would change if nobody changed his advice; (b) what a farmer's own price
around the monthly average adds to the uncertainty of the mean; (c) each of the 43 state series; all in code/carry.py, with the weights of the
test: the states of a crop, then the three crops, then the 42 harvests. (d) the settings that the protocol lists without a test (the rows of
Table S72): in how many of them the 90 percent interval stays within one point.
Input: results/us_rows.csv.gz, results/us_results.json, data/us_panel.csv, data/fedfunds.csv        Output: results/us_carry.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES, DATA = os.path.join(HERE, 'results'), os.path.join(HERE, 'data')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import carry as CA  # noqa: E402
from us_config import CREDIT_SPREAD, CROPS, MARGIN  # noqa: E402

CASE = ['unique_id', 'crop', 'season']
PAIRS = {'R - D': ('pr36', 'recal'), 'D - M': ('recal', 'median'), 'R - M': ('pr36', 'median')}
SETTINGS = ['base', 'expected utility, gamma 2', 'certainty equivalent by season', 'one-month lag', 'storage cost doubled', 'gamma 0', 'gamma 1', 'gamma 4', 'harvests 1984-2004', 'harvests 2005-2025']
WINDOWS = {'errors of 24 months': 'pr24', 'errors of 48 months': 'pr48', 'errors of 60 months': 'pr60', 'all past errors': 'pr'}


def settings(R):
    """The intervals behind Table S72, by pair."""
    B, S = R['robustness'], R['single_models']; out = {}
    for name, (a, b) in PAIRS.items():
        rows = {k: B[f'{k}|{a} - {b}'] for k in SETTINGS} | {k: B[f'{k}|{w} - {b}'] for k, w in WINDOWS.items() if a == 'pr36' and f'{k}|{w} - {b}' in B} | {f'{m} alone': o[f'{a} - {b}'] for m, o in S.items()}
        inside = {k: bool(d['ci90'][0] > -MARGIN and d['ci90'][1] < MARGIN) for k, d in rows.items()}
        out[name] = {'settings': len(rows), 'within the margin': sum(inside.values()), 'beyond it': {k: rows[k]['ci90'] for k, v in inside.items() if not v}, 'without zero': [k for k, d in rows.items() if d['ci90'][0] > 0 or d['ci90'][1] < 0],
                     'lowest end': min(d['ci90'][0] for d in rows.values()), 'highest end': max(d['ci90'][1] for d in rows.values())}
    return out


def main():
    X = pd.read_csv(os.path.join(RES, 'us_rows.csv.gz')); X = X[(X.forecaster == 'ens') & (X.rule == 'B') & (X.variant == 'base') & (X.gamma == 2)]
    V, K = [X.pivot(index=CASE, columns='way', values=c) for c in ('V', 'k')]; assert len(V) == 1768
    u, crop, s = [V.index.get_level_values(c) for c in CASE]
    n = V.groupby(level=['crop', 'season'])['median'].transform('size'); w = 1 / (s.nunique() * len(CROPS) * n)
    P = pd.read_csv(os.path.join(DATA, 'us_panel.csv')); base = P.drop_duplicates('unique_id').set_index('unique_id').base
    f = pd.read_csv(os.path.join(DATA, 'fedfunds.csv')); f.columns = ['date', 'v']; f = f.set_index(pd.PeriodIndex(pd.to_datetime(f.date), freq='M')).v.astype(float) / 100
    first = pd.Series([12 * y + int(base[i]) - 1 for i, y in zip(u, s)], index=V.index)
    r = pd.Series([float(f[pd.Period(f'{y}-{int(base[i]):02d}', 'M')]) + CREDIT_SPREAD for i, y in zip(u, s)], index=V.index)
    R = json.load(open(os.path.join(RES, 'us_results.json'))); A = R['all crops']; J = {'sd of the price': CA.SD, 'comparisons': {}, 'by crop': {}}
    for name, (a, b) in PAIRS.items():
        T = CA.frame(V, K, a, b, w, r, first, crop); o = J['comparisons'][name] = CA.describe(T); d = A['robustness'][f'base|{a} - {b}']; assert abs(d['mean'] - o['net']) < 1e-6
        o['standard error over harvests'] = float(d['sd'] / np.sqrt(d['n'])); J['by crop'][name] = {}
        for c in CROPS:
            t = T[crop == c].copy(); t['w'] = t.w / t.w.sum(); x = J['by crop'][name][c] = {**CA.exposure(t), 'noise': CA.noise(t), 'places': CA.spread(CA.places(t))}
            assert abs(x['net'] - R[c]['robustness'][f'base|{a} - {b}']['mean']) < 1e-6
    J['settings'] = settings(A)
    json.dump(J, open(os.path.join(RES, 'us_carry.json'), 'w'), indent=1); CA.show(J)
    for name, q in J['by crop'].items():
        print(name, {c: {'net': round(x['net'], 2), 'more months': round(x['more months'], 2), 'one point': round(x['one point more a month'], 2), 'places': x['places']['places']} for c, x in q.items()})
    for name, o in J['settings'].items():
        print(name, o['within the margin'], 'of', o['settings'], 'within one point; beyond:', {k: [round(z, 2) for z in v] for k, v in o['beyond it'].items()}, '; without zero:', o['without zero'], f"; ends {o['lowest end']:.2f} to {o['highest end']:.2f}")


if __name__ == '__main__':
    main()

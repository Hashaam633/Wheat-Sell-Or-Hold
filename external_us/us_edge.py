"""
Exploratory (added on December 26, 2026, after the result of the U.S. test was known and after an outside audit of draft v1.25; defined in
docs/analysis_spec_v1.27.md, part 1, before it was run). It is not one of the 21 registered files and changes nothing in them.

The protocol calls the recent errors "the errors of forecasts made in the previous 36 months". The registered program counts forecasts issued
at most 35 months before the decision (code/point_risk.py), as the paper does for Pakistan. This script repeats the U.S. sales with the
forecasts issued exactly 36 months before counted as well, and does the same for the windows of 24, 48 and 60 months. The registered result
stands; the other reading is described next to it, with the case of the protocol's table into which it would fall.

It uses the functions of the registered program (us_test.py) and starts from the stored ensemble (results/us_ensemble.csv.xz, six decimals).
With the registered window it must give the registered sales.
Input: results/us_ensemble.csv.xz, results/us_rows.csv.gz, data/        Output: results/us_edge.json, results/us_edge_rows.csv.gz
"""
import json
import os

import numpy as np
import pandas as pd

import us_test as UT                                                     # puts code/ on the path
from us_config import GAMMA_MAIN, HERE, MARGIN

import paired_tests as PT  # noqa: E402

RES, DATA = os.path.join(HERE, 'results'), os.path.join(HERE, 'data')
SIZES = (24, 36, 48, 60)
EDGE = {f'pr{w}+': w + 1 for w in SIZES}                                 # with whole months, o' > o - (W + 1) is o' >= o - W
CASE = ['crop', 'unique_id', 'season']


def ensemble(N, E):
    """The stored ensemble of one crop in the format of us_test.load_forecasts: with the outcome and the mask of missing months."""
    F = E[E.unique_id.str.startswith(N.crop + '_')].copy(); F['o'] = pd.PeriodIndex(F.origin, freq='M'); t = [o + int(h) for o, h in zip(F.o, F.h)]
    F['y'] = np.array([np.log(N.actual[(u, b)] / N.actual[(u, a)]) if (u, b) in N.actual else np.nan for u, a, b in zip(F.unique_id, F.o, t)])
    F['masked'] = np.array([(u, a) in N.gap or (u, b) in N.gap for u, a, b in zip(F.unique_id, F.o, t)])
    return F.assign(model='ens')[['model', 'unique_id', 'o', 'h'] + UT.QC + ['y', 'masked']].reset_index(drop=True)


def line(X, a, b, stat='mean', margin=True):
    """Way a minus way b as in the registered test; the registered comparisons are recomputed from the same program and must agree."""
    x, se = UT.seasonal(X, a, b, stat); d = PT.describe(x, se, MARGIN, both=True) if margin else PT.describe(x, se, both=True)
    return {k: d[k] for k in ('mean', 'median', 'ci90', 'wide90', 'positive', 'negative', 'zero')} | ({'case': UT.case(*d['wide90'])} if margin else {})


def main():
    E = pd.read_csv(os.path.join(RES, 'us_ensemble.csv.xz')); rows = []
    UT.OTHER = {**UT.OTHER, **EDGE}; ways = list(UT.WAYS); UT.WAYS = [w for w in ways if w not in ('mean', 'mark36', 'raw')] + ['pr36+']      # the safety-first rule is run for the ways in this list
    for crop in UT.CROPS:
        N = UT.Panel(DATA, crop); Q = UT.advice_quantiles(ensemble(N, E), N, windows=True)
        rows.append(UT.decisions(Q, N, [GAMMA_MAIN])[0]); print(crop, 'done', flush=True)
    X = pd.concat(rows, ignore_index=True); X = X[X.variant.isin(['base', 'common fallback'])].drop_duplicates(['way', 'rule', 'variant'] + CASE)      # pr36+ stands in both lists of ways
    S = pd.read_csv(os.path.join(RES, 'us_rows.csv.gz')); S = S[(S.forecaster == 'ens') & S.variant.isin(['base', 'common fallback']) & ((S.rule == 'SF') | (S.gamma == GAMMA_MAIN))]
    k = ['way', 'rule', 'variant'] + CASE; a, b = X[~X.way.isin(EDGE)].set_index(k), S.set_index(k); a, b = a[['V', 'k']].sort_index(), b[['V', 'k']]
    b = b.reindex(a.index); assert b.notna().all().all() and (a.k == b.k).all() and np.abs(a.V - b.V).max() < 2e-6                      # the registered sales
    J = {'sales that agree with the registered ones': int(len(a)), 'main comparison': {}, 'U2 with 36 months': {}, 'sales below the reference price': {}, 'sales in another month': {}, 'crops': {}}
    B = UT.pick(X); K = B.pivot(index=CASE, columns='way', values='k'); V = B.pivot(index=CASE, columns='way', values='V')
    for w in SIZES:
        p = f'pr{w}'; J['main comparison'][str(w)] = {'window of the program': line(B, p, 'recal'), 'with the month at the edge': line(B, p + '+', 'recal')}
        d = 100 * (V[p + '+'] - V[p])[K[p] != K[p + '+']]
        J['sales in another month'][str(w)] = {'state_seasons': int(len(d)), 'of': len(K), 'better': int((d > 1e-9).sum()), 'worse': int((d < -1e-9).sum()), 'mean_absolute': float(d.abs().mean()), 'mean_over_all': float(d.sum() / len(K))}
    for lab, p in (('window of the program', 'pr36'), ('with the month at the edge', 'pr36+')):
        J['U2 with 36 months'][lab] = line(B, p, 'pr'); J['main comparison']['36'][lab + ', minus the median'] = line(B, p, 'median')
        J['sales below the reference price'][lab] = {v: line(UT.pick(X, 'SF', v), 'median', p, 'below', False) for v in ('base', 'common fallback')}
        J['crops'][lab] = {c: line(B[B.crop == c], p, 'recal') for c in UT.CROPS}
        for v in ('base', 'common fallback'):
            J['sales below the reference price'][lab][v]['share_pct'] = float(UT.table4(X)[f'SF|{v}|{p}']['below_reference_pct'])
    P = json.load(open(os.path.join(RES, 'us_results.json')))['all crops']; m = J['main comparison']['36']['window of the program']
    assert abs(m['mean'] - P['primary']['mean']) < 1e-5 and np.allclose(m['wide90'], P['primary']['wide90'], atol=1e-3) and f"case {m['case']}:" in P['primary']['verdict']
    X[X.way == 'pr36+'].drop(columns=['gamma', 'fallback']).to_csv(os.path.join(RES, 'us_edge_rows.csv.gz'), index=False, compression={'method': 'gzip', 'mtime': 0}, float_format='%.8f')
    json.dump(J, open(os.path.join(RES, 'us_edge.json'), 'w'), indent=1)
    f = lambda d: f"{d['mean']:+.3f} ({d['wide90'][0]:+.2f} to {d['wide90'][1]:+.2f})" + (f" case {d['case']}" if 'case' in d else '')
    for w, d in J['main comparison'].items():
        print(f"{w} months, recent errors - distribution: {f(d['window of the program'])} | with the edge {f(d['with the month at the edge'])}; another month in {J['sales in another month'][w]}")
    print('minus the median:', {k_: f(v) for k_, v in J['main comparison']['36'].items() if 'median' in k_}); print('U2:', {k_: f(v) for k_, v in J['U2 with 36 months'].items()})
    print('below the reference:', {k_: {v: (round(d['share_pct'], 2), f(d)) for v, d in x.items()} for k_, x in J['sales below the reference price'].items()}); print('crops:', {k_: {c: f(d) for c, d in x.items()} for k_, x in J['crops'].items()})


if __name__ == '__main__':
    main()

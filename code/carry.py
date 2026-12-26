"""
Described (added in v1.29; defined in docs/analysis_spec_v1.29.md, part 3, before it was run): how far do the simulated results carry to
other costs of waiting, to other prices than the monthly average, and to single markets?

The value of a sale k months after the harvest month is V = [R (1 - loss)^k - cost k] / (1 + r)^(k/12), in units of the harvest-month price.
For two ways of giving advice, a and b, with the weights of the study (markets of a harvest equally, then the harvests):
  months     weighted mean of the months that each way stores, and a minus b
  one point  what the mean difference would change if a month of waiting cost one point of the harvest price more than we assume and nobody
             changed his advice: the weighted mean of -k / (1 + r)^(k/12), a minus b
  noise      a farmer gets the monthly average times (1 + e), e with mean zero and a standard deviation of 5 percent; the standard deviation
             that this adds to the mean difference, by formula: once with e independent between cases and months, once with one e for all
             cases of a crop (all markets of Pakistan) in a calendar month. Two sales in the same month get the same price and add nothing.
  places     for every market or state: harvests, share of harvests with different months, mean absolute and mean difference
The functions are also used by external_us/us_carry.py. Output: results/carry.json
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
from paths import RESULTS

SPREAD, LOSS = DV.COSTS['base']
SD = 0.05                    # standard deviation of the farmer's own price around the monthly average
TOL = 1e-6                   # points


def frame(V, K, a, b, w, r, first, group):
    """One row per case. V, K: values and sale months by way; w: weights that add to one; r: interest rate; first: calendar number of the harvest month."""
    assert abs(w.sum() - 1) < 1e-9
    T = pd.DataFrame({'va': V[a], 'vb': V[b], 'ka': K[a].astype(int), 'kb': K[b].astype(int), 'w': w, 'r': r, 'first': first, 'group': group})
    assert T.notna().all().all()
    for x in 'ab':
        disc = (1 + T.r) ** (-T['k' + x] / 12)
        T['cost' + x], T['g' + x] = -T['k' + x] * disc, T['v' + x] + DV.C_STORE * T['k' + x] * disc    # one more point a month; the price part of the value
    return T


def noise(T, sd=SD):
    """Standard deviation added to the weighted mean difference, in points: independent cases and months; one shock per group and calendar month."""
    C = T[T.ka != T.kb]
    own = 100 * sd * float(np.sqrt((C.w ** 2 * (C.ga ** 2 + C.gb ** 2)).sum()))
    A = pd.concat([pd.DataFrame({'g': C.group, 't': C['first'] + C['k' + x], 'x': s * C.w * C['g' + x]}) for x, s in (('a', 1), ('b', -1))])
    return {'independent': own, 'one shock per crop and month': 100 * sd * float(np.sqrt((A.groupby(['g', 't']).x.sum() ** 2).sum()))}


def exposure(T):
    m = {x: float((T.w * T['k' + x]).sum()) for x in 'ab'}
    return {'months': [m['a'], m['b']], 'more months': m['a'] - m['b'], 'one point more a month': float((T.w * (T.costa - T.costb)).sum()), 'net': float(100 * (T.w * (T.va - T.vb)).sum())}


def places(T, level='unique_id'):
    d = 100 * (T.va - T.vb); d = d.where(d.abs() > TOL, 0.0); g = lambda x: x.groupby(level=level)
    P = pd.DataFrame({'harvests': g(d).size(), 'different_pct': 100 * g((T.ka != T.kb).astype(float)).mean(), 'gross': g(d.abs()).mean(), 'net': g(d).mean()})
    return P


def spread(P):
    q = lambda c: {'min': float(P[c].min()), 'q25': float(P[c].quantile(0.25)), 'middle': float(P[c].median()), 'q75': float(P[c].quantile(0.75)), 'max': float(P[c].max())}
    return {'places': len(P), 'harvests': [int(P.harvests.min()), int(P.harvests.max())], **{c: q(c) for c in ('different_pct', 'gross', 'net')}}


def describe(T):
    P = places(T)
    return {**exposure(T), 'noise': noise(T), 'places': spread(P), 'by place': {u: {k: (int(v) if k == 'harvests' else float(v)) for k, v in x.items()} for u, x in P.to_dict('index').items()}}


def main():
    import deep_refits as DR
    import model_sets as MS
    F, price, pol, _, rows = DR.stored(); J = {'sd of the price': SD, 'comparisons': {}}
    for lab, models in (('eleven', MS.ELEVEN), ('seven', list(MS.SEVEN))):
        _, V, K, _ = MS.sales(F, price, pol, rows, models); assert len(V) == 60
        s = V.index.get_level_values(0); w = pd.Series(1 / (s.nunique() * V.groupby(level=0)[MS.M].transform('size')), index=V.index)
        r = pd.Series([float(pol[pd.Period(f'{x}-05', 'M')]) + SPREAD for x in s], index=V.index)
        for name, (a, b) in MS.CONTRASTS.items():
            T = frame(V, K, a, b, w, r, pd.Series(12 * s.to_numpy() + 4, index=V.index), 'wheat'); o = J['comparisons'][f'{name}, {lab}'] = describe(T)
            y = MS.annual(V, a, b); assert abs(y.mean() - o['net']) < 1e-6; o['standard error over harvests'] = float(y.std(ddof=1) / np.sqrt(len(y)))
    json.dump(J, open(RESULTS + 'carry.json', 'w'), indent=1)
    show(J)


def show(J):
    for k, o in J['comparisons'].items():
        p = o['places']; f = lambda c: f"{p[c]['min']:.2f} to {p[c]['max']:.2f}"
        print(f"{k:14s} net {o['net']:+.2f}; months {o['months'][0]:.2f} and {o['months'][1]:.2f} ({o['more months']:+.2f}); one point more a month {o['one point more a month']:+.2f}; "
              f"noise {o['noise']['independent']:.2f} / {o['noise']['one shock per crop and month']:.2f}, standard error {o['standard error over harvests']:.2f}; "
              f"{p['places']} places with {p['harvests'][0]} to {p['harvests'][1]} harvests: different {f('different_pct')}%, gross {f('gross')}, net {f('net')} (middle half {p['net']['q25']:+.2f} to {p['net']['q75']:+.2f})")


if __name__ == '__main__':
    main()

"""
Exploratory (added in v1.30 after the result of the test was known, with additions in v1.31 and v1.32; defined in docs/analysis_spec_v1.30.md, _v1.31.md and _v1.32.md
before it was run; reviews had already shown the main numbers): what is the advice worth to the U.S. farmer who decides, judged by his own expected utility? Not one of the 21 registered files; the
registered test, its margin and its reading are not touched, and the test is not run again.

The definitions and the functions are in code/utility_value.py. The forecasts are the stored average of the seven models (results/us_ensemble.csv.xz), read by the
second program (check_us.py), with its recalibration factors and past errors. For gamma 1, 2 and 4 the sales are those of the registered run
(results/us_rows.csv.gz); computed again here they are the same but for ties closer than the rounding of the stored average. Averages are taken as in the test: the states of a crop, then the three crops, then the 42 harvests. The intervals are the combined ones of
the protocol. The protocol lists "expected utility instead of the mean value" at gamma 2 among the comparisons reported without a test; the other rows are new.
Added to it: how often the safety-first rule finds no safe month (from results/us_extra.json). For gamma 0 the mean difference is compared with the registered output.
Outputs: results/us_utility.json, results/us_utility_sales.csv.gz
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import check_us as CU  # noqa: E402
import utility_value as UV  # noqa: E402
from us_config import CROPS  # noqa: E402

WINDOW = {'pr': None, 'pr36': 36, 'pr24': 24, 'pr60': 60}


def study():
    """The 1,768 state-seasons of the test, from the stored ensemble."""
    fixed = json.load(open(os.path.join(RES, 'us_results.json')))['all crops']['calendar']['month_by_season']; I, R, r, F = [], [], [], []
    q, lag = {w: [] for w in ('raw', 'recal', *WINDOW)}, {w: [] for w in ('raw', 'recal', 'pr36', 'pr')}; s2, ls2 = [], []
    for name in CROPS:
        C = CU.Crop(name); cells, _ = C.cells(); var = {}

        def spread2(o, h):
            if (o, h) not in var:
                a, e = C.err[h]; var[(o, h)] = float(np.var(e[(a + h <= o) & (a > o - 36)], ddof=1))
            return var[(o, h)]

        def forecast(w, u, o, h):
            z = C.Q[(u, o, h)]
            return z if w == 'raw' else z[9] + C.factor[(u, o, h)] * (z - z[9]) if w == 'recal' else z[9] + C.spread(o, h, WINDOW[w])
        for u, s in cells:
            t = 12 * s + C.harvest[u] - 1; p0 = C.price[(u, t)]; I.append((u, name, s, t)); R.append([C.price[(u, t + k)] / p0 for k in range(9)]); r.append(CU.RATE[t]); F.append(fixed[name][str(s)])
            for w in q:
                q[w].append([forecast(w, u, t + k, j - k) for k, j in UV.PAIR])
            for w in lag:
                lag[w].append([forecast(w, u, t + k - 1, j - k + 1) for k, j in UV.LAGGED])
            s2.append([spread2(t + k, j - k) for k, j in UV.PAIR]); ls2.append([spread2(t + k - 1, j - k + 1) for k, j in UV.LAGGED])
    index = pd.DataFrame(I, columns=['place', 'group', 'season', 'first'])
    return UV.Study(index, np.array(R), np.array(r), {w: np.array(z) for w, z in q.items()}, np.array(s2), {w: np.array(z) for w, z in lag.items()}, np.array(ls2), np.array(F))


def registered(S):
    """The sales of the registered run for gamma 1, 2 and 4, after a comparison with the same sales computed here; also the decisions taken a month before."""
    X = pd.read_csv(os.path.join(RES, 'us_rows.csv.gz')); X = X[(X.forecaster == 'ens') & (X.rule == 'B')]; key = ['unique_id', 'season']; n, ties, far = 0, [], 0.0
    order = pd.MultiIndex.from_frame(S.index[['place', 'season']])
    for var, g, w in [('base', g, w) for g in (1, 2, 4) for w in ('median', 'recal', 'pr36', 'raw', 'pr')] + [('lag', 2, w) for w in ('median', 'recal', 'pr36')]:
        a = X[(X.variant == var) & (X.gamma == g) & (X.way == w)].set_index(key).loc[order]; ka, va = a.k.to_numpy(int), a.V.to_numpy(float); k, v = S.sales(w, g) if var == 'base' else S.lagged(w, g)
        n += len(k); same = k == ka; far = max(far, float(np.abs(v - va)[same].max()))
        for i in np.where(~same)[0]:
            t = min(k[i], ka[i]); e = UV.util(S.waiting(S.z(w, g))[i], g).mean(1)[UV.K0 == t].max(); ties.append({'way': w, 'gamma': g, 'state-season': list(map(str, order[i])), 'margin': float(abs(UV.util(S.now[i, t], g) - e))})
            assert var == 'base' and ties[-1]['margin'] < 1e-6, ties[-1]
        if var == 'base':
            S.known[w, g] = (ka, va)
    assert far < 2e-8 and len(ties) <= 2, (far, ties)
    return {'sales': n, 'ties closer than the rounding of the stored average': ties, 'largest difference in value': far}


def main():
    S = study(); assert len(S.r) == 1768 and len(S.years) == 42
    same = registered(S); J, rows = UV.analyse(S, combined=True)
    reg = json.load(open(os.path.join(RES, 'us_results.json')))['all crops']; eu = reg['robustness']
    for lab, (a, b) in (('D - M', ('recal', 'median')), ('R - D', ('pr36', 'recal')), ('R - M', ('pr36', 'median'))):
        assert abs(J['gamma']['2']['utility'][lab]['mean'] - eu[f'expected utility, gamma 2|{a} - {b}']['mean']) < 1e-6 and abs(J['gamma']['2']['money'][lab]['mean'] - eu[f'base|{a} - {b}']['mean']) < 1e-6
    assert abs(J['planned grid']['gamma 0']['mean'] - eu['gamma 0|recal - median']['mean']) < 1e-5
    E = json.load(open(os.path.join(RES, 'us_extra.json')))['shortfall']['base']['ways']; J['no safe month, percent of state-seasons'] = {w: E[w]['fallback_pct'] for w in ('median', 'recal', 'pr36')}
    i = ((S.index.group == 'wheat') & (S.index.season == 2008)).to_numpy(); J['wheat, harvest of 2008, gamma 4: money over a harvest sale'] = {'states': int(i.sum()), **{w: 100 * float(S.sales(w, 4)[1][i].mean() - 1) for w in ('median', 'recal', 'pr36', 'one number')}}
    J['registered sales compared'] = same
    rows.to_csv(os.path.join(RES, 'us_utility_sales.csv.gz'), index=False, float_format='%.8f', compression={'method': 'gzip', 'mtime': 0}); json.dump(J, open(os.path.join(RES, 'us_utility.json'), 'w'), indent=1); UV.show(J)
    print('no safe month (percent of state-seasons):', {w: round(v, 1) for w, v in J['no safe month, percent of state-seasons'].items()})
    print(f"{same['sales']:,} sales computed again: {len(same['ties closer than the rounding of the stored average'])} tie falls the other way, the others agree with the registered run (largest difference in value {same['largest difference in value']:.1e})")


if __name__ == '__main__':
    main()

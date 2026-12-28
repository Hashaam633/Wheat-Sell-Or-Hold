"""
Exploratory (added in v1.34; defined in docs/analysis_spec_v1.34.md before it was run; two reviews of v1.33 had already shown the main numbers): the gain of the probabilistic forecast split in both
orders, right and wrong sizes of the risk compared directly, and the size of today against the usual size.

Farmers, all with the same median forecast and the same risk aversion:
  M  follows the median with the whole crop, one sale              H  sells half at harvest and follows the median with the other half
  N  sells in parts by a normal distribution with the variance of the recalibrated distribution          O  knows the same as N, but sells the whole crop in one month
  Y  as N, with a size that does not follow the forecasts (mean variance of the earlier harvests)        D  sells in parts by the recalibrated distribution
  order of v1.33: H - M, N - H, D - N;   other order: O - M, N - O, D - N;   directly: O - H, N - Y, and N minus the same farmer with another size
Unit and intervals as in code/value_split.py, whose functions are used unchanged; external_us/us_orders.py uses this program for the United States.
Outputs: results/split_orders.json, results/split_orders_sales.csv
"""
import json

import numpy as np
import pandas as pd

import utility_value as UV
import value_split as VS
from paths import RESULTS

GAMMAS, WRONG, DRAWS = VS.GAMMAS, (0.25, 0.5, 0.75, 1.25, 1.5, 2, 3), 9999
PAIRS = {'half at harvest over the median': ('H', 'M'), 'then the size and the share': ('N', 'H'), 'the size, one sale, over the median': ('O', 'M'), 'then the share': ('N', 'O'), 'the size, one sale, over half at harvest': ('O', 'H'),
         'the size over the median': ('N', 'M'), 'shape': ('D', 'N'), 'size of today over the usual size': ('N', 'Y'), 'usual size over half at harvest': ('Y', 'H'), 'one sale: distribution over the size': ('D1', 'O')}


def farmers(S, g, before, extra=None):
    """Value of the whole crop for every farmer. extra: more farmers, name -> size of the risk for each pair of months (standard deviation, same shape as spread())."""
    vm = (S.lagged if before else S.sales)('median', 2)[1]; one = (S.lagged if before else S.sales)('recal', g)[1]
    V = {'M': vm, 'H': VS.HALF + (1 - VS.HALF) * vm, 'N': VS.in_parts(S, 'own size', g, before)[0], 'O': VS.in_parts(S, 'own size', g, before, lots=1)[0], 'D': VS.in_parts(S, 'recal', g, before)[0], 'D1': one, 'Y': VS.in_parts(S, ('typical size', 1), g, before)[0]}
    again = np.abs(VS.in_parts(S, 'recal', g, before, lots=1)[0] - one) > 1e-7      # one part is the one sale of the paper; a month earlier the grid of 35 x 35 pairs replaces the 100 levels
    assert not again.any() if not before else again.mean() < 0.02, (before, g, int(again.sum()))
    return V


def redraw(S, a, b, g):
    """The difference of the sure amounts and its percentile interval from samples of whole harvests, with both sure amounts computed again in every sample."""
    U, W = S.annual(UV.util(a, g)), S.annual(UV.util(b, g)); i = np.random.default_rng(UV.SEED).integers(0, len(U), (DRAWS, len(U))); d = 100 * (UV.inverse(U[i].mean(1), g) - UV.inverse(W[i].mean(1), g))
    return {'mean': float(100 * (UV.inverse(U.mean(), g) - UV.inverse(W.mean(), g))), 'ci90': [float(x) for x in np.percentile(d, (5, 95))]}


def pair(S, a, b, g, combined):
    """Sure amounts and scaled utility with their intervals, and the same without the harvest of 2008."""
    o = VS.compare(S, a, b, g, combined); U, W = S.annual(UV.util(a, g)), S.annual(UV.util(b, g)); keep = S.years != 2008
    if not keep.all():
        o['without 2008'] = VS.some(U, W, S.years, g, keep, combined)
    return o


def analyse(S, combined):
    J, rows = {'cases': len(S.r), 'harvests': len(S.years)}, []; x = np.array(GAMMAS) - np.mean(GAMMAS); x = x / (x @ x)
    for time in ('in the month of the sale', 'a month before the sale'):
        before = time != 'in the month of the sale'; o = J[time] = {'gamma': {}, 'one test over gamma 1 to 5': {}, 'change per unit of gamma': {}, 'right size minus a wrong size': {}, 'sure amounts computed again in every sample, gamma 4': {}}; A = {}
        for g in GAMMAS:
            V = A[g] = farmers(S, g, before); o['gamma'][str(g)] = {k: pair(S, V[a], V[b], g, combined) for k, (a, b) in PAIRS.items()}
            rows += [S.index[['group', 'place', 'season']].assign(before=int(before), gamma=g, farmer=n, V=V[n]) for n in ('O', 'N', 'Y')]
        for k, (a, b) in PAIRS.items():
            U = [S.annual(UV.util(A[g][a], g)) for g in GAMMAS]; W = [S.annual(UV.util(A[g][b], g)) for g in GAMMAS]; o['one test over gamma 1 to 5'][k] = UV.joint(np.column_stack([100 * (u - w) for u, w in zip(U, W)]))
            o['change per unit of gamma'][k] = UV.line(100 * np.column_stack([VS.contributions(u, g) - VS.contributions(w, g) for u, w, g in zip(U, W, GAMMAS)]) @ x, S.years, combined)
            o['sure amounts computed again in every sample, gamma 4'][k] = redraw(S, A[4][a], A[4][b], 4)
        B = {(f, g): VS.in_parts(S, ('own size', f), g, before)[0] for f in WRONG for g in ((4,) if before else GAMMAS)}
        for f in WRONG:
            q = o['right size minus a wrong size'][str(f)] = {str(g): pair(S, A[g]['N'], B[f, g], g, combined) for g in ((4,) if before else GAMMAS)}
            q['sure amounts computed again in every sample, gamma 4'] = redraw(S, A[4]['N'], B[f, 4], 4)
            if not before:
                q['one test over gamma 2 to 5'] = UV.joint(np.column_stack([100 * (S.annual(UV.util(A[g]['N'], g)) - S.annual(UV.util(B[f, g], g))) for g in GAMMAS[1:]]))
    return J, pd.concat(rows, ignore_index=True)


def text(o):
    lo, hi = o.get('wide90', o['ci90']); return f"{o['mean']:+.2f} ({lo:+.2f} to {hi:+.2f})"


def show(J):
    print(J['cases'], 'cases in', J['harvests'], 'harvests')
    for time in ('in the month of the sale', 'a month before the sale'):
        o = J[time]; print(time)
        for k in PAIRS:
            print(f'  {k}: ' + ' | '.join(f"{g} {text(q[k]['sure'])}" for g, q in o['gamma'].items())); q = o['gamma']['4'][k]; t = o['one test over gamma 1 to 5'][k]
            print(f"      gamma 4: utility {text(q['utility'])}; without 2008 {text(q['without 2008']) if 'without 2008' in q else 'no such harvest'}; without one harvest {q['sure']['without one harvest'][0]:+.2f} to {q['sure']['without one harvest'][1]:+.2f}; computed again {text(o['sure amounts computed again in every sample, gamma 4'][k])}"
                  f"; one test p {t['p, average']:.3f}, {t['p, largest']:.3f}; per unit of gamma {text(o['change per unit of gamma'][k])}")
        for f, q in o['right size minus a wrong size'].items():
            t = q.get('one test over gamma 2 to 5'); w = q['4'].get('without 2008')
            print(f'  right size minus {f} times: ' + ' | '.join(f"{g} {text(q[g]['sure'])}" for g in '12345' if g in q) + f"; gamma 4 utility {text(q['4']['utility'])}, without 2008 {text(w) if w else '-'}" + (f"; one test p {t['p, average']:.3f}, {t['p, largest']:.3f}" if t else ''))


def main():
    """Pakistan."""
    S, _ = UV.pakistan(); J, rows = analyse(S, combined=False)
    rows.to_csv(RESULTS + 'split_orders_sales.csv', index=False, float_format='%.8f'); json.dump(J, open(RESULTS + 'split_orders.json', 'w'), indent=1); show(J)


if __name__ == '__main__':
    main()

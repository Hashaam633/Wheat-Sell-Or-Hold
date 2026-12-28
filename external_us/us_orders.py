"""
Exploratory (added in v1.34; defined in docs/analysis_spec_v1.34.md before it was run; two reviews of v1.33 had already shown the main numbers): the gain of the probabilistic forecast in the U.S.
test split in both orders, right and wrong sizes of the risk compared directly, and the size of today against the usual size. Not one of the 21 registered files; the registered test is not run again.
The functions are in code/split_orders.py; the 1,768 cases come from the stored average of the seven models, as in us_split.py.
Two more farmers for the usual size, as a review defined them, for each state and waiting time: X with the mean variance of the forecasts issued from January 1981 to December 1983, and W with the mean
variance of the forecasts issued in the same calendar month of all earlier years since 1981.
Outputs: results/us_orders.json, results/us_orders_sales.csv.gz
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import check_us as CU  # noqa: E402
import split_orders as SO  # noqa: E402
import us_utility as UU  # noqa: E402
import utility_value as UV  # noqa: E402
import value_split as VS  # noqa: E402
from us_config import CROPS  # noqa: E402


def usual(S):
    """Standard deviations of X and W for every case and pair of months (month of the decision, month of a later sale)."""
    out = {n: np.empty((len(S.r), len(UV.PAIR), 1)) for n in 'XW'}
    for name in CROPS:
        C = CU.Crop(name); var = {}
        for (u, o, h), q in C.Q.items():
            var.setdefault((u, h), {})[o] = float(VS.spread((q[9] + C.factor[(u, o, h)] * (q - q[9]))[None])[0, 0]) ** 2
        for i in np.where(S.index.group == name)[0]:
            u, t = S.index.place[i], int(S.index['first'][i])
            for j, (k, m) in enumerate(UV.PAIR):
                v = var[(u, m - k)]; o = t + k; out['X'][i, j, 0] = np.mean([x for a, x in v.items() if 12 * 1981 <= a < 12 * 1984]); out['W'][i, j, 0] = np.mean([v[a] for a in range(o - 12, 12 * 1981 - 1, -12) if a in v])
    return {n: np.sqrt(v) for n, v in out.items()}


def with_size(S, sd, g):
    """Farmer N with given standard deviations: the program of N, whose size is replaced for the time of the call."""
    old = VS.z_same; VS.z_same = lambda T, way: T.q['raw'][:, :, 9:10] + sd * VS.LEVEL
    try:
        return VS.in_parts(S, 'own size', g)[0]
    finally:
        VS.z_same = old


def main():
    S = UU.study(); assert len(S.r) == 1768 and len(S.years) == 42; UU.registered(S); J, rows = SO.analyse(S, combined=True); sd = usual(S); o = J['the usual size as a review defined it, in the month of the sale'] = {}
    assert np.abs(with_size(S, VS.spread(S.q['recal']), 4) - VS.in_parts(S, 'own size', 4)[0]).max() < 1e-12
    for g in VS.GAMMAS:
        V = SO.farmers(S, g, False); V |= {n: with_size(S, sd[n], g) for n in 'XW'}
        o[str(g)] = {f'{a} - {b}': SO.pair(S, V[a], V[b], g, True) for a, b in (('X', 'H'), ('N', 'X'), ('W', 'H'), ('N', 'W'))}
        if g == 4:
            J['sure amounts over a sale at harvest, gamma 4'] = {n: float(100 * (UV.inverse(S.annual(UV.util(v, 4)).mean(), 4) - 1)) for n, v in V.items()}
            J['computed again in every sample, gamma 4'] = {f'{a} - {b}': SO.redraw(S, V[a], V[b], 4) for a, b in (('X', 'H'), ('N', 'X'), ('W', 'H'), ('N', 'W'))}
    rows.to_csv(os.path.join(RES, 'us_orders_sales.csv.gz'), index=False, float_format='%.8f', compression={'method': 'gzip', 'mtime': 0}); json.dump(J, open(os.path.join(RES, 'us_orders.json'), 'w'), indent=1); SO.show(J)
    for g, q in o.items():
        print(f'  usual size of the review, gamma {g}: ' + ' | '.join(f"{k} {SO.text(v['sure'])}, without 2008 {SO.text(v['without 2008'])}" for k, v in q.items()))
    print('  computed again:', {k: SO.text(v) for k, v in J['computed again in every sample, gamma 4'].items()}); print('  over a sale at harvest:', {k: round(v, 4) for k, v in J['sure amounts over a sale at harvest, gamma 4'].items()})


if __name__ == '__main__':
    main()

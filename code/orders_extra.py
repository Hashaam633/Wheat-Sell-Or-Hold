"""
Described only (added in v1.34; docs/analysis_spec_v1.34.md): the farmers who know the size of the risk against a sale at harvest, their average revenue and its swing between harvests, and the size from
the forecast against the size from past errors, compared directly. Everything comes from the stored sales; nothing is decided again. And how lopsided the recalibrated distributions are that the farmers use.
  O  size of the risk known, one sale    N  the same, sales in parts    Y  usual size, sales in parts    Z  size of the past errors, sales in parts    M  the median's advice    H  half at harvest
Inputs: results/split_orders_sales.csv, results/value_split_sales.csv, external_us/results/us_orders_sales.csv.gz, external_us/results/us_split_sales.csv.gz, and the forecasts of the main comparisons
Output: results/orders_extra.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import utility_value as UV
import value_split as VS
from paths import RESULTS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'external_us'))
import us_utility as UU  # noqa: E402

US = RESULTS + '../external_us/results/'
FILES = {'Pakistan': (RESULTS + 'split_orders_sales.csv', RESULTS + 'value_split_sales.csv', False), 'United States': (US + 'us_orders_sales.csv.gz', US + 'us_split_sales.csv.gz', True)}


def lopsided(S):
    """The recalibrated distributions of all pairs of months: the upper half of the 90 percent interval minus the lower half, in relation to its width (0: symmetric; 1: all of it above the median), and the mean
    minus the median in relation to the standard deviation. Every case counts with its weight in the main comparisons."""
    q = S.q['recal']; w = np.repeat(S.w[:, None], q.shape[1], axis=1).ravel(); z = q @ UV.HUNDRED.T; sd = VS.spread(q)[:, :, 0]; out = {}
    for name, x in (('upper minus lower half of the interval, divided by its width', (q[:, :, 18] + q[:, :, 0] - 2 * q[:, :, 9]) / (q[:, :, 18] - q[:, :, 0])), ('mean minus median, divided by the standard deviation', (z.mean(2) - q[:, :, 9]) / sd)):
        x = x.ravel(); i = np.argsort(x); c = np.cumsum(w[i]) / w.sum(); out[name] = {'median': float(x[i][np.searchsorted(c, 0.5)]), 'tenth and ninetieth percentile': [float(x[i][np.searchsorted(c, p)]) for p in (0.1, 0.9)], 'share within 0.1 of zero, percent': float(100 * w[np.abs(x) <= 0.1].sum() / w.sum())}
    return out


def main():
    J = {'how lopsided the recalibrated distributions are': {}}; text = lambda z: (lambda e: f"{z['mean']:+.2f} ({e[0]:+.2f} to {e[1]:+.2f})")(z.get('wide90', z['ci90']))
    for land, (a, b, combined) in FILES.items():
        S = UU.study() if combined else UV.pakistan()[0]; J['how lopsided the recalibrated distributions are'][land] = lopsided(S); new, old = pd.read_csv(a), pd.read_csv(b); key = ['season', 'group', 'place']; at = pd.MultiIndex.from_frame(S.index[key]); J[land] = {}
        pick = lambda T, **k: T[np.logical_and.reduce([T[n] == v for n, v in k.items()])].set_index(key).V.reindex(at).to_numpy(); print(land, json.dumps(J['how lopsided the recalibrated distributions are'][land]))
        for before, time in ((0, 'in the month of the sale'), (1, 'a month before the sale')):
            o = J[land][time] = {}
            for g in VS.GAMMAS:
                V = {'M': pick(old, before=before, way='median')}; V['H'] = VS.HALF + (1 - VS.HALF) * V['M']; V |= {n: pick(new, before=before, gamma=g, farmer=n) for n in 'OYN'}; V['Z'] = pick(old, before=before, gamma=g, way='size'); assert all(np.isfinite(v).all() for v in V.values()); one = np.ones(len(S.r))
                q = o[str(g)] = {'over a sale at harvest': {k: VS.compare(S, V[k], one, g, combined)['sure'] for k in 'OYN'}, 'the size of the forecast over the size of past errors, sales in parts': VS.compare(S, V['N'], V['Z'], g, combined)['sure'], 'the size, one sale, over the size of past errors in parts': VS.compare(S, V['O'], V['Z'], g, combined)['sure']}
                if g == 4:
                    q['average revenue and its swing'] = VS.swing(S, V, combined)
                print(f'  {time}, gamma {g}: over a sale at harvest', {k: text(v) for k, v in q['over a sale at harvest'].items()}, '| N - Z', text(q['the size of the forecast over the size of past errors, sales in parts']))
            for k, v in o['4']['average revenue and its swing'].items():
                print('     ', k, {x: round(y, 3) if isinstance(y, float) else y for x, y in v.items() if x != 'minus the median'}, 'minus the median', text(v['minus the median']) if k != 'M' else '')
    json.dump(J, open(RESULTS + 'orders_extra.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

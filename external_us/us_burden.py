"""
Exploratory (added in v1.28 after the result of the test was known; defined in docs/analysis_spec_v1.28.md, part 9, before it was run): for whom
is the distribution's advice under the safety-first rule better than the median's, if it makes shortfalls rarer but not smaller on
average? Not one of the 21 registered files.

Loss of a sale = distance below the reference price in points of the harvest price (zero for a sale at or above it) + b each time the sale falls
below. b is a burden that comes with every shortfall, whatever its size; the paper does not know it. b = 0, 5, 10, 15, 20 points, fixed before the run.
Both parts come from the stored sales of the safety-first rule (1,762 state-seasons with a reference price), with the rule's own and with the
shared fallback. Averages as in the test (states of a crop, crops, harvests); 90 percent intervals from sign flips of whole harvests. The b at which the two
losses are equal comes from the point estimates and has no interval. Neither rule minimizes this loss.
Input: results/us_rows.csv.gz        Output: results/us_burden.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import paired_tests as PT  # noqa: E402

CASE, BURDENS = ['crop', 'unique_id', 'season'], (0, 5, 10, 15, 20)


def yearly(s):
    return s.groupby(level=['season', 'crop']).mean().unstack('crop').mean(axis=1)


def main():
    X = pd.read_csv(os.path.join(RES, 'us_rows.csv.gz')); X = X[(X.forecaster == 'ens') & (X.rule == 'SF') & X.way.isin(['median', 'recal', 'pr36'])]; J = {}
    for var, lab in (('base', 'own fallback'), ('common fallback', 'shared fallback')):
        S = X[X.variant == var]; V, B = [S.pivot(index=CASE, columns='way', values=c) for c in ('V', 'b')]; assert len(V) == 1762 and B.notna().all().all()
        below = (V < B - 1e-12).astype(float); depth = 100 * (B - V).clip(lower=0) * below; J[lab] = {}
        for name, a in (('D - M', 'recal'), ('R - M', 'pr36')):
            f, z = yearly(below[a] - below['median']), yearly(depth[a] - depth['median']); o = {'share below, percentage points': 100 * float(f.mean()), 'average distance, points': float(z.mean()), 'loss': {}}
            for b in BURDENS:
                y = z + b * f; o['loss'][str(b)] = {'mean': float(y.mean()), 'ci90': list(PT.ci(y.to_numpy())), 'harvests with a lower loss': int((y < -1e-9).sum()), 'harvests with a higher loss': int((y > 1e-9).sum())}
            o['equal at'] = float(-z.mean() / f.mean()) if z.mean() > 0 > f.mean() else None; J[lab][name] = o
    json.dump(J, open(os.path.join(RES, 'us_burden.json'), 'w'), indent=1)
    for lab, q in J.items():
        for name, o in q.items():
            print(f"{lab}, {name}: share {o['share below, percentage points']:+.2f}, distance {o['average distance, points']:+.2f}, equal at b = {o['equal at'] and round(o['equal at'], 1)};", {b: (round(v['mean'], 2), [round(x, 2) for x in v['ci90']]) for b, v in o['loss'].items()})


if __name__ == '__main__':
    main()

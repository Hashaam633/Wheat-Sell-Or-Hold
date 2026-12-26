"""
Exploratory (added in v1.28 after the result of the test was known; defined in docs/analysis_spec_v1.28.md, part 5, before it was run): do the
two ways of giving advice agree in the U.S. test, or do their gains and losses cancel? Not one of the 21 registered files; the registered
test, its margin and its reading are not touched.

d is the difference between the values of one sale, in points of the harvest price, for the 1,768 state-seasons of the monthly rule at
gamma 2. Averages as in the test: the states of a crop, then the three crops, then the 42 harvests. The absolute value is taken after each
step instead of before; what a step takes away has canceled between states, between crops or between harvests (code/gross_net.py). The
second order averages the harvests of a crop before the crops, because the split depends on the order; the net difference does not.
Input: results/us_rows.csv.gz        Output: results/us_gross_net.json
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from gross_net import decompose  # noqa: E402

CASE = ['unique_id', 'crop', 'season']
PAIRS = {'R - D': ('pr36', 'recal'), 'D - M': ('recal', 'median')}
ORDERS = {'states, crops, harvests': ['unique_id', 'crop', 'season'], 'states, harvests, crops': ['unique_id', 'season', 'crop']}


def main():
    X = pd.read_csv(os.path.join(RES, 'us_rows.csv.gz')); B = X[(X.forecaster == 'ens') & (X.rule == 'B') & (X.variant == 'base') & (X.gamma == 2)]
    V, K = [B.pivot(index=CASE, columns='way', values=c) for c in ('V', 'k')]; assert len(V) == 1768
    R = json.load(open(os.path.join(RES, 'us_results.json')))['all crops']; net = {'R - D': R['primary']['mean'], 'D - M': R['secondary']['S1']['mean']}; J = {'margin': 1.0, 'comparisons': {}, 'by crop': {}}
    for name, (a, b) in PAIRS.items():
        d, ch = 100 * (V[a] - V[b]), K[a] != K[b]
        J['comparisons'][name] = {lab: decompose(d, ch, o) for lab, o in ORDERS.items()}; x, y = J['comparisons'][name].values()
        assert abs(x['net'] - net[name]) < 1e-6 and abs(x['net'] - y['net']) < 1e-9 and abs(x['gross'] - y['gross']) < 1e-9
        J['by crop'][name] = {}
        for c in ('wheat', 'corn', 'soybeans'):
            i = d.index.get_level_values('crop') == c; J['by crop'][name][c] = decompose(d[i].droplevel('crop'), ch[i].droplevel('crop'), ['unique_id', 'season'])
    json.dump(J, open(os.path.join(RES, 'us_gross_net.json'), 'w'), indent=1)
    for name, q in J['comparisons'].items():
        for lab, o in q.items():
            print(f"{name} [{lab}] changed {o['changed']}/{o['sales']}, weighted {o['weighted_share_changed_pct']:.1f}%; if changed {o['gross_when_changed']:.2f} (plain {o['plain_mean_when_changed']:.2f}); gross {o['gross']:.3f}, net {o['net']:+.3f}; "
                  f"gains {o['gains']:+.3f}, losses {o['losses']:+.3f}; stages {[round(v, 3) for v in o['stages']]}; shares {({k: round(v, 1) for k, v in o['share_pct'].items()})}")
        for c, o in J['by crop'][name].items():
            print(f"   {c:9s} changed {o['changed']}/{o['sales']}; gross {o['gross']:.2f}, net {o['net']:+.2f}, shares {({k: round(v, 1) for k, v in o['share_pct'].items()})}")


if __name__ == '__main__':
    main()

"""
Bridge between the two settings: the comparison of Table 4 in Pakistan with the ensemble of the U.S. test, that is, with the seven
price-only models instead of the paper's eleven (without ECM, DeepAR, TFT and M5). Existing Pakistani data and forecasts only; run
before the registration. Output: external_us/results/bridge_pakistan.json
"""
import json
import os

import numpy as np

from us_config import HERE, MARGIN, MODELS
import decisions_v3 as DV
import paired_tests as PT
import rebuild_ways as RW
import score_benchmark as SB

KEY = ['unique_id', 'season']


def diff(X, a, b, stat):
    f = (lambda v: 100 * v.mean()) if stat == 'mean' else (lambda v: 100 * DV.u_inv(DV.u(v.to_numpy(float), 2).mean(), 2))
    x = X[X.way == a].groupby('season').V_B.apply(f) - X[X.way == b].groupby('season').V_B.apply(f)
    return x.where(x.abs() > 1e-6, 0.0)


def main():
    F = SB.load(); _, price, pol = DV.load(); J = {}
    for lab, models in (('eleven models (paper)', list(SB.TRAINED)), ('seven price-only models', MODELS)):
        SB.TRAINED = models; X = RW.sales(RW.quantiles(F), price, pol)
        if len(models) == 11:
            RW.check(X)
        k = X.pivot(index=KEY, columns='way', values='k_B'); r = {'below_cost': {w: int((d.V_SF < d.b - 1e-12).sum()) for w, d in X.groupby('way')}}
        for a, b in (('pr36', 'recal'), ('recal', 'median'), ('pr36', 'median'), ('pr36', 'pr')):
            r[f'{a} - {b}'] = {'same_month': int((k[a] == k[b]).sum())}
            for st in ('mean', 'ce'):
                x = diff(X, a, b, st); d = PT.describe(x.to_numpy(), list(x.index), MARGIN); r[f'{a} - {b}'][st] = {q: d[q] for q in ('mean', 'sd', 'ci90', 'p_greater', 'positive', 'negative', 'zero', 'by_season')}
        J[lab] = r
        print(lab, r['below_cost'])
        for c, v in r.items():
            if c != 'below_cost':
                print(f"  {c}: same month {v['same_month']} of 60; mean {v['mean']['mean']:+.2f} ({v['mean']['ci90'][0]:+.2f} to {v['mean']['ci90'][1]:+.2f}), season sd {v['mean']['sd']:.2f}; CE {v['ce']['mean']:+.2f}")
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True); json.dump(J, open(os.path.join(HERE, 'results', 'bridge_pakistan.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

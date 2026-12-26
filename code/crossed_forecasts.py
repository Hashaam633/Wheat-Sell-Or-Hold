"""
Exploratory (added in v1.28; defined in docs/analysis_spec_v1.28.md, part 6, before it was run): is it the median or the description of risk
around it that makes the recent errors and the distribution sell in different months?

The paper's eleven models and the seven model families of the U.S. test (here with their Pakistani inputs) differ in both. Here the median of one ensemble is combined with
the risk around the median of the other: the recalibrated quantiles and the median plus recent errors, each moved by the difference between
the two medians (log price ratios), for every market, origin and waiting time. The advice of the median alone needs the median only. Each
ensemble keeps its own recalibration and its own past errors, rebuilt from what was known at every date. Rule B, gamma 2, 60 market-seasons.
Four combinations; the two unmixed ones must reproduce the stored sales. The mixed forecasts are constructed: nobody issued them.
The program looks at the sales of Lahore and Multan in 2025 because these two carry most of the lead of the recent errors, so they were chosen
by their outcome. Intervals and tests are not reported.
Outputs: results/crossed_forecasts.json, results/crossed_forecasts_rows.csv
"""
import itertools
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import deep_refits as DR
import model_sets as MS
import rebuild_ways as RW
import score_benchmark as SB
from decision_accounting import MONTH, city
from paths import RESULTS

KEY, ROW = ['season', 'unique_id'], ['unique_id', 'o', 'h']
SETS = {'eleven': MS.ELEVEN, 'seven': list(MS.SEVEN)}


def move(risk, center):
    """The risk description of one ensemble, moved so that its median is that of the other."""
    assert risk[ROW].equals(center[ROW]) and not risk.duplicated(ROW).any()
    out = risk.copy(); out[DV.QC] = out[DV.QC].add(center['q0.50'] - risk['q0.50'], axis=0)
    assert np.allclose(out['q0.50'], center['q0.50'], atol=1e-9) and np.diff(out[DV.QC].to_numpy(float), axis=1).min() > -1e-7
    return out


def main():
    F, price, pol, _, _ = DR.stored(); Q = {}
    for n, models in SETS.items():
        SB.TRAINED = list(models)
        try:
            Q[n] = RW.quantiles(F)
        finally:
            SB.TRAINED = MS.ELEVEN
    old = json.load(open(RESULTS + 'model_sets.json'))['contrasts']; J = {'combinations': {}, 'sales of 2025': {}}; T = []
    for c, s in itertools.product(SETS, repeat=2):
        raw = Q[c]['raw']; X = RW.sales({'raw': raw, 'recal': move(Q[s]['recal'], raw), 'pr36': move(Q[s]['pr36'], raw)}, price, pol)
        X = X[X.way.isin(['median', 'recal', 'pr36'])]; V, K = [X.pivot(index=KEY, columns='way', values=v) for v in ('V_B', 'k_B')]; assert len(V) == 60
        name = f'median of {c}, risk of {s}'; J['combinations'][name] = {}
        for lab, a, b in (('R - D', 'pr36', 'recal'), ('D - M', 'recal', 'median')):
            y = MS.annual(V, a, b)
            if c == s:
                assert all(abs(y[int(k)] - v) < 2e-6 for k, v in old[c][lab]['by_season'].items()), (c, lab)
            J['combinations'][name][lab] = {'mean': float(y.mean()), 'without 2025': float(y.drop(2025).mean()), '2025': float(y[2025]), 'sales that differ': int((K[a] != K[b]).sum()), 'by_season': {str(k): float(v) for k, v in y.items()}}
        for m in ('wfp_wheat_Lahore', 'wfp_wheat_Multan'):
            J['sales of 2025'].setdefault(city(m), {})[name] = {**{w: MONTH[int(K.loc[(2025, m), v])] for w, v in (('M', 'median'), ('D', 'recal'), ('R', 'pr36'))}, 'R - D': float(100 * (V.loc[(2025, m), 'pr36'] - V.loc[(2025, m), 'recal']))}
        T.append(X.assign(median=c, risk=s, market=X.unique_id.map(city), month=X.k_B.astype(int), value=X.V_B)[['median', 'risk', 'way', 'season', 'market', 'month', 'value']])
    pd.concat(T).to_csv(RESULTS + 'crossed_forecasts_rows.csv', index=False, float_format='%.8f'); json.dump(J, open(RESULTS + 'crossed_forecasts.json', 'w'), indent=1)
    for n, o in J['combinations'].items():
        print(f'{n:34s}', {k: (round(v['mean'], 2), round(v['without 2025'], 2), round(v['2025'], 2), v['sales that differ']) for k, v in o.items()})
    for m, o in J['sales of 2025'].items():
        print(m, {n: (v['M'], v['D'], v['R'], round(v['R - D'], 2)) for n, v in o.items()})


if __name__ == '__main__':
    main()

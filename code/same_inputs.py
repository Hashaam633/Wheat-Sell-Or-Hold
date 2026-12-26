"""
Exploratory (added in v1.29; defined in docs/analysis_spec_v1.29.md, part 2, before it was run): what changes in Pakistan if the two tree
models see only what they see in the U.S. test?

In the U.S. test LightGBM and the quantile forest use the calendar month, the log price changes over 1, 3, 6 and 12 months and the lead. In
Pakistan they also use the gap to the world price, the policy rate and the type of market (benchmark_local.py, FEAT). Here they are fitted
again on the Pakistani data with the inputs of the U.S. test. Same yearly refits, settings, seed and quantile levels.
  A  trained on all 17 series of the paper's panel: only the inputs change (the main reading)
  B  trained on the five wheat markets only: inputs and panel as in the U.S. test
The two refitted models replace the stored ones in the paper's eleven models, in the seven families of the U.S. test and in the nine models
without ECM and M5. Everything after the forecasts is unchanged: ensemble, recalibration, past errors, rule B, gamma 2, 60 market-seasons.
M = the median treated as certain, D = the recalibrated distribution, R = the median plus the errors of the last 36 months.
Output: results/same_inputs_forecasts.csv.gz, results/same_inputs.json, results/same_inputs_sales.csv
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import benchmark_local as BL
import crossed_forecasts as CF
import decisions_v3 as DV
import deep_refits as DR
import model_sets as MS
import rebuild_ways as RW
import score_benchmark as SB
from decision_accounting import MONTH, city
from paths import RESULTS

KEY = ['season', 'unique_id']
M, D, R = MS.M, MS.D, MS.R
TREES, PRICES = ['lgbm', 'qrf'], ['month', 'd1', 'd3', 'd6', 'd12']
OUT = RESULTS + 'same_inputs_forecasts.csv.gz'
SETS = {'eleven': MS.ELEVEN, 'seven': list(MS.SEVEN), 'nine': [m for m in MS.ELEVEN if m not in ('ecm', 'm5')]}


def refit():
    """The two tree models of benchmark_local.py with the inputs of the U.S. test, on the two training panels."""
    assert BL.FEAT[:5] == PRICES
    full, series, T = BL.features, BL.SERIES, []
    BL.features = lambda u, o: full(u, o)[:5]
    try:
        for panel, use in (('A', series), ('B', list(DV.PRIMARY))):
            BL.SERIES = use; t0 = time.time()
            d = pd.DataFrame(BL.run_global(), columns=['model', 'unique_id', 'origin', 'h'] + [f'q{q:.2f}' for q in BL.QL])
            T.append(d[d.unique_id.isin(DV.PRIMARY)].assign(panel=panel)); print(f'panel {panel}: {len(use)} series, {time.time() - t0:.0f}s', flush=True)
    finally:
        BL.features, BL.SERIES = full, series
    T = pd.concat(T, ignore_index=True)[['panel', 'model', 'unique_id', 'origin', 'h'] + [f'q{q:.2f}' for q in BL.QL]]
    T.to_csv(OUT, index=False, compression='gzip', float_format='%.3f')


def ways(F, models):
    SB.TRAINED = list(models)
    try:
        return RW.quantiles(F)
    finally:
        SB.TRAINED = MS.ELEVEN


def gross(V, a, b):
    """Mean absolute difference, harvests weighted equally, in points of the May price."""
    x = 100 * (V[a] - V[b])
    return float(x.where(x.abs() > 1e-6, 0.0).abs().groupby(level=0).mean().mean())


def main():
    if '--stored' not in sys.argv:
        refit()
    F, price, pol, _, rows = DR.stored(); N = pd.read_csv(OUT)
    G = {'stored': F} | {p: DR.replace(F, DR.as_log_ratios(N[N.panel == p].drop(columns='panel'), price)) for p in ('A', 'B')}
    J = {'inputs': {'Pakistan, stored': BL.FEAT + ['lead'], 'United States and here': PRICES + ['lead']}, 'sets': SETS, 'contrasts': {}, 'sales that move': {}, 'sales of 2025': {}, 'scores': {}}
    old = json.load(open(RESULTS + 'model_sets.json'))['contrasts']; S, T = {}, []
    for n, models in SETS.items():
        J['contrasts'][n], J['sales that move'][n], J['scores'][n] = {}, {}, {}
        for p, f in G.items():
            _, V, K, score = MS.sales(f, price, pol, rows, models); S[n, p] = V, K; o = J['contrasts'][n][p] = {}
            for c, (a, b) in MS.CONTRASTS.items():
                x = (100 * (V[a] - V[b])).pipe(lambda z: z.where(z.abs() > 1e-6, 0.0)); y = MS.annual(V, a, b)
                o[c] = {**MS.short(y), 'sales that differ': int((K[a] != K[b]).sum()), 'better': int((x > 0).sum()), 'worse': int((x < 0).sum()), 'gross': gross(V, a, b), 'without 2025': float(y.drop(2025).mean())}
                if p == 'stored':
                    k = {'nine': 'without the world-price models'}.get(n, n)
                    assert k not in old or all(abs(old[k][c]['by_season'][str(s)] - v) < 1e-6 for s, v in o[c]['by_season'].items()), (n, c)
            J['scores'][n][p] = score
            T.append(pd.concat([V.add_prefix('V_'), K.add_prefix('k_')], axis=1).reset_index().assign(ensemble=n, trees=p))
        for p in ('A', 'B'):
            V0, K0 = S[n, 'stored']; _, K1 = S[n, p]; d0, d1 = K0[R] != K0[D], K1[R] != K1[D]
            J['sales that move'][n][p] = {**{w: int((K0[w] != K1[w]).sum()) for w in (M, D, R)}, 'R and D differ in both': int((d0 & d1).sum()), 'only with the stored trees': int((d0 & ~d1).sum()), 'only with the refitted trees': int((~d0 & d1).sum())}
    # the crossed forecasts of Table S31 with a third source, the seven with refitted trees
    Q = {'eleven': ways(F, SETS['eleven']), 'seven': ways(F, SETS['seven'])} | {f'seven {p}': ways(G[p], SETS['seven']) for p in ('A', 'B')}
    for c in Q:
        for s in Q:
            raw = Q[c]['raw']; X = RW.sales({'raw': raw, 'recal': CF.move(Q[s]['recal'], raw), 'pr36': CF.move(Q[s]['pr36'], raw)}, price, pol)
            V, K = [X[X.way.isin([M, D, R])].pivot(index=KEY, columns='way', values=v) for v in ('V_B', 'k_B')]
            for m in ('wfp_wheat_Lahore', 'wfp_wheat_Multan'):
                J['sales of 2025'].setdefault(city(m), {})[f'median of {c}, risk of {s}'] = {**{n: MONTH[int(K.loc[(2025, m), w])] for n, w in (('M', M), ('D', D), ('R', R))}, 'R - D': float(100 * (V.loc[(2025, m), R] - V.loc[(2025, m), D]))}
    T = pd.concat(T, ignore_index=True); T.insert(0, 'market', T.unique_id.map(city)); T.drop(columns='unique_id')[['ensemble', 'trees', 'season', 'market'] + [f'{v}_{w}' for w in (M, D, R) for v in ('k', 'V')]].to_csv(RESULTS + 'same_inputs_sales.csv', index=False, float_format='%.8f')
    json.dump(J, open(RESULTS + 'same_inputs.json', 'w'), indent=1)
    for n in SETS:
        for p in G:
            print(f'{n:7s}{p:8s}', {c: (round(v['mean'], 2), [round(z, 2) for z in v['ci90']], 'gross', round(v['gross'], 2), 'differ', v['sales that differ'], v['better'], v['worse'], 'w/o 2025', round(v['without 2025'], 2)) for c, v in J['contrasts'][n][p].items()})
        print('   moved', J['sales that move'][n])
    for m, o in J['sales of 2025'].items():
        print(m, {k: (v['M'], v['D'], v['R'], round(v['R - D'], 2)) for k, v in o.items()})
    print({n: {p: {w: round(v, 4) for w, v in s.items()} for p, s in o.items()} for n, o in J['scores'].items()})


if __name__ == '__main__':
    main()

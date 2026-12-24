"""
Exploratory (added in v1.24; defined in docs/analysis_spec_v1.24.md, part 4, before it was run): does the corrected wholesale row of
2024-25 matter for the two neural networks? unit_check.py answers this for LightGBM and the forest.

Only the yearly refit of April 2025 sees the row and issues forecasts for the 60 sales. It is made with the program of the co-authors'
runs (gpu/retrain_deep_models.py, version 'paper') from five random starts, once with the training data as used and once without the row
(the official wholesale series then end in June 2024).

  python code/unit_check_networks.py --train    trains the networks (needs gpu/requirements.txt; about 30 minutes on two processor cores)
                                                and writes results/network_row_refits.csv.gz, which is stored in the repository
  python code/unit_check_networks.py            the evaluation, part of run_all.sh

Evaluation: the refits replace the stored forecasts of DeepAR and the transformer from April 2025 on; in the runs without the row LightGBM
and the forest are replaced by their own refits without it. Ensemble, recalibration, past errors and the 60 sales are rebuilt.
Outputs: results/unit_check_networks.json, results/unit_check_networks_sales.csv (the 60 sales of every run)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, '..', 'results', 'network_row_refits.csv.gz')
CASES = ['as used', 'without the row']
ROW_START, CUT = '2024-07-01', '2025-04-01'


def train():
    sys.path.insert(0, os.path.join(HERE, '..', 'gpu'))
    import time

    import pandas as pd
    import retrain_deep_models as GP
    df = GP.load_panel(); GP.load_libraries(); out = []
    without = df[~(df.unique_id.str.startswith('pbs_whsl') & (df.ds >= ROW_START))]
    print('prices of the row left out:', len(df) - len(without), flush=True)
    for seed in GP.SEEDS:
        for case, d in zip(CASES, (df, without)):
            t = time.time(); D = GP.refit(d, 'paper', seed, pd.Timestamp(CUT)); D = D[D.unique_id.isin(GP.PRIMARY)]
            out.append(D.assign(case=case, seed=seed)); print(f'seed {seed}, {case}: {time.time() - t:.0f} s, {len(D)} forecasts', flush=True)
            pd.concat(out).to_csv(FILE + '.part', index=False, compression='gzip', float_format='%.3f')
    os.replace(FILE + '.part', FILE)


def evaluate():
    import numpy as np
    import pandas as pd

    import benchmark_local as BL
    import decisions_v3 as DV
    import deep_refits as DR
    KEY, QC = DR.KEY, DR.QC
    F, price, pol, W, _ = DR.stored(); N = pd.read_csv(FILE); cut = pd.Period(CUT[:7], 'M')

    # ---- LightGBM and the forest without the row, as in unit_check.py
    keep = {u: s.copy() for u, s in BL.LOGP.items()}; BL.cutoffs = lambda: [cut]
    for u in [u for u in BL.SERIES if u.startswith('pbs_whsl')]:
        BL.LOGP[u] = keep[u][keep[u].index < pd.Period(ROW_START[:7], 'M')]
    trees = pd.DataFrame(BL.run_global(), columns=['model', 'unique_id', 'origin', 'h'] + QC)
    for u in keep:
        BL.LOGP[u] = keep[u]
    trees[QC] = trees[QC].round(3)

    def run(new):
        """The 60 sales when the forecasts of April 2025 to March 2026 in `new` replace the stored ones."""
        L = DR.as_log_ratios(new, price); m = F.model.isin(L.model.unique()) & (F.o >= cut) & (F.o < cut + 12)
        G = pd.concat([F[~m], DR.replace(F[m], L)], ignore_index=True); assert len(G) == len(F)
        return DR.sales(G, price, pol)

    base = DR.sales(F, price, pol); k = lambda X, w: X[X.way == w].set_index(KEY).k_B.sort_index()
    assert all((k(base, w) == W[W.way == w].set_index(KEY).k_B.sort_index()).all() for w in DR.WAYS)
    X = {(c, s): run(d[['model', 'unique_id', 'origin', 'h'] + QC] if c == 'as used' else pd.concat([d[['model', 'unique_id', 'origin', 'h'] + QC], trees[trees.unique_id.isin(DV.PRIMARY)]], ignore_index=True)) for (c, s), d in N.groupby(['case', 'seed'])}
    pd.concat([x[x.way.isin(['median', 'recal', 'pr36'])][['way'] + KEY + ['k_B', 'V_B']].assign(case=c, seed=s) for (c, s), x in X.items()]).to_csv(os.path.join(HERE, '..', 'results', 'unit_check_networks_sales.csv'), index=False, float_format='%.8f')
    seeds = sorted(N.seed.unique()); ways = ['median', 'recal', 'pr36']; diff = lambda A, B: {w: int((k(A, w) != k(B, w)).sum()) for w in ways}
    names = lambda A, B: [dict(way=w, market=u.split('_')[-1], season=int(s), first=int(k(A, w)[(u, s)]), second=int(k(B, w)[(u, s)])) for w in ways for u, s in k(A, w).index[(k(A, w) != k(B, w)).to_numpy()]]
    P = N.pivot_table(index=['model', 'seed', 'unique_id', 'origin', 'h'], columns='case', values='q0.50'); G = N.set_index(['case', 'model', 'seed', 'unique_id', 'origin', 'h'])[QC]
    J = {'forecasts per run': int(len(N) / len(X)), 'runs': {}, 'row left out against data as used, same seed': {}, 'different seeds, data as used': {}, 'data as used against the stored forecasts': {}}
    for (c, s), x in X.items():
        J['runs'][f'{c}|seed {s}'] = {'H1': DR.pair(x, 'recal', 'median', 'mean'), 'recent errors - distribution': DR.pair(x, 'pr36', 'recal', 'mean')}
    for s in seeds:
        a, b = X[('as used', s)], X[('without the row', s)]
        J['row left out against data as used, same seed'][f'seed {s}'] = {'changed sale months': diff(a, b), 'which': names(a, b)}
        J['data as used against the stored forecasts'][f'seed {s}'] = diff(base, a)
    for i, s in enumerate(seeds):
        for t in seeds[i + 1:]:
            J['different seeds, data as used'][f'seeds {s} and {t}'] = diff(X[('as used', s)], X[('as used', t)])
    d = 100 * np.log(P['without the row'] / P['as used'])
    J['change of the median forecast when the row is left out (percent)'] = {m: {'median absolute': float(x.abs().median()), 'largest absolute': float(x.abs().max())} for m, x in d.groupby(level='model')}
    sd = P['as used'].groupby(level=['model', 'unique_id', 'origin', 'h']).apply(lambda v: 100 * np.log(v).std())
    J['spread of the median forecast between seeds, data as used (percent, standard deviation)'] = {m: float(x.median()) for m, x in sd.groupby(level='model')}
    pairs = pd.concat([(100 * np.log(P['as used'].xs(s, level='seed') / P['as used'].xs(z, level='seed'))).abs() for i, s in enumerate(seeds) for z in seeds[i + 1:]])
    J['change of the median forecast between two seeds, data as used (percent)'] = {m: {'median absolute': float(x.median()), 'largest absolute': float(x.max())} for m, x in pairs.groupby(level='model')}
    J['months of storage in the harvest of 2025'] = {f'{c}|seed {s}': {w: {u.split('_')[-1]: int(v) for (u, z), v in k(x, w).items() if z == 2025} for w in ways} for (c, s), x in X.items()}
    J['sales outside 2025 that differ from the stored ones'] = int(sum((k(base, w) != k(x, w))[[z != 2025 for _, z in k(x, w).index]].sum() for x in X.values() for w in ways))
    J['changed sale months, summary'] = {'row left out, all seeds and ways': int(sum(sum(v['changed sale months'].values()) for v in J['row left out against data as used, same seed'].values())), 'sales compared': 60 * len(ways) * len(seeds),
                                         'different seeds, mean per pair': float(np.mean([sum(v.values()) for v in J['different seeds, data as used'].values()])), 'row left out, mean per seed': float(np.mean([sum(v['changed sale months'].values()) for v in J['row left out against data as used, same seed'].values()]))}
    # quantiles below LOWEST times the price of the origin month (some are negative): how many, and whether a sale can depend on them. A row
    # matters for the 60 sales only if its target month is known by December, the last month of decision.
    p0 = np.array([price[(u, pd.Period(o, 'M'))] for u, o in zip(N.unique_id, N.origin)]); low = (N[QC].to_numpy(float) / p0[:, None] < DR.LOWEST); at = low.any(axis=1)
    target = pd.PeriodIndex(N.origin, freq='M') + N.h.to_numpy()
    J['quantiles below 1 percent of the price of the origin month'] = {'rows': int(at.sum()), 'quantiles': int(low.sum()), 'of rows': len(N), 'models': sorted(N.model[at].unique()), 'origins': sorted(N.origin[at].unique()), 'leads': sorted(int(h) for h in N.h[at].unique()), 'rows with a target month up to December 2025': int((at & (target <= pd.Period('2025-12', 'M'))).sum())}
    assert G.notna().all().all()
    json.dump(J, open(os.path.join(HERE, '..', 'results', 'unit_check_networks.json'), 'w'), indent=1); print(json.dumps({k: v for k, v in J.items() if k != 'runs'}, indent=1)); print({r: (round(v['H1']['mean'], 2), round(v['recent errors - distribution']['mean'], 2)) for r, v in J['runs'].items()})


if __name__ == '__main__':
    a = argparse.ArgumentParser(description='The corrected wholesale row and the two networks.'); a.add_argument('--train', action='store_true')
    train() if a.parse_args().train else evaluate()

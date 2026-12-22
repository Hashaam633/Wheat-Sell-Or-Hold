"""
Step 2 of the U.S. test: forecasts from the seven price-only models of the paper, in the paper's format (19 quantiles,
horizons 1-12, one refit a year, forecasts every month using prices up to that month). Each crop is one panel.

snaive, m0, sarima, ets and msar are the functions of code/benchmark_local.py, unchanged. lgbm and qrf use the same learners and
settings as there; their features are price-only (calendar month, 1-, 3-, 6- and 12-month log changes, horizon) because the world
price, the policy rate and the market group of the Pakistani panel have no counterpart here.
Output: <results>/us_forecasts_<crop>.csv.gz (log price ratios to the origin month)
A full run takes two to three hours on two cores, so finished pieces (one state, or one yearly refit of the two global models) are kept in
<results>/parts and an interrupted run continues from them; every piece has its own fixed seed, so the result is the same.
Usage: python external_us/us_forecast.py [data folder] [crop,crop]
"""
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from us_config import CROPS, FIRST_FIT_YEAR, HERE, LAST, MODELS, ORIGIN_START, SEASONS, SEED
import benchmark_local as BL                                            # the paper's model functions (imports its own panel, unused here)
import statsmodels.tsa.statespace.api                                    # noqa: F401  (statsmodels turns its warnings on when imported ...)
warnings.resetwarnings(); warnings.simplefilter('ignore')               # (... so they are turned off again here; failed fits are recorded)

H, QL = BL.H, BL.QL
QC = [f'q{q:.2f}' for q in QL]
MIN_CONTEXT = BL.MIN_CONTEXT
UNI = {'snaive': BL.m_snaive, 'm0': BL.m_m0, 'sarima': BL.m_sarima, 'ets': BL.m_ets, 'msar': BL.m_msar}


def cutoffs(first_base):
    """Refit months: the month before the crop's first harvest-end month, every year."""
    return [pd.Period(f'{y}-{first_base:02d}', 'M') - 1 for y in range(FIRST_FIT_YEAR, SEASONS[1] + 1)]


def origins(s, cut):
    last = min(cut + 11, pd.Period(LAST, 'M') - 1, s.index.max())
    return [o for o in pd.period_range(cut, last, freq='M') if o >= pd.Period(ORIGIN_START, 'M') and o in s.index and (s.index <= o).sum() >= MIN_CONTEXT]


COLS = ['model', 'unique_id', 'origin', 'h'] + QC


def save(rows, path, cols=COLS):
    pd.DataFrame(rows, columns=cols).to_csv(path + '.tmp', index=False, compression='gzip', float_format='%.6f'); os.replace(path + '.tmp', path)


def run_series(args):
    u, s, cuts, path = args
    rows, fails = [], []
    for cut in cuts:
        orgs = origins(s, cut)
        if not orgs or (s.index <= cut).sum() < MIN_CONTEXT:
            continue
        for name, fn in UNI.items():
            try:
                d = fn(s, cut, orgs)
            except Exception as e:                                       # reported; the ensemble needs all seven models
                fails.append((u, str(cut), name, repr(e)[:120])); continue
            for o, Q in d.items():
                Q = np.sort(Q, axis=1)
                rows += [(name, u, str(o), h + 1, *Q[h]) for h in range(H)]
    save(fails, path.replace('.csv.gz', '_failures.csv.gz'), ['unique_id', 'cutoff', 'model', 'error']); save(rows, path)


def feats(s, o):
    g = lambda k: s[o] - s[o - k] if (o - k) in s.index else np.nan
    return [o.month, g(1), g(3), g(6), g(12)]


def run_global(series, cuts, path):
    import lightgbm as lgb
    from quantile_forest import RandomForestQuantileRegressor
    F = {u: {o: feats(s, o) for o in s.index} for u, s in series.items()}
    for cut in cuts:
        if os.path.exists(path(cut)):
            continue
        X, y, rows = [], [], []
        for u, s in series.items():
            idx = s.index[s.index <= cut]
            for i, o in enumerate(idx):
                if i + 1 < 13:
                    continue
                for h in range(1, H + 1):
                    if o + h <= cut:
                        X.append(F[u][o] + [h]); y.append(s[o + h] - s[o])
        tgt = [(u, o) for u, s in series.items() for o in origins(s, cut)]
        if not tgt or not X:
            save([], path(cut)); continue
        X, y = np.nan_to_num(np.array(X, float), nan=-999), np.array(y, float)
        Xt = np.nan_to_num(np.array([F[u][o] + [h] for u, o in tgt for h in range(1, H + 1)], float), nan=-999)
        q_l = np.zeros((len(Xt), len(QL)))
        for j, q in enumerate(QL):
            m = lgb.LGBMRegressor(objective='quantile', alpha=q, n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
            m.fit(X, y); q_l[:, j] = m.predict(Xt)
        qrf = RandomForestQuantileRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5, random_state=SEED, n_jobs=2)
        qrf.fit(X, y)
        for name, P in [('lgbm', q_l), ('qrf', np.asarray(qrf.predict(Xt, quantiles=list(QL))))]:
            P = np.sort(P, axis=1); k = 0
            for u, o in tgt:
                for h in range(1, H + 1):
                    rows.append((name, u, str(o), h, *P[k])); k += 1
        save(rows, path(cut))


def main(folder=None, crops=None):
    folder = folder or os.path.join(HERE, 'data')
    out = os.path.join(os.path.dirname(folder), 'results') if os.path.basename(folder) == 'data' else folder
    parts = os.path.join(out, 'parts'); os.makedirs(parts, exist_ok=True)
    P = pd.read_csv(os.path.join(folder, 'us_panel.csv'))
    for crop in (crops or CROPS):
        d = P[P.crop == crop]
        if d.empty:
            print(crop, 'panel is empty'); continue
        t0 = time.time()
        cuts = cutoffs(int(d.base.min()))
        series = {u: pd.Series(np.log(g.y.to_numpy(float)), index=pd.PeriodIndex(g.ym, freq='M')) for u, g in d.groupby('unique_id')}
        uni = {u: os.path.join(parts, f'series_{u}.csv.gz') for u in series}; glo = {c: os.path.join(parts, f'global_{crop}_{c}.csv.gz') for c in cuts}
        todo = [(u, s, cuts, uni[u]) for u, s in series.items() if not os.path.exists(uni[u])]
        with Pool(2) as pool:
            pool.map(run_series, todo, chunksize=1)
        t1 = time.time()
        run_global(series, cuts, glo.get)
        D = pd.concat([pd.read_csv(f, dtype={c: str for c in QC}) for f in [*uni.values(), *glo.values()]], ignore_index=True)
        fails = pd.concat([pd.read_csv(f.replace('.csv.gz', '_failures.csv.gz')) for f in uni.values()], ignore_index=True)
        assert set(D.model) == set(MODELS) and not D.duplicated(['model', 'unique_id', 'origin', 'h']).any()
        D.to_csv(os.path.join(out, f'us_forecasts_{crop}.csv.gz'), index=False, compression='gzip'); fails.to_csv(os.path.join(out, f'us_failures_{crop}.csv'), index=False)
        print(f'{crop}: {len(series)} states, refits in month {cuts[0].month}, {len(D):,} rows, {len(fails)} failed fits, single-series models {t1 - t0:.0f}s, global models {time.time() - t1:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2].split(',') if len(sys.argv) > 2 else None)

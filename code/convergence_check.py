"""
Added in v1.22 (docs/analysis_spec_v1.22.md, part 9): did the maximum-likelihood fits converge, and to the same optimum on both
processor settings?

Refits SARIMA, exponential smoothing and the Markov-switching model for every series and April refit exactly as benchmark_local.py
does, and records the optimizer's convergence flag and the log-likelihood. Run once per processor setting:
  OPENBLAS_CORETYPE=SkylakeX python convergence_check.py        (the paper's setting)
  OPENBLAS_CORETYPE=Haswell  python convergence_check.py other  (the older processor type of kernel_check.py)
Outputs: results/convergence_fits.csv (one row per fit and setting) and, when both settings are there, results/convergence.json
"""
import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import benchmark_local as BL
from paths import RESULTS

warnings.filterwarnings('ignore')
SETTING = 'other' if len(sys.argv) > 1 and sys.argv[1] == 'other' else 'paper'


def fits(u):
    from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    s = BL.LOGP[u]; rows = []
    for cut in BL.cutoffs():
        if not BL.origins_for(u, cut) or (s.index <= cut).sum() < BL.MIN_CONTEXT:
            continue
        tr = s.loc[:cut]
        # SARIMA, as in benchmark_local.m_sarima
        mod = SARIMAX(tr.values, order=(1, 1, 0), seasonal_order=(0, 1, 1, 12), enforce_stationarity=False, enforce_invertibility=True)
        res = mod.fit(disp=False, maxiter=1000); first = bool(res.mle_retvals.get('converged', True)); final = first
        if not first:
            r2 = mod.fit(start_params=res.params, method='nm', maxiter=3000, disp=False)
            if r2.llf >= res.llf:
                res, final = r2, bool(r2.mle_retvals.get('converged', True))
        rows.append((SETTING, 'sarima', u, str(cut), first, final, float(res.llf), 1))
        # exponential smoothing, as in m_ets
        res = ExponentialSmoothing(tr.values, trend=True, damped_trend=True, seasonal=12).fit(disp=False, maxiter=1000)
        c = bool(res.mle_retvals.get('converged', True)); rows.append((SETTING, 'ets', u, str(cut), c, c, float(res.llf), 1))
        # Markov-switching autoregression, as in m_msar
        d = (s - s.shift(1)).dropna(); t2 = d.loc[:cut]; seas = t2.groupby(t2.index.month).mean()
        z = t2 - seas.reindex(t2.index.month).values
        mod = MarkovAutoregression(z.values, k_regimes=2, order=1, switching_ar=False, switching_variance=True); res = None
        for attempt in range(5):
            try:
                res = mod.fit(search_reps=10 + 10 * attempt, disp=False, rng=BL.SEED + attempt); break
            except (RuntimeError, np.linalg.LinAlgError):
                continue
        c = bool(res is not None and res.mle_retvals.get('converged', True))
        rows.append((SETTING, 'msar', u, str(cut), c, c, float(res.llf) if res is not None else np.nan, attempt + 1))
    return rows


def best_solution(F):
    """The solution with the higher log-likelihood of the two settings for every fit (M5 follows its SARIMA): which sales change?"""
    import decisions_v3 as DV
    import paired_tests as PT
    import rebuild_ways as RW
    import score_benchmark as SB
    KEY = ['unique_id', 'season']
    _, price, pol = DV.load()
    ll = F.pivot(index=['model', 'series', 'refit'], columns='setting', values='llf'); take = ll.index[ll.other > ll.paper + 1e-6]
    take = set(take) | {('m5', u, r) for m, u, r in take if m == 'sarima'}
    full = SB.load(); N = pd.read_csv(RESULTS + 'other_kernel_forecasts.csv.gz'); N['o'] = pd.PeriodIndex(N.origin, freq='M')
    p0 = np.array([price[(u, o)] for u, o in zip(N.unique_id, N.o)]); N[DV.QC] = np.sort(np.log(N[DV.QC].to_numpy(float) / p0[:, None]), axis=1)
    N['refit'] = [f'{o.year if o.month >= 4 else o.year - 1}-04' for o in N.o]
    N = N[np.array([k in take for k in zip(N.model, N.unique_id, N.refit)]) & N.unique_id.isin(DV.PRIMARY).to_numpy()]
    G = full.merge(N[['model', 'unique_id', 'o', 'h'] + DV.QC], on=['model', 'unique_id', 'o', 'h'], how='left', suffixes=('', '_n'))
    new = G[DV.QC[0] + '_n'].notna().to_numpy()
    for q in DV.QC:
        G[q] = np.where(new, G[q + '_n'], G[q])
    S = RW.sales(RW.quantiles(G[full.columns]), price, pol).set_index(['way'] + KEY)
    W = pd.read_csv(RESULTS + 'risk_information_rows.csv.gz').set_index(['way'] + KEY)
    ways = ['median', 'recal', 'pr36', 'raw', 'pr']
    m = lambda w: 100 * S.loc[w].groupby('season').V_B.mean()
    d = lambda a, b: (lambda x: {k: PT.describe(x.where(x.abs() > 1e-6, 0.0).to_numpy(), list(x.index), 1.0)[k] for k in ('mean', 'ci90')})(m(a) - m(b))
    return dict(primary_fits_replaced=sum(k[0] != 'm5' and k[1] in DV.PRIMARY for k in take), forecast_rows_replaced=int(new.sum()),
                changed_sale_months={w: int((S.loc[w].k_B != W.loc[w].k_B.reindex(S.loc[w].index)).sum()) for w in ways},
                changed_sale_months_SF={w: int((S.loc[w].k_SF != W.loc[w].k_SF.reindex(S.loc[w].index)).sum()) for w in ways},
                changed=[f'{w} {u} {s}' for w in ways for u, s in S.loc[w].index[(S.loc[w].k_B != W.loc[w].k_B.reindex(S.loc[w].index))]],
                below_cost={w: int((S.loc[w].V_SF < S.loc[w].b - 1e-12).sum()) for w in ways}, h1=d('recal', 'median'), pr36_recal=d('pr36', 'recal'))


if __name__ == '__main__':
    print('OPENBLAS_CORETYPE =', os.environ.get('OPENBLAS_CORETYPE'), '| setting', SETTING)
    p = RESULTS + 'convergence_fits.csv'
    if 'summary' not in sys.argv:                            # 'summary' only rewrites the JSON file from the stored rows
        with Pool(2) as pool:
            rows = [r for rr in pool.map(fits, BL.SERIES) for r in rr]
        F = pd.DataFrame(rows, columns=['setting', 'model', 'series', 'refit', 'converged_first', 'converged', 'llf', 'attempts'])
        if os.path.exists(p):
            old = pd.read_csv(p); F = pd.concat([old[old.setting != SETTING], F], ignore_index=True)
        F = F.sort_values(['setting', 'model', 'series', 'refit']).reset_index(drop=True)
        F.to_csv(p, index=False, float_format='%.6f')
    F = pd.read_csv(p)
    if set(F.setting) == {'paper', 'other'}:
        J = {}
        for m, g in F.groupby('model'):
            a = g[g.setting == 'paper'].set_index(['series', 'refit']); b = g[g.setting == 'other'].set_index(['series', 'refit']).reindex(a.index)
            gap = (a.llf - b.llf).abs()
            J[m] = dict(fits=int(len(a)), converged_first_paper=int(a.converged_first.sum()), converged_paper=int(a.converged.sum()),
                        converged_first_other=int(b.converged_first.sum()), converged_other=int(b.converged.sum()), extra_attempts=int((a.attempts > 1).sum()),
                        llf_gap_median=float(gap.median()), llf_gap_p95=float(gap.quantile(.95)), llf_gap_max=float(gap.max()), llf_gap_over_01=int((gap > 0.1).sum()),
                        not_converged_primary=[f'{u} {c}' for u, c in a.index[~a.converged] if u.startswith('wfp_wheat')],
                        gap_over_01_primary=[f'{u} {c}' for u, c in a.index[gap > 0.1] if u.startswith('wfp_wheat') and not u.endswith('Punjab')])
        J['best_solution'] = best_solution(F)
        json.dump(J, open(RESULTS + 'convergence.json', 'w'), indent=1)
        print(json.dumps(J, indent=1))

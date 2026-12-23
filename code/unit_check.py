"""
Exploratory (added in v1.23; defined in docs/analysis_spec_v1.23.md, part 11): the wholesale row of 2024-25 that is printed as rupees per 40 kg but
is 2.5 times too high. The paper divides it by 2.5.

1 Second record   the printed official wholesale price divided by the WFP retail price of the same city and month (Lahore, Multan, Peshawar),
                  July 2021 to June 2025: before and from July 2024 on.
2 Trace           the row enters (a) the validation panel, as targets and origins of 2024-25, and (b) the training data of the four models that
                  learn from all series, from the refit of April 2025 on. For (b) LightGBM and the quantile forest are refitted in April 2025 and
                  April 2026 without the row and, as an outer bound, with the row as printed; the ensemble, its 60 sales, H1 and the recent errors minus
                  the distribution are computed again. The two neural networks need a graphics card and keep their stored forecasts.
Outputs: results/unit_check.json, results/unit_check_ratios.csv
"""
import json

import numpy as np
import pandas as pd

import benchmark_local as BL
import data_audit as DA
import decisions_v3 as DV
import rebuild_ways as RW
import score_benchmark as SB
from paths import DERIVED, RESULTS

START, CUTS = pd.Period('2024-07', 'M'), [pd.Period('2025-04', 'M'), pd.Period('2026-04', 'M')]
KEY = ['unique_id', 'season']


def ratios():
    p = pd.read_csv(DERIVED + 'colab_panel.csv'); p['ym'] = pd.PeriodIndex(pd.to_datetime(p.ds), freq='M'); f = pd.read_csv(DERIVED + 'panel_flags.csv'); p['imputed'] = f.imputed.to_numpy(); assert (f.unique_id == p.unique_id).all()
    w = pd.read_csv(DERIVED + 'pbs_wholesale_wheat.csv'); w['ym'] = pd.PeriodIndex(w.month, freq='M'); rows = []
    for c in ('Lahore', 'Multan', 'Peshawar'):
        a = w[w.market == c].set_index('ym').rs40; b = p[(p.unique_id == f'wfp_wheat_{c}') & ~p.imputed].set_index('ym').y
        for t in pd.period_range('2021-07', '2025-06', freq='M'):
            if t in a.index and t in b.index and np.isfinite(a[t]):
                printed = a[t] * (2.5 if t >= START else 1.0); rows.append((c, str(t), printed, a[t], b[t], printed / b[t], a[t] / b[t]))
    return pd.DataFrame(rows, columns=['city', 'month', 'printed', 'used', 'wfp', 'printed_to_wfp', 'used_to_wfp'])


def main():
    T = ratios(); T.to_csv(RESULTS + 'unit_check_ratios.csv', index=False, float_format='%.4f'); late = T.month >= str(START); J = {'ratio of the official to the WFP price': {}}
    for lab, d, col in (('before July 2024, as printed', T[~late], 'printed_to_wfp'), ('from July 2024, as printed', T[late], 'printed_to_wfp'), ('from July 2024, divided by 2.5', T[late], 'used_to_wfp')):
        J['ratio of the official to the WFP price'][lab] = {'pairs': len(d), 'mean': float(d[col].mean()), 'lowest': float(d[col].min()), 'highest': float(d[col].max())}

    # ---- the four models that learn from all series
    D, price, pol = DV.load(); F = SB.load(); base = RW.sales(RW.quantiles(F), price, pol); RW.check(base); stored = {u: s.copy() for u, s in BL.LOGP.items()}; pbs = [u for u in BL.SERIES if u.startswith('pbs_whsl')]; BL.cutoffs = lambda: CUTS
    n0 = len(BL.train_rows(CUTS[0])[1])
    J['refits'] = {}
    for lab in ('as used', 'without the row', 'as printed'):
        for u in pbs:
            s = stored[u].copy()
            if lab == 'without the row':
                s = s[s.index < START]
            elif lab == 'as printed':
                s[s.index >= START] += np.log(2.5)
            BL.LOGP[u] = s
        N = pd.DataFrame(BL.run_global(), columns=['model', 'unique_id', 'origin', 'h'] + DV.QC); N['o'] = pd.PeriodIndex(N.origin, freq='M'); N = N[N.unique_id.isin(DV.PRIMARY)]
        p0 = np.array([price[(u, o)] for u, o in zip(N.unique_id, N.o)]); N[DV.QC] = np.sort(np.log(N[DV.QC].to_numpy(float).round(3) / p0[:, None]), axis=1)
        old = F[F.model.isin(['lgbm', 'qrf']) & F.unique_id.isin(DV.PRIMARY) & (F.o >= CUTS[0])]; new = old[['model', 'unique_id', 'o', 'h', 'y', 'masked']].merge(N[['model', 'unique_id', 'o', 'h'] + DV.QC], on=['model', 'unique_id', 'o', 'h'], how='left'); assert len(new) == len(old) and new[DV.QC].notna().all().all()
        gap = np.abs(new[DV.QC].to_numpy() - old[DV.QC].to_numpy()); X = RW.sales(RW.quantiles(pd.concat([F[~F.index.isin(old.index)], new[F.columns]], ignore_index=True)), price, pol)
        a, b = [x.set_index(['way'] + KEY).k_B.sort_index() for x in (X, base)]; mean = lambda x, y: float(100 * (X[X.way == x].groupby('season').V_B.mean() - X[X.way == y].groupby('season').V_B.mean()).mean())
        J['refits'][lab] = {'training rows, April 2025': len(BL.train_rows(CUTS[0])[1]), 'largest change of a quantile (log points x 100)': 100 * float(gap.max()), 'median change of a median forecast (log points x 100)': 100 * float(np.median(np.abs(new['q0.50'].to_numpy() - old['q0.50'].to_numpy()))),
                            'changed sale months': {w: int((a.loc[w] != b.loc[w]).sum()) for w in X.way.unique()}, 'H1, points': mean('recal', 'median'), 'recent errors - distribution, points': mean('pr36', 'recal')}
        print(lab, J['refits'][lab], flush=True)
    for u in pbs:
        BL.LOGP[u] = stored[u]
    J['values of the row'] = int(sum((stored[u].index >= START).sum() for u in pbs)); assert J['refits']['as used']['largest change of a quantile (log points x 100)'] < 1e-6 and n0 == J['refits']['as used']['training rows, April 2025']
    json.dump(J, open(RESULTS + 'unit_check.json', 'w'), indent=1); print(json.dumps(J['ratio of the official to the WFP price'], indent=1), J['values of the row'])


if __name__ == '__main__':
    main()

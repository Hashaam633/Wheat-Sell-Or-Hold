"""
Exploratory (added in v1.18, after an outside review of v1.17): the foundation-model comparison scored on the quantile grid
that every model issues.

Chronos-Bolt and TimesFM 2.5 issue quantiles only from 0.1 to 0.9. Up to v1.17 their 0.05 and 0.95 quantiles were set to the
0.1 and 0.9 values and all models were scored on the 19 levels 0.05 ... 0.95 (score_benchmark.py), which penalizes those two
models in the tails for a choice of ours. Here every model is scored on the nine deciles 0.1, 0.2, ..., 0.9, which all models
issue themselves: quantile score = 2 x mean pinball loss over the nine levels, on exactly the rows and windows of
results/foundation_clean_window.csv (primary panel; comparable rows; all origins from April 2013, and each foundation model's
window after its release). The 19-level scores are recomputed as a check against foundation_clean_window.csv.
Output: results/decile_scores.csv
"""
import numpy as np
import pandas as pd

import score_benchmark as SB
from paths import RESULTS

DEC = np.round(np.arange(0.1, 0.91, 0.1), 1)
DC = [f'q{q:.2f}' for q in DEC]


def qs(F, cols, levels):
    Q = F[cols].to_numpy(); d = F.y.to_numpy()[:, None] - Q
    return 2 * np.maximum(levels * d, (levels - 1) * d).mean(1)


if __name__ == '__main__':
    F = SB.add_ensemble(SB.load())
    F = F[F.o >= pd.Period('2013-04', 'M')]
    F = F[~F.masked & F.y.notna()].copy()
    allm = SB.TRAINED + ['ens'] + list(SB.FOUNDATION) + ['rw']
    key = ['unique_id', 'o', 'h']
    cnt = F[F.model.isin(allm)].groupby(key).model.nunique().rename('n').reset_index()
    F = F.merge(cnt, on=key, how='left'); F = F[F.n == len(allm)].drop(columns='n')
    F = F[[SB.tier(u_) == 'primary' for u_ in F.unique_id]].copy()
    F['qs19'] = qs(F, SB.QC, SB.QL); F['qs9'] = qs(F, DC, DEC)
    rows = []
    for fm, start in SB.FOUNDATION.items():
        for window, cond in [('all origins (possible contamination)', F.o >= pd.Period('2013-04', 'M')),
                             (f'clean: origins from {start}', F.o >= pd.Period(start, 'M'))]:
            sub = F[cond]
            for m in [fm, 'sarima', 'ens', 'm5', 'm0']:
                g = sub[sub.model == m]
                rows.append(dict(model=fm, window=window, scored=m, n=len(g), qs19=g.qs19.mean(), qs9=g.qs9.mean()))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS + 'decile_scores.csv', index=False, float_format='%.10g')

    # check: the 19-level scores reproduce foundation_clean_window.csv
    FC = pd.read_csv(RESULTS + 'foundation_clean_window.csv')
    for _, r in FC.iterrows():
        t = T[(T.model == r.model) & (T.window == r.window)].set_index('scored')
        for m, col in [(r.model, 'qs'), ('sarima', 'qs_sarima'), ('ens', 'qs_ens'), ('m5', 'qs_m5'), ('m0', 'qs_m0')]:
            assert abs(t.qs19[m] - r[col]) < 1e-6, (r.model, r.window, m, t.qs19[m], r[col])
        assert int(t.n[r.model]) == int(r.n)
    W = T.pivot_table(index=['model', 'window'], columns='scored', values='qs9')
    pd.set_option('display.width', 220)
    print('quantile score on the deciles 0.1-0.9 (log points):'); print(W.round(3).to_string())
    print('\n19-level score (as in v1.17):'); print(T.pivot_table(index=['model', 'window'], columns='scored', values='qs19').round(3).to_string())

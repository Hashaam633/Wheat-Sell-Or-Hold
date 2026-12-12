"""
Exploratory (added in v1.14): rule B with each decision taken one month before the sale.

In decisions_v3.py the decision in month k (k = 0 for May ... 8 for January) uses the forecast issued with month k's average
price and then sells at that same average, which a farmer would know only at the end of the month (Section 6.1 of the paper).
Here every decision uses only what was known at the end of the previous month: at the start of month k the farmer has prices
and forecasts through month k - 1 and decides whether to sell during month k, whose average price is still a forecast (one
month ahead). The first decision, at the start of the May harvest, uses the April forecast; for that step values are measured
in April prices, because the May price is not yet known (CRRA rankings do not depend on a known unit), and the storage cost,
a share of the May price, uses the forecast May price at the same quantile level. Realized values are measured exactly as in
decisions_v3.py, relative to the May price, so the gains are comparable with the main results; selling in May still gains zero.

Forecasts: origins May-December come from decision_quantiles.csv.gz, as in decisions_v3.py. April origins are rebuilt as in
score_benchmark.py (load, ensemble, recalibration, masking and the comparable-row rule) and rounded to 5 decimals like
decision_quantiles.csv.gz; the same rebuild reproduces every stored May-December row (checked below).
Settings: rule B, base costs, gamma 0, 1, 2 and 4, every forecaster and panel. Tests as in decisions_v3.py (season-level CE over
markets, exact one-sided sign-flip test over the 13 seasons) plus the plan's literal reading of H1 (mean realized value).
Outputs: results/execution_lag_rows.csv.gz, results/execution_lag.json
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import score_benchmark as SB
from paths import RESULTS

B = RESULTS
QC = DV.QC
GAMMAS = [0, 1, 2, 4]
SPREAD, LAM = DV.COSTS['base']
SEASONS = (2013, 2025)


def april_forecasts():
    """Forecasts issued in April (horizons 1-9: May to January), built with the steps of score_benchmark.py."""
    F = SB.load()
    F = SB.add_ensemble(F)
    F = F[F.o >= pd.Period('2010-01', 'M')]
    F = SB.recalibrate(F)
    F = F[~F.masked & F.y.notna()].copy()
    F = F[F.o >= pd.Period('2013-04', 'M')].copy()
    allm = SB.TRAINED + ['ens'] + list(SB.FOUNDATION) + ['rw']
    key = ['unique_id', 'o', 'h']
    cnt = F[F.model.isin(allm)].groupby(key).model.nunique().rename('n').reset_index()
    F = F.merge(cnt, on=key, how='left'); F = F[F.n == len(allm)].drop(columns='n')
    # check: the same steps reproduce the stored decision quantiles (origins May-December)
    DQ = pd.read_csv(B + 'decision_quantiles.csv.gz')
    sel = np.array([5 <= o.month <= 12 and h <= 13 - o.month for o, h in zip(F.o, F.h)])
    K = F[sel].assign(o=lambda d: d.o.astype(str)).merge(DQ, on=['model', 'unique_id', 'o', 'h'], suffixes=('', '_dq'))
    err = float(np.abs(K[QC].to_numpy() - K[[c + '_dq' for c in QC]].to_numpy()).max())
    assert len(K) == len(DQ) == int(sel.sum()) and err < 1e-5, (len(K), len(DQ), int(sel.sum()), err)
    A = F[np.array([o.month == 4 and h <= 9 for o, h in zip(F.o, F.h)])][['model', 'unique_id', 'o', 'h'] + QC].copy()
    A[QC] = A[QC].round(5)
    return A, len(K), err


def build_cases(DQ, A, price):
    """Per (model, market, season): actual May-January price ratios and, for each decision month k = 0..7, the forecast issued
    at the end of month k - 1 (April for k = 0) for months k..8, as log ratios to that origin's price."""
    D = pd.concat([DQ[['model', 'unique_id', 'o', 'h'] + QC], A], ignore_index=True)
    D['season'] = [o.year for o in D.o]
    D = D[D.season.between(*SEASONS)]
    cases = {}
    for (m, uid, s), g in D.groupby(['model', 'unique_id', 'season']):
        may = pd.Period(f'{s}-05', 'M')
        p0 = price.get((uid, may))
        actual = [price.get((uid, may + k)) for k in range(9)]
        if p0 is None or any(a is None for a in actual):
            continue
        F, ok = {}, True
        for k in range(8):
            go = g[g.o == may + k - 1].sort_values('h')
            if len(go) < 9 - k:
                ok = False; break
            F[k] = go[QC].to_numpy()[: 9 - k]
        if ok:
            cases[(m, uid, s)] = (np.array(actual) / p0, F)
    return cases


def decide_lag(R, F, g, r, lam, form):
    """Rule B, deciding at the start of month k on the forecast from the end of month k - 1; returns realized V and sale month."""
    for k in range(8):
        q = F[k]
        d = np.exp(q[:, 9:10]) if form == 'point' else np.exp(DV.to100(q))    # rows: months k..8, ratio to the origin price
        if k == 0:      # April origin: values in April prices; storage cost uses the forecast May price at the same level
            V = [d[0] * DV.value(d[j] / d[0], j, r, lam) for j in range(9)]
        else:           # origin = month k - 1, whose ratio to the May price is known
            V = [DV.value(R[k - 1] * d[j - k], j, r, lam) for j in range(k, 9)]
        eu = [DV.u(v, g).mean() for v in V]
        if eu[0] >= max(eu[1:]):
            return DV.value(R[k], k, r, lam), k
    return DV.value(R[8], 8, r, lam), 8


def r_(x, d=6):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


if __name__ == '__main__':
    DQ, price, pol = DV.load()
    A, n_chk, err = april_forecasts()
    cases = build_cases(DQ, A, price)
    rows = []
    for (m, uid, s), (R, F) in cases.items():
        r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD
        for g in GAMMAS:
            for form in ['point', 'prob']:
                V, k = decide_lag(R, F, g, r, LAM, form)
                rows.append((m, form, g, uid, s, V, k))
    X = pd.DataFrame(rows, columns=['model', 'form', 'gamma', 'unique_id', 'season', 'V', 'k'])
    X['tier'] = X.unique_id.map(DV.tier)
    # the main analysis on the same cases
    Y = pd.read_csv(B + 'decisions_v3_rows.csv.gz')
    Y = Y[(Y.rule == 'B') & (Y.costs == 'base') & (Y.kbar == 8) & Y.season.between(*SEASONS)]
    X = X.merge(Y[['model', 'form', 'gamma', 'unique_id', 'season', 'V', 'k']].rename(columns={'V': 'V_base', 'k': 'k_base'}),
                on=['model', 'form', 'gamma', 'unique_id', 'season'], how='inner')
    X.to_csv(B + 'execution_lag_rows.csv.gz', index=False, compression='gzip', float_format='%.8f')

    def ce(v, g):
        return 100 * (DV.u_inv(DV.u(np.asarray(v, float), g).mean(), g) - 1)

    def season_stat(d, col, g, measure):
        if measure == 'ce':
            return d.groupby('season')[col].apply(lambda v: ce(v, g))
        return d.groupby('season')[col].apply(lambda v: 100 * (v.mean() - 1))

    def test(tr, g, a, b, measure='ce'):
        out = {}
        d = X[(X.tier == tr) & (X.gamma == g)]
        for lab, col in [('lag', 'V'), ('base', 'V_base')]:
            xa = season_stat(d[(d.model == a[0]) & (d.form == a[1])], col, g, measure)
            xb = season_stat(d[(d.model == b[0]) & (d.form == b[1])], col, g, measure)
            diff = (xa - xb).dropna()
            lo, hi = DV.signflip_ci(diff / 100)
            out[lab] = dict(seasons=int(len(diff)), mean_diff_pp=r_(diff.mean()), p_one_sided=r_(DV.signflip_p(diff.to_numpy())),
                            ci90_signflip_lo=r_(100 * lo), ci90_signflip_hi=r_(100 * hi),
                            wins=int((diff > 1e-9).sum()), losses=int((diff < -1e-9).sum()), n_nonzero=int((diff.abs() > 1e-9).sum()),
                            by_season={int(s_): r_(v) for s_, v in diff.items()})
        return out

    T = {}
    for tr in ['primary', 'validation', 'robustness']:
        T[f'H1|{tr}'] = test(tr, 2, ('ens+R', 'prob'), ('ens+R', 'point'))
        T[f'H6|{tr}'] = test(tr, 2, ('m5', 'prob'), ('sarima', 'prob'))
    T['H1 literal|primary'] = test('primary', 2, ('ens+R', 'prob'), ('ens+R', 'point'), measure='mean')
    T['H6b|primary'] = test('primary', 2, ('m5+R', 'prob'), ('sarima+R', 'prob'))
    for g in [0, 1, 4]:
        T[f'H1 gamma {g}|primary'] = test('primary', g, ('ens+R', 'prob'), ('ens+R', 'point'))

    pooled = {}
    for (tr, g, m, f), d in X.groupby(['tier', 'gamma', 'model', 'form']):
        pooled.setdefault(f'{tr}|{g}', {})[f'{m}|{f}'] = dict(n=int(len(d)), lag=r_(ce(d.V, g)), base=r_(ce(d.V_base, g)),
                                                              same_month=r_(100 * (d.k == d.k_base).mean(), 2),
                                                              mean_k=r_(d.k.mean(), 3), mean_k_base=r_(d.k_base.mean(), 3))
    P2 = X[(X.tier == 'primary') & (X.gamma == 2)]
    J = {'note': 'rule B with each decision taken at the start of the sale month on the forecast from the end of the month before',
         'check_against_decision_quantiles': {'rows': n_chk, 'max_abs_diff': r_(err, 8)},
         'n_cases': {tr: int(len(X[(X.tier == tr) & (X.gamma == 2) & (X.model == 'ens+R') & (X.form == 'prob')])) for tr in ['primary', 'validation', 'robustness']},
         'n_april_rows': int(len(A)), 'tests': T, 'pooled': pooled,
         'same_month_all_primary_g2': r_(100 * (P2.k == P2.k_base).mean(), 2),
         'later_sale_share_primary_g2': r_(100 * (P2.k > P2.k_base).mean(), 2),
         'earlier_sale_share_primary_g2': r_(100 * (P2.k < P2.k_base).mean(), 2)}
    json.dump(J, open(B + 'execution_lag.json', 'w'), indent=1)

    pd.set_option('display.width', 220)
    print('cases', J['n_cases'], 'check', J['check_against_decision_quantiles'])
    for k_, v in T.items():
        print(f"{k_:24s} lag {v['lag']['mean_diff_pp']:+.2f} (p {v['lag']['p_one_sided']:.3f})   base {v['base']['mean_diff_pp']:+.2f} (p {v['base']['p_one_sided']:.3f})")
    for mf in ['ens+R|point', 'ens+R|prob', 'm5|point', 'm5|prob', 'm5+R|prob', 'sarima|prob', 'sarima|point', 'm0|prob', 'ecm|prob']:
        p = pooled['primary|2'][mf]
        print(f"{mf:14s} pooled CE lag {p['lag']:6.2f}  base {p['base']:6.2f}  same month {p['same_month']:5.1f}%")
    print('same month, all forecasters (primary, gamma 2):', J['same_month_all_primary_g2'], '% ; later', J['later_sale_share_primary_g2'], '% ; earlier', J['earlier_sale_share_primary_g2'], '%')

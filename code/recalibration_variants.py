"""
Exploratory (not in the analysis plan; added in v1.12 after an outside review): does the 2025 result depend on the design of
the adaptive recalibration?

The paper's rule (Equation 2, score_benchmark.recalibrate) keeps one spread factor w per model and series, shared by all
horizons: each month, log w += 0.1 x (e - 0.2), where e is the share of the outcomes that became known that month that fell
outside the 80 percent intervals issued for them. A month with only misses raises w by 8.3 percent; a month with no misses
lowers it by 2.0 percent. The asymmetry is what makes the rule settle at 80 percent coverage, but it also makes w narrow
slowly after a break. Variants, all using only outcomes observed by each origin month:
  R0  the paper's rule (reproduces the stored +R forecasts; checked below)
  Rh  one factor per horizon, each updated only by the outcomes of its own horizon (same step)
  Rf  the paper's rule with a faster step (0.2 instead of 0.1)
  Rd  the paper's rule with forgetting: log w is multiplied by 0.9 each month before the update, so old misses fade with a
      half-life of about 6.6 months and w drifts back toward 1 when the misses stop
  Rs  symmetric steps: log w moves up or down by log(1.05) each month, depending on whether e is above or below 0.2
Outputs, for the primary panel:
  forecast quality of the 12 trained models and the ensemble (quantile score and 80 percent coverage on the paper's scored
  rows, origins from April 2013), and decisions under rule B (gamma 2, base costs, 13 seasons 2013-2025) for the ensemble,
  M5, SARIMA and ECM, point and probabilistic: the H1-type gap (probabilistic minus point, season-level CE over markets),
  M5's pooled CE and its 2025 season, and M5 minus SARIMA with the same variant (H6-type).

Output: results/recalibration_variants_scores.csv, results/recalibration_variants_decisions.csv.gz,
        results/recalibration_variants.json
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import score_benchmark as SB
from paths import RESULTS

QC, QL = SB.QC, SB.QL
MODELS = SB.TRAINED + ['ens']
DEC_MODELS = ['ens', 'm5', 'sarima', 'ecm']
VARIANTS = ['R0', 'Rh', 'Rf', 'Rd', 'Rs']
LABEL = {'R0': 'Paper: one factor, step 0.1', 'Rh': 'One factor per horizon', 'Rf': 'Faster step (0.2)',
         'Rd': 'Forgetting (old misses fade)', 'Rs': 'Symmetric steps (5 percent)'}
G, SPREAD_LAM = 2, DV.COSTS['base']


def recal(g, mode):
    """Recalibrated quantiles for the rows g of one (model, series), sorted by origin and horizon."""
    Q = g[QC].to_numpy(); med = Q[:, 9:10]
    orgs = g.o.to_numpy(); hs = g.h.to_numpy().astype(int); ys = g.y.to_numpy(); mk = g.masked.to_numpy()
    tgt = np.array([o + int(h) for o, h in zip(orgs, hs)])
    by_origin, by_target = {}, {}
    for i, o in enumerate(orgs):
        by_origin.setdefault(o, []).append(i)
    for i, t in enumerate(tgt):
        by_target.setdefault(t, []).append(i)
    n = len(g)
    scale = np.ones(n); lo = np.empty(n); hi = np.empty(n)
    st = {h: 0.0 for h in range(1, 13)} if mode == 'Rh' else {'l': 0.0}
    for o in sorted(by_origin):
        idx = [i for i in by_target.get(o, []) if not mk[i] and not np.isnan(ys[i]) and orgs[i] < o]
        if mode == 'Rd':
            st['l'] *= 0.9
        if idx:
            miss = np.array([(ys[i] < lo[i]) or (ys[i] > hi[i]) for i in idx], float)
            if mode == 'R0':
                st['l'] += SB.GAMMA * (miss.mean() - 0.2)
            elif mode == 'Rf':
                st['l'] += 0.2 * (miss.mean() - 0.2)
            elif mode == 'Rd':
                st['l'] += SB.GAMMA * (miss.mean() - 0.2)
            elif mode == 'Rs':
                st['l'] += np.log(1.05) * np.sign(miss.mean() - 0.2)
            elif mode == 'Rh':
                for j, i in enumerate(idx):
                    st[hs[i]] += SB.GAMMA * (miss[j] - 0.2)
        for i in by_origin[o]:
            scale[i] = np.exp(st[hs[i]] if mode == 'Rh' else st['l'])
            lo[i] = med[i, 0] + scale[i] * (Q[i, 1] - med[i, 0]); hi[i] = med[i, 0] + scale[i] * (Q[i, 17] - med[i, 0])
    return med + scale[:, None] * (Q - med), scale


def r_(x, d=6):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


if __name__ == '__main__':
    F = SB.load()
    F = SB.add_ensemble(F)
    F = F[(F.o >= pd.Period('2010-01', 'M')) & F.unique_id.isin(SB.PRIMARY) & F.model.isin(MODELS)].copy()
    parts, scales = [], []
    for (m, u), g in F.groupby(['model', 'unique_id']):
        g = g.sort_values(['o', 'h'])
        for mode in VARIANTS:
            g2 = g.copy(); g2[QC], sc = recal(g, mode); g2['variant'] = mode
            parts.append(g2)
            if m in ('m5', 'ens'):
                scales.append(pd.DataFrame({'variant': mode, 'model': m, 'unique_id': u, 'o': g.o.astype(str).to_numpy(), 'h': g.h.to_numpy(), 'scale': sc}))
    A = pd.concat(parts, ignore_index=True)

    # check: R0 reproduces the paper's recalibrated forecasts on the stored decision rows
    DQ = pd.read_csv(RESULTS + 'decision_quantiles.csv.gz')
    DQ = DQ[DQ.unique_id.isin(SB.PRIMARY) & DQ.model.isin([m + '+R' for m in MODELS])]
    chk = A[A.variant == 'R0'].assign(model=lambda d: d.model + '+R', o=lambda d: d.o.astype(str)).merge(
        DQ, on=['model', 'unique_id', 'o', 'h'], suffixes=('', '_dq'))
    r0_err = float(np.abs(chk[QC].to_numpy() - chk[[c + '_dq' for c in QC]].to_numpy()).max())
    assert len(chk) > 10000 and r0_err < 1e-5, (len(chk), r0_err)

    # forecast quality on the paper's scored rows (keys of the SARIMA rows, which are the comparable rows), origins from April 2013
    SR = pd.read_csv(RESULTS + 'scored_rows.csv.gz', usecols=['model', 'unique_id', 'o', 'h'])
    keys = set(map(tuple, SR[(SR.model == 'sarima') & SR.unique_id.isin(SB.PRIMARY)][['unique_id', 'o', 'h']].astype(str).to_numpy()))
    A['key'] = list(zip(A.unique_id, A.o.astype(str), A.h.astype(int).astype(str)))
    E = A[A.key.isin(keys) & ~A.masked & A.y.notna() & (A.o >= pd.Period('2013-04', 'M'))].copy()
    Qm = E[QC].to_numpy(); y = E.y.to_numpy()[:, None]; d = y - Qm
    E['qs'] = 2 * np.maximum(QL * d, (QL - 1) * d).mean(1)
    E['cov80'] = ((y[:, 0] >= Qm[:, 1]) & (y[:, 0] <= Qm[:, 17])).astype(float)
    T = E.groupby(['model', 'variant']).agg(qs=('qs', 'mean'), cov80=('cov80', 'mean'), n=('qs', 'size')).reset_index()
    T.to_csv(RESULTS + 'recalibration_variants_scores.csv', index=False, float_format='%.8g')

    # decisions: rule B, gamma 2, base costs, seasons 2013-2025
    spread, lam = SPREAD_LAM
    _, price, pol = DV.load()
    DQv = E[[o.month in (5, 6, 7, 8, 9, 10, 11, 12) and h <= 13 - o.month for o, h in zip(E.o, E.h)]]
    rows = []
    for var in VARIANTS:
        for m in DEC_MODELS:
            D = DQv[(DQv.variant == var) & (DQv.model == m)][['model', 'unique_id', 'o', 'h'] + QC].copy()
            for (mm, uid, s), (R, Fq) in DV.build_cases(D, price).items():
                if not 2013 <= s <= 2025:
                    continue
                r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
                DIST = {'point': {km: np.exp(Fq[km][:, 9:10]) for km in Fq}, 'prob': {km: np.exp(DV.to100(Fq[km])) for km in Fq}}
                for form in ('point', 'prob'):
                    V, k = DV.decide(R, DIST, G, r, lam, form, 'B')
                    rows.append((var, m, form, uid, s, V, k))
    X = pd.DataFrame(rows, columns=['variant', 'model', 'form', 'unique_id', 'season', 'V', 'k'])
    X.to_csv(RESULTS + 'recalibration_variants_decisions.csv.gz', index=False, float_format='%.10g')

    ce = lambda v: 100 * (DV.u_inv(DV.u(np.asarray(v, float), G).mean(), G) - 1)
    pooled = X.groupby(['variant', 'model', 'form']).V.apply(ce)
    sce = X.groupby(['variant', 'model', 'form', 'season']).V.apply(ce)
    # the R0 decisions must reproduce the paper's +R rows
    ref = pd.read_csv(RESULTS + 'decisions_v3_summary.csv')
    ref = ref[(ref.tier == 'primary') & (ref.gamma == 2) & (ref.costs == 'base') & (ref.rule == 'B')].set_index(['model', 'form']).ce_gain_pct
    for m in DEC_MODELS:
        for f in ('point', 'prob'):
            assert abs(pooled[('R0', m, f)] - ref[(m + '+R', f)]) < 1e-9, (m, f)

    K = {'variants': LABEL, 'r0_check': {'rows': int(len(chk)), 'max_abs_diff': r0_err}, 'scores': {}, 'decisions': {}}
    for var in VARIANTS:
        t = T[T.variant == var].set_index('model')
        # means over MODELS: the 11 trained models and the ensemble (named *_13 before v1.13, wrongly)
        K['scores'][var] = {'qs_mean_12': r_(t.qs.mean()), 'cov80_mean_12': r_(t.cov80.mean()), 'qs_ens': r_(t.qs['ens']), 'qs_m5': r_(t.qs['m5']),
                            'cov80_ens': r_(t.cov80['ens']), 'cov80_m5': r_(t.cov80['m5'])}
        dec = {}
        for m in DEC_MODELS:
            gap = (sce.loc[(var, m, 'prob')] - sce.loc[(var, m, 'point')]).dropna()
            dec[m] = {'pooled_prob': r_(pooled[(var, m, 'prob')]), 'pooled_point': r_(pooled[(var, m, 'point')]),
                      'gap_mean': r_(gap.mean()), 'gap_p': r_(DV.signflip_p(gap.to_numpy())), 'gap_wins': int((gap > 1e-9).sum()), 'gap_losses': int((gap < -1e-9).sum()),
                      'gap_2024': r_(gap.get(2024)), 'gap_2025': r_(gap.get(2025)),
                      'prob_2025': r_(sce.loc[(var, m, 'prob', 2025)]),
                      'months_2025_prob': r_(X[(X.variant == var) & (X.model == m) & (X.form == 'prob') & (X.season == 2025)].k.mean())}
        h6 = (sce.loc[(var, 'm5', 'prob')] - sce.loc[(var, 'sarima', 'prob')]).dropna()
        dec['h6'] = {'mean': r_(h6.mean()), 'p': r_(DV.signflip_p(h6.to_numpy()))}
        if var != 'R0':
            dv = (sce.loc[(var, 'm5', 'prob')] - sce.loc[('R0', 'm5', 'prob')]).dropna()
            dec['m5_prob_vs_R0'] = {'mean': r_(dv.mean()), 'p': r_(DV.signflip_p(dv.to_numpy())) if dv.abs().sum() > 0 else None, '2025': r_(dv.get(2025))}
            de = (sce.loc[(var, 'ens', 'prob')] - sce.loc[('R0', 'ens', 'prob')]).dropna()
            dec['ens_prob_vs_R0'] = {'mean': r_(de.mean()), 'p': r_(DV.signflip_p(de.to_numpy())) if de.abs().sum() > 0 else None}
        K['decisions'][var] = dec
    # spread factors at the start of the break seasons (h = 1 forecasts, mean over the five markets): M5 in May 2025, ensemble in May 2024
    S = pd.concat(scales, ignore_index=True)
    K['m5_scale_may2025'] = {v: r_(S[(S.variant == v) & (S.model == 'm5') & (S.o == '2025-05') & (S.h == 1)].scale.mean()) for v in VARIANTS}
    K['ens_scale_may2024'] = {v: r_(S[(S.variant == v) & (S.model == 'ens') & (S.o == '2024-05') & (S.h == 1)].scale.mean()) for v in VARIANTS}
    json.dump(K, open(RESULTS + 'recalibration_variants.json', 'w'), indent=1)

    pd.set_option('display.width', 220)
    print('R0 check:', K['r0_check'])
    print(pd.DataFrame(K['scores']).T.round(4).to_string())
    for var in VARIANTS:
        d_ = K['decisions'][var]
        print(var, 'ens gap', d_['ens']['gap_mean'], 'p', d_['ens']['gap_p'], '| m5 prob', d_['m5']['pooled_prob'], 'gap', d_['m5']['gap_mean'],
              '2025', d_['m5']['prob_2025'], 'months', d_['m5']['months_2025_prob'], '| H6', d_['h6'], '| scale May25', K['m5_scale_may2025'][var])

"""
Exploratory (added in v1.22; defined in docs/analysis_spec_v1.22.md, part 8, before it was run): the descriptions of risk behind
Table 4 compared by proper scores instead of by decisions. All keep the ensemble's median.

1 All forecasts   the evaluation rows of Table 2 (primary panel, origins from April 2013): quantile score, and the same weighted
                  toward the lower tail, (1 - tau)^2, and the upper tail, tau^2 (Gneiting and Ranjan, 2011).
2 At the cost     every option of the safety-first farmer (origins May-December, sale months up to January, seasons 2013-2025):
                  Brier score of the forecast chance that the net value V ends below the cost of production b, and the CRPS of the
                  forecast shortfall max(b - V, 0). The second is the threshold-weighted CRPS with weight one below b.
Season means (13 seasons) minus those of the recalibrated distribution; intervals and p-values flip the signs of whole seasons.
Outputs: results/risk_scores.json, results/risk_scores_by_season.csv
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import forecast_audit as FA
import paired_tests as PT
import point_risk as PR
from paths import COMPILED, RESULTS

QC, QL = DV.QC, DV.QL
WINDOWS = {'pr': None, 'pr36': 36, 'pr24': 24, 'pr48': 48, 'pr60': 60}
WAYS = ['median', 'mean', 'pr', 'pr36', 'raw', 'recal', 'pr24', 'pr48', 'pr60']                  # 'mean': the mean price of recal treated as certain
SPREAD, LAM = DV.COSTS['base']


def crps_equal_points(x, y):
    """CRPS of a distribution of equally likely points x for the outcome y."""
    x = np.sort(x); n = len(x)
    return float(np.abs(x - y).mean() - ((2 * np.arange(1, n + 1) - n - 1) * x).sum() / n ** 2)


def pinball(d, name):
    """Twice the pinball loss of every row at the 19 levels (a single number treated as certain: all levels at that number)."""
    q = d[QC].to_numpy()
    q = np.repeat(q[:, 9:10], 19, axis=1) if name == 'median' else np.repeat(np.log(np.exp(DV.to100(q)).mean(1, keepdims=True)), 19, axis=1) if name == 'mean' else q
    e = d.y.to_numpy()[:, None] - q
    return 2 * np.maximum(QL * e, (QL - 1) * e)


def main():
    PR.WINDOWS = WINDOWS
    E = PR.past_errors(); E = E[E.model == 'ens']
    out, seasons = {}, list(range(2013, 2026))

    # ---- 1. all forecasts
    F = FA.evaluation_rows(); P = F[F.unique_id.isin(DV.PRIMARY)]
    raw = P[P.model == 'ens'].sort_values(['unique_id', 'o', 'h']).reset_index(drop=True); rec = P[P.model == 'ens+R'].sort_values(['unique_id', 'o', 'h']).reset_index(drop=True)
    assert (raw[['unique_id', 'o', 'h']] == rec[['unique_id', 'o', 'h']]).all().all() and np.allclose(raw['q0.50'], rec['q0.50'], atol=1e-9)
    sets = {'median': raw, 'mean': rec, 'raw': raw, 'recal': rec}
    for w, (q, *_) in PR.pr_quantiles(E, raw).items():
        d = raw.copy(); d[QC] = q; sets[w] = d
    sea = np.array([o.year if o.month >= 4 else o.year - 1 for o in raw.o]); weights = {'all': np.ones(19), 'lower tail': (1 - QL) ** 2, 'upper tail': QL ** 2}
    S = pd.read_csv(RESULTS + 'scores_by_tier_regime.csv'); S = S[(S.tier == 'primary') & (S.regime == 'All')].set_index('model')
    bysea = []
    for w in WAYS:
        L = pinball(sets[w], w); out[w] = {'forecasts': len(L)}
        for lab, wt in weights.items():
            v = (L * wt).mean(1); out[w][f'quantile score, {lab}'] = float(v.mean())
            bysea += [dict(score=f'quantile score, {lab}', way=w, season=s, value=float(v[sea == s].mean())) for s in seasons]
    for w, m in (('raw', 'ens'), ('recal', 'ens+R')):
        assert abs(out[w]['quantile score, all'] - S.loc[m, 'qs']) < 1e-9 and out[w]['forecasts'] == S.loc[m, 'n'], (w, out[w], S.loc[m, 'qs'])

    # ---- 2. the options of the safety-first farmer
    D, price, pol = DV.load(); keep = lambda m: D[(D.model == m) & D.unique_id.isin(DV.PRIMARY)].sort_values(['unique_id', 'o', 'h']).reset_index(drop=True)
    r0, r1 = keep('ens'), keep('ens+R'); Q = {'raw': r0, 'recal': r1}
    for w, (q, *_) in PR.pr_quantiles(E, r0).items():
        d = r0.copy(); d[QC] = q; Q[w] = d
    cases = {w: DV.build_cases(d.assign(model=w), price) for w, d in Q.items()}
    C = pd.read_csv(COMPILED + 'wheat_cost_of_production.csv'); cost = dict(zip(C.season, C.cost_market_with_rent_rs40kg)); rows = []
    for (_, u, s) in sorted(cases['raw']):
        if s not in seasons:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD; b = cost[s] / price[(u, pd.Period(f'{s}-05', 'M'))]
        for w in WAYS:
            src = {'median': 'raw', 'mean': 'recal'}.get(w, w); R, Fq = cases[src][(src, u, s)]
            for km, q in Fq.items():
                x = np.exp(q[:, 9:10]) if w == 'median' else np.exp(DV.to100(q)).mean(1, keepdims=True) if w == 'mean' else np.exp(DV.to100(q))
                for h in range(1, 9 - km):
                    V = np.maximum(DV.value(R[km] * x[h - 1], km + h, r, LAM), 1e-6); y = float(DV.value(R[km + h], km + h, r, LAM))
                    rows.append((w, u, s, km, h, float((V < b).mean()), float(y < b), 100 * crps_equal_points(np.maximum(b - V, 0), max(b - y, 0))))
    X = pd.DataFrame(rows, columns=['way', 'unique_id', 'season', 'km', 'h', 'chance', 'below', 'crps_shortfall']); X['brier'] = (X.chance - X.below) ** 2
    for w, d in X.groupby('way'):
        out[w].update({'options': len(d), 'options that ended below cost': int(d.below.sum()), 'mean forecast chance': float(d.chance.mean()), 'Brier score, sale below cost': float(d.brier.mean()), 'CRPS of the shortfall, percent of the May price': float(d.crps_shortfall.mean())})
        for lab, c in (('Brier score, sale below cost', 'brier'), ('CRPS of the shortfall, percent of the May price', 'crps_shortfall')):
            bysea += [dict(score=lab, way=w, season=int(s), value=float(v)) for s, v in d.groupby('season')[c].mean().items()]
    # ---- season differences from the recalibrated distribution
    B = pd.DataFrame(bysea); B.to_csv(RESULTS + 'risk_scores_by_season.csv', index=False, float_format='%.8f')
    J = {'scores': out, 'minus recal': {}}
    for lab, d in B.groupby('score'):
        p = d.pivot(index='season', columns='way', values='value')
        for w in WAYS:
            if w != 'recal':
                x = p[w] - p.recal; t = PT.describe(x.to_numpy(), list(p.index)); t.pop('leave_one_out'); t['p_two_sided'] = min(1.0, 2 * min(t['p_greater'], t['p_less'])); J['minus recal'][f'{lab}|{w}'] = t
    json.dump(J, open(RESULTS + 'risk_scores.json', 'w'), indent=1)
    print(pd.DataFrame(out).T.round(4).to_string())
    for k, t in J['minus recal'].items():
        print(f"{k}: {t['mean']:+.5f} ({t['ci90'][0]:+.5f} to {t['ci90'][1]:+.5f}), two-sided p {t['p_two_sided']:.3f}, seasons lower/higher {t['negative']}/{t['positive']}")


if __name__ == '__main__':
    main()

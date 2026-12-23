"""
Exploratory (added in v1.23; defined in docs/analysis_spec_v1.23.md, part 7): forecast scores and decisions on the same forecasts.

Table 2 scores 8,586 forecasts; the 60 sales of Table 4 use some of them. The quantile score of the ways of describing risk around the same
median is computed here on four sets of forecasts:
  A all          every forecast of Table 2 (primary panel, origins from April 2013)
  B completed    those of A with an origin in the seasons 2013-2025, for the 60 market-seasons with a sale
  C grid         every forecast that a farmer could use: origins May to December, target months up to January. 36 for each market-season,
                 the same rows for every way, whatever month it sold in
  D own path     as C, but for each way only the origins up to its own sale month (rule B, gamma 2): a diagnostic, because its rows depend on
                 the decisions
and by decision month on the grid: where two ways act alike or not, and how close the median's best gain from waiting is to zero.
Outputs: results/matched_scores.json, results/matched_scores_months.csv
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import forecast_audit as FA
import paired_tests as PT
import point_risk as PR
import rebuild_ways as RW
import score_benchmark as SB
from paths import RESULTS

QC, QL = DV.QC, DV.QL
WAYS = ['median', 'recal', 'pr36', 'pr', 'raw']
SPREAD, LAM = DV.COSTS['base']
G = 2
LEADS = {'1-3': (1, 3), '4-6': (4, 6), '7-12': (7, 12)}


def quantile_score(d, way):
    """Quantile score of every row, in the units of Table 2 (x 100); a single number treated as certain has all its quantiles there."""
    q = d[QC].to_numpy(); q = np.repeat(q[:, 9:10], 19, axis=1) if way == 'median' else q
    e = d.y.to_numpy()[:, None] - q
    return 200 * np.maximum(QL * e, (QL - 1) * e).mean(1)


def table(sets):
    """sets: way -> rows with columns season, h and qs. Means over rows and over seasons, shares of the median's score, and R - D by season."""
    o = {'ways': {}}
    for w, d in sets.items():
        o['ways'][w] = {'forecasts': len(d), 'mean': float(d.qs.mean()), 'season_mean': float(d.groupby('season').qs.mean().mean()), **{f'lead {k}': (float(d.qs[d.h.between(*v)].mean()) if d.h.between(*v).any() else None) for k, v in LEADS.items()}}
    m = o['ways']['median']
    for w in sets:
        if w != 'median':
            o['ways'][w].update({'below_median_pct': 100 * (1 - o['ways'][w]['mean'] / m['mean']), 'below_median_pct_season_mean': 100 * (1 - o['ways'][w]['season_mean'] / m['season_mean'])})
    s = {w: d.groupby('season').qs.mean() for w, d in sets.items()}; x = (s['pr36'] - s['recal']).loc[2013:2025]; t = PT.describe(x.to_numpy(), list(x.index), None); t.pop('leave_one_out', None)
    o['recent errors - distribution'] = {**t, 'pct_of_distribution': 100 * t['mean'] / float(s['recal'].loc[2013:2025].mean())}
    return o


def main():
    # ---- A and B: the evaluation rows of Table 2
    E = PR.past_errors(); E = E[E.model == 'ens']; F = FA.evaluation_rows(); P = F[F.unique_id.isin(DV.PRIMARY)]; key = ['unique_id', 'o', 'h']
    raw, rec = [P[P.model == m].sort_values(key).reset_index(drop=True) for m in ('ens', 'ens+R')]; full = {'median': raw, 'raw': raw, 'recal': rec}
    PR.WINDOWS = {'pr': None, 'pr36': 36}
    for w, (q, *_) in PR.pr_quantiles(E, raw).items():
        d = raw.copy(); d[QC] = q; full[w] = d
    A = {w: full[w][key].assign(season=[SB.season_of(o) for o in full[w].o], qs=quantile_score(full[w], w)) for w in WAYS}
    S = pd.read_csv(RESULTS + 'scores_by_tier_regime.csv'); S = S[(S.tier == 'primary') & (S.regime == 'All')].set_index('model')
    assert abs(A['recal'].qs.mean() - 100 * S.loc['ens+R', 'qs']) < 1e-6 and abs(A['raw'].qs.mean() - 100 * S.loc['ens', 'qs']) < 1e-6 and len(A['raw']) == S.loc['ens', 'n']
    sales = pd.read_csv(RESULTS + 'risk_pair_rows.csv'); sales = sales[(sales.timing == 'base') & (sales.gamma == G)]
    K = sales.pivot(index=['unique_id', 'season'], columns='way', values='k').astype(int); cases = set(K.index); assert len(cases) == 60
    inside = lambda d: d[[(u, s) in cases for u, s in zip(d.unique_id, d.season)]]
    B = {w: inside(d) for w, d in A.items()}

    # ---- C and D: the decision grid
    _, price, pol = DV.load(); Q = RW.quantiles(SB.load()); C = {}
    for w in WAYS:
        d = Q['raw' if w == 'median' else w].sort_values(key).reset_index(drop=True); d = d.assign(season=[o.year for o in d.o], km=[o.month - 5 for o in d.o])
        C[w] = inside(d.assign(qs=quantile_score(d, w))).reset_index(drop=True); assert len(C[w]) == 2160 and C[w].groupby(['unique_id', 'season']).size().eq(36).all()
    D = {w: d[d.km <= K[w].reindex(pd.MultiIndex.from_arrays([d.unique_id, d.season])).to_numpy()] for w, d in C.items()}
    J = {'all forecasts': table(A), 'completed seasons': table(B), 'decision grid': table(C), 'own selling path': table(D)}
    on_grid = B['raw'].merge(C['raw'][key], on=key); J['grid rows that are also in Table 2'] = len(on_grid)

    # ---- by decision month
    rows = []
    for (u, s) in sorted(cases):
        may = pd.Period(f'{s}-05', 'M'); r = pol.get(may) + SPREAD
        T = {w: d[(d.unique_id == u) & (d.season == s)] for w, d in C.items()}
        for km in range(8):
            R = price[(u, may + km)] / price[(u, may)]; now = DV.value(R, km, r, LAM); row = dict(unique_id=u, season=s, km=km)
            for w in WAYS:
                d = T[w][T[w].km == km].sort_values('h'); q = d[QC].to_numpy()
                x = np.exp(q[:, 9:10]) if w == 'median' else np.exp(DV.to100(q)); ce = [DV.u_inv(DV.u(DV.value(R * x[h - 1], km + h, r, LAM), G).mean(), G) for h in range(1, 9 - km)]
                row[f'sell_{w}'] = bool(now >= max(ce)); row[f'gain_{w}'] = 100 * (max(ce) / now - 1); row[f'qs_{w}'] = float(d.qs.mean())
            rows.append(row)
    X = pd.DataFrame(rows); assert len(X) == 480
    for w in WAYS:                                                                     # the first month in which a way sells is its stored sale month
        first = X[X[f'sell_{w}']].groupby(['unique_id', 'season']).km.min().reindex(K.index).fillna(8).astype(int); assert (first == K[w]).all(), w
    X.to_csv(RESULTS + 'matched_scores_months.csv', index=False, float_format='%.6f')
    g = X.gain_median.abs()
    groups = {'distribution and median act alike': X.sell_recal == X.sell_median, 'distribution and median act differently': X.sell_recal != X.sell_median, 'recent errors and distribution act alike': X.sell_pr36 == X.sell_recal, 'recent errors and distribution act differently': X.sell_pr36 != X.sell_recal,
              'best gain within 1 percent': g <= 1, 'best gain between 1 and 3 percent': (g > 1) & (g <= 3), 'best gain beyond 3 percent': g > 3}
    J['decision months'] = {k: {'months': int(m.sum()), **{w: float(X[m][f'qs_{w}'].mean()) for w in WAYS}, 'distribution_below_median_pct': 100 * (1 - float(X[m].qs_recal.mean() / X[m].qs_median.mean())), 'recent_below_median_pct': 100 * (1 - float(X[m].qs_pr36.mean() / X[m].qs_median.mean())), 'recent_minus_distribution': float((X[m].qs_pr36 - X[m].qs_recal).mean())} for k, m in groups.items()}
    a, c = [J[k]['ways']['recal']['below_median_pct'] for k in ('all forecasts', 'decision grid')]; J['reading'] = {'all': a, 'grid': c, 'less than half as large on the grid': bool(c < a / 2)}
    json.dump(J, open(RESULTS + 'matched_scores.json', 'w'), indent=1)
    for k in ('all forecasts', 'completed seasons', 'decision grid', 'own selling path'):
        print(k); print(pd.DataFrame(J[k]['ways']).T.astype(float).round(3).to_string()); t = J[k]['recent errors - distribution']; print(f"   R - D by season {t['mean']:+.4f} ({t['ci90'][0]:+.4f} to {t['ci90'][1]:+.4f}), {t['pct_of_distribution']:+.2f} percent of D; seasons lower/higher {t['negative']}/{t['positive']}")
    print(pd.DataFrame(J['decision months']).T.round(3).to_string()); print(J['reading'], J['grid rows that are also in Table 2'])


if __name__ == '__main__':
    main()

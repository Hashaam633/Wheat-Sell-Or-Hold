"""
Exploratory (added in v1.21, after an outside review of v1.20): how much risk information does a sell-or-hold decision need?

The recalibrated ensemble (the forecaster of the plan's H1) on the primary panel, seasons 2013-2025, base costs. Six ways to
turn the same forecast into advice; all but 'mean' have the same center, the ensemble's median (recalibration does not move
the median):
  median   the median treated as certain (the plan's point advice)
  mean     the mean of the recalibrated distribution treated as certain (as in mean_point_check.py)
  pr       the median plus the spread of the ensemble's own past errors, all of them (point_risk.py, window 'pr')
  pr36     the same with errors from origins in the 36 months before the forecast (point_risk.py, window 'pr36')
  raw      the ensemble's distribution as issued
  recal    the recalibrated distribution (the plan's probabilistic advice)
Two decision rules: rule B with gamma 2 (the paper's main rule) and rule SF, the safety-first farmer of safety_first.py (main
setting: the cost of production with land rent as the reference point, alpha 0.10, Roy fallback).
For each way and rule: sale month compared with the median's (same, earlier, later; of 60 market-seasons), seasons with any
change, mean realized value and pooled certainty equivalent, season-level differences from the median (the arithmetic mean of
realized values, as in the plan's reading of H1, and the certainty equivalent at gamma 2) with the exact one-sided sign-flip
p-value and the 90% interval from inverting the test (decisions_v3.signflip_ci), sales below the cost of production (count,
with and without 2025), their depth in percent of the May price and in rupees per 40 kg (all sales, and sales below cost),
and the gain over the median in rupees per 40 kg (mean over market-seasons of (V - V_median) x May price).
Also the model's own distribution against the median plus past errors (recal - pr36, recal - pr).
Rows for median, pr, pr36, raw and recal come from point_risk_rows.csv.gz; the mean rows are computed here with
decisions_v3.decide and safety_first.decide_sf. Checks: the median rows of ens and ens+R are identical; recomputing the median
and recal rows here reproduces point_risk_rows.csv.gz.
Outputs: results/risk_information.json, results/risk_information_rows.csv.gz
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import safety_first as SFm
from paths import RESULTS

B = RESULTS
WAYS = {'median': ('ens+R', 'point'), 'mean': ('ens+R', 'mean'), 'pr': ('ens~pr', 'prob'), 'pr36': ('ens~pr36', 'prob'),
        'raw': ('ens', 'prob'), 'recal': ('ens+R', 'prob')}
G = 2
SF_ALPHA = 0.10


def ce(v, g=G):
    return DV.u_inv(DV.u(np.asarray(v, float), g).mean(), g)


def main():
    P = pd.read_csv(B + 'point_risk_rows.csv.gz')
    P = P[P.model.isin(['ens', 'ens+R', 'ens~pr', 'ens~pr36']) & ((P.rule == 'SF') | ((P.rule == 'B') & (P.gamma == G)))]
    key = ['unique_id', 'season']
    pt = {m: P[(P.model == m) & (P.form == 'point')].set_index(['rule'] + key).sort_index()[['V', 'k']] for m in ['ens', 'ens+R']}
    assert (pt['ens'] - pt['ens+R']).abs().to_numpy().max() < 1e-12, 'median advice differs between ens and ens+R'
    bref = P[P.rule == 'SF'].groupby(key).b.agg(['min', 'max'])
    assert (bref['max'] - bref['min']).max() < 1e-12
    bref = bref['min']

    # the mean rows (and a recomputation of the median and recal rows as a check)
    D, price, pol = DV.load()
    cases = DV.build_cases(D[D.model == 'ens+R'], price)
    spread, lam = DV.COSTS['base']
    rows, worst = [], 0.0
    for (m, uid, s), (R, F) in sorted(cases.items()):
        if DV.tier(uid) != 'primary' or not 2013 <= s <= 2025:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
        prob = {km: np.exp(DV.to100(F[km])) for km in F}
        DIST = {'point': {km: np.exp(F[km][:, 9:10]) for km in F}, 'prob': prob,
                'mean': {km: prob[km].mean(axis=1, keepdims=True) for km in F}}
        b = float(bref.loc[(uid, s)])
        p_may = float(price[(uid, pd.Period(f'{s}-05', 'M'))])
        for form in ['point', 'prob', 'mean']:
            Vb, kb = DV.decide(R, DIST, G, r, lam, form, 'B', 8)
            Vs, ks = SFm.decide_sf(R, DIST, r, lam, form, b, SF_ALPHA, 'roy')
            rows.append((form, uid, s, b, p_may, Vb, kb, Vs, ks))
            if form != 'mean':
                o = P[(P.model == 'ens+R') & (P.form == form) & (P.unique_id == uid) & (P.season == s)].set_index('rule')
                worst = max(worst, abs(o.loc['B', 'V'] - Vb) + abs(o.loc['B', 'k'] - kb) + abs(o.loc['SF', 'V'] - Vs) + abs(o.loc['SF', 'k'] - ks))
    assert worst < 1e-7, worst          # the row files store 8 decimals
    M = pd.DataFrame(rows, columns=['form', 'unique_id', 'season', 'b', 'p_may', 'V_B', 'k_B', 'V_SF', 'k_SF'])
    # the row files store values to 8 decimals; round the recomputed values the same way, so that identical decisions give
    # exactly equal values (otherwise rounding noise of about 1e-9 enters the sign-flip test as nonzero differences)
    M[['V_B', 'V_SF']] = M[['V_B', 'V_SF']].map(lambda x: float(f'{x:.8f}'))
    base = M[M.form == 'point'].set_index(key)[['b', 'p_may']]

    # one wide table: every way of giving advice, for both rules, on the same 60 market-seasons
    W = []
    for way, (m, form) in WAYS.items():
        if way == 'mean':
            d = M[M.form == 'mean'].set_index(key)[['V_B', 'k_B', 'V_SF', 'k_SF']]
        else:
            q = P[(P.model == m) & (P.form == form)]
            d = q[q.rule == 'B'].set_index(key)[['V', 'k']].rename(columns={'V': 'V_B', 'k': 'k_B'}).join(
                q[q.rule == 'SF'].set_index(key)[['V', 'k']].rename(columns={'V': 'V_SF', 'k': 'k_SF'}))
        d = d.join(base); d['way'] = way
        W.append(d.reset_index())
    W = pd.concat(W, ignore_index=True)
    assert W.groupby('way').size().eq(60).all(), W.groupby('way').size()
    W.to_csv(B + 'risk_information_rows.csv.gz', index=False, compression='gzip', float_format='%.8f')

    out = {'ways': {w: f'{m} {f}' for w, (m, f) in WAYS.items()}, 'gamma': G, 'sf_alpha': SF_ALPHA, 'n_market_seasons': 60,
           'seasons': [2013, 2025], 'rules': {}, 'contrasts': {}}
    idx = W[W.way == 'median'].set_index(key).index
    for rule in ['B', 'SF']:
        V = {w: W[W.way == w].set_index(key).loc[idx] for w in WAYS}
        med = V['median']
        res = {}
        for w in WAYS:
            d = V[w]
            short = d[f'V_{rule}'] < d.b - 1e-12
            depth = np.maximum(d.b - d[f'V_{rule}'], 0)
            seasons = sorted(set(d.index.get_level_values('season')))
            ar = np.array([100 * (d.xs(s, level='season')[f'V_{rule}'].mean() - med.xs(s, level='season')[f'V_{rule}'].mean()) for s in seasons])
            cd = np.array([100 * (ce(d.xs(s, level='season')[f'V_{rule}']) - ce(med.xs(s, level='season')[f'V_{rule}'])) for s in seasons])
            kd = d[f'k_{rule}'] - med[f'k_{rule}']
            res[w] = dict(
                same_month=int((kd == 0).sum()), earlier=int((kd < 0).sum()), later=int((kd > 0).sum()),
                seasons_changed=int(kd.ne(0).groupby(level='season').any().sum()),
                mean_value_pct=100 * float(d[f'V_{rule}'].mean() - 1), ce_pooled_pct=100 * float(ce(d[f'V_{rule}']) - 1),
                ar_mean_pp=float(ar.mean()), ar_p=DV.signflip_p(ar), ar_ci90=list(DV.signflip_ci(ar)) if w != 'median' else [0.0, 0.0],
                ce_mean_pp=float(cd.mean()), ce_p=DV.signflip_p(cd), ce_ci90=list(DV.signflip_ci(cd)) if w != 'median' else [0.0, 0.0],
                ce_by_season={str(s): float(x) for s, x in zip(seasons, cd)}, ar_by_season={str(s): float(x) for s, x in zip(seasons, ar)},
                below_cost=int(short.sum()), below_cost_without_2025=int(short[d.index.get_level_values('season') != 2025].sum()),
                below_cost_by_season={str(s): int(x) for s, x in short.groupby(level='season').sum().items()},
                depth_all_pct=100 * float(depth.mean()), depth_all_rs=float((depth * d.p_may).mean()),
                depth_when_below_pct=100 * float(depth[short].mean()) if short.any() else None,
                depth_when_below_rs=float((depth * d.p_may)[short].mean()) if short.any() else None,
                gain_rs=float(((d[f'V_{rule}'] - med[f'V_{rule}']) * d.p_may).mean()))
        out['rules'][rule] = res
        for a, b_ in [('recal', 'pr36'), ('recal', 'pr'), ('pr36', 'pr')]:
            seasons = sorted(set(idx.get_level_values('season')))
            cd = np.array([100 * (ce(V[a].xs(s, level='season')[f'V_{rule}']) - ce(V[b_].xs(s, level='season')[f'V_{rule}'])) for s in seasons])
            ar = np.array([100 * (V[a].xs(s, level='season')[f'V_{rule}'].mean() - V[b_].xs(s, level='season')[f'V_{rule}'].mean()) for s in seasons])
            out['contrasts'][f'{rule}|{a} - {b_}'] = dict(ce_mean_pp=float(cd.mean()), ce_p=DV.signflip_p(cd), ar_mean_pp=float(ar.mean()), ar_p=DV.signflip_p(ar),
                                                        same_month=int((V[a][f'k_{rule}'] == V[b_][f'k_{rule}']).sum()))
    out['p_may_mean_rs'] = float(base.p_may.mean())
    # 2025, the season with most sales below cost: how far the cost was above the May price, and when point advice sold
    m25 = W[(W.way == 'median') & (W.season == 2025)]
    out['sf_2025'] = dict(cost_over_may_pct_min=100 * float(m25.b.min() - 1), cost_over_may_pct_max=100 * float(m25.b.max() - 1),
                          median_sold_in_may=int((m25.k_SF == 0).sum()), n_markets=int(len(m25)))
    json.dump(out, open(B + 'risk_information.json', 'w'), indent=1)
    for rule in ['B', 'SF']:
        print(f'=== rule {rule}')
        print(pd.DataFrame(out['rules'][rule]).T[['same_month', 'earlier', 'later', 'seasons_changed', 'ar_mean_pp', 'ar_p', 'ce_mean_pp', 'ce_p',
                                                   'below_cost', 'below_cost_without_2025', 'depth_when_below_rs', 'gain_rs']].to_string())
    print(json.dumps(out['contrasts'], indent=0)[:1500])


if __name__ == '__main__':
    main()

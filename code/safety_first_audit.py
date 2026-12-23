"""
Exploratory (added in v1.22; defined in docs/analysis_spec_v1.22.md, part 2, before it was run): does the safety-first rule help
because the forecasts find safe months, or because of what the rule does when no month is safe?

Same six ways of giving advice, market-seasons and settings as Table 4 (rule SF: cost of production with land rent, alpha 0.10).
Every live monthly decision is logged (safety_first_log.py): options, safe options, whether the fallback was needed, the action.
Variants of the fallback, used when no option is safe:
  roy      the paper's main setting: the option with the lowest chance of a sale below cost
  median   the option with the highest net value at the median forecast (the same for all ways: they share the median)
  sell     sell at once
Ranking only: on all 480 origins (60 market-seasons x 8 months), those where neither the median nor the compared way has a safe
option, and whether the original fallback then acts differently.
Outcomes: sales below cost (with and without 2025, by season), the size of the shortfall over all sales and over failed sales, the
worst sale, value, storage, interest, forced January sales; how often a sale called safe ended below cost; season-level tests;
cost variants (without land rent; every season's cost, or only 2025's, 10 percent lower and higher).
Outputs: results/safety_first_audit.json, results/safety_first_audit_rows.csv, results/safety_first_audit_decisions.csv
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import paired_tests as PT
import point_risk as PR
import safety_first_log as SL
from paths import COMPILED, RESULTS

ALPHA = 0.10
WAYS = ['median', 'mean', 'pr', 'pr36', 'raw', 'recal']
FALLBACKS = ['roy', 'median', 'sell']
KEY = ['unique_id', 'season']
SPREAD, LAM = DV.COSTS['base']


def main():
    D, price, pol = DV.load(); D = D[D.unique_id.isin(DV.PRIMARY)]
    E = PR.past_errors(); E = E[E.model == 'ens']
    raw = D[D.model == 'ens'].reset_index(drop=True); Q = {'raw': raw, 'recal': D[D.model == 'ens+R'].reset_index(drop=True)}
    for w, (q, *_) in PR.pr_quantiles(E, raw).items():
        d = raw.copy(); d[DV.QC] = q; Q[w] = d
    cases = {w: DV.build_cases(d.assign(model=w), price) for w, d in Q.items()}
    C = pd.read_csv(COMPILED + 'wheat_cost_of_production.csv').set_index('season')
    rent, norent = C.cost_market_with_rent_rs40kg, C.cost_market_without_rent_rs40kg
    COST = {'main': lambda s: rent[s], 'without land rent': lambda s: norent[s], 'cost -10%': lambda s: 0.9 * rent[s], 'cost +10%': lambda s: 1.1 * rent[s],
            '2025 cost -10%': lambda s: rent[s] * (0.9 if s == 2025 else 1), '2025 cost +10%': lambda s: rent[s] * (1.1 if s == 2025 else 1)}

    rows, logs, origins = [], [], []
    for (_, u, s) in sorted(cases['raw']):
        if not 2013 <= s <= 2025:
            continue
        r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD; p_may = price[(u, pd.Period(f'{s}-05', 'M'))]
        R = cases['raw'][('raw', u, s)][0]
        med = {km: np.exp(q[:, 9:10]) for km, q in cases['raw'][('raw', u, s)][1].items()}
        dist = {w: {km: np.exp(DV.to100(q)) for km, q in cases[w][(w, u, s)][1].items()} for w in cases}
        dist['median'] = med; dist['mean'] = {km: dist['recal'][km].mean(axis=1, keepdims=True) for km in med}
        for setting, cost in COST.items():
            b = cost(s) / p_may
            for fb in (FALLBACKS if setting == 'main' else FALLBACKS[:2]):
                for w in WAYS:
                    V, k, log = SL.decide_sf_log(R, dist, med, r, LAM, w, b, ALPHA, fb)
                    last = log[-1]                                       # the month of the sale, unless January was forced
                    forced = k == 8
                    rows.append((setting, fb, w, u, s, b, p_may, V, k, V < b - 1e-12, forced, any(x['fallback'] for x in log), last['fallback'] and not forced,
                                 (not last['fallback']) and not forced, sum(x['fallback'] for x in log), len(log), r))
                    if setting == 'main':
                        logs += [(fb, w, u, s, x['km'], x['n_options'], x['n_safe'], x['now_safe'], x['fallback'], x['p_now'], x['p_min'], x['sell']) for x in log]
        # ranking only: every origin, on or off a selling path
        b = rent[s] / p_may
        for km in range(8):
            now = float(DV.value(R[km], km, r, LAM)); act = {}
            for w in WAYS:
                p = [1.0 if now < b else 0.0]; m = [now]
                for h in range(1, 9 - km):
                    V = DV.value(R[km] * dist[w][km][h - 1], km + h, r, LAM); p.append(float((V < b).mean())); m.append(float(V.mean()))
                p, m = np.array(p), np.array(m); safe = p <= ALPHA + 1e-12
                cand = safe if safe.any() else p <= p.min() + 1e-12
                best = max((m[i] for i in range(1, len(m)) if cand[i]), default=-np.inf)
                act[w] = (bool(safe.any()), bool(cand[0] and now >= best))
            origins.append((u, s, km, *[z for w in WAYS for z in act[w]]))
    X = pd.DataFrame(rows, columns=['setting', 'fallback', 'way', 'unique_id', 'season', 'b', 'p_may', 'V', 'k', 'below', 'forced', 'any_fallback', 'sold_in_fallback', 'sold_as_safe', 'fallback_months', 'months', 'r'])
    X['V'] = X.V.round(8)
    L = pd.DataFrame(logs, columns=['fallback_rule', 'way', 'unique_id', 'season', 'km', 'n_options', 'n_safe', 'now_safe', 'fallback', 'p_now', 'p_min', 'sell'])
    O = pd.DataFrame(origins, columns=['unique_id', 'season', 'km'] + [f'{a}_{w}' for w in WAYS for a in ('safe', 'sell')])

    # the original rule reproduces the stored decisions behind Table 4
    W = pd.read_csv(RESULTS + 'risk_information_rows.csv.gz')
    for w in WAYS:
        a = X[(X.setting == 'main') & (X.fallback == 'roy') & (X.way == w)].set_index(KEY).sort_index(); z = W[W.way == w].set_index(KEY).sort_index()
        assert len(a) == 60 and (a.k == z.k_SF).all() and np.abs(a.V - z.V_SF).max() < 2e-8 and np.abs(a.b - z.b).max() < 1e-7, w

    J = {'alpha': ALPHA, 'variants': {}, 'tests': {}, 'ranking_only': {}}
    for (setting, fb), d in X.groupby(['setting', 'fallback'], sort=False):
        out = {}
        med = d[d.way == 'median'].set_index(KEY).sort_index()
        for w in WAYS:
            e = d[d.way == w].set_index(KEY).sort_index(); f = e.below; dep = np.maximum(e.b - e.V, 0); no25 = e.index.get_level_values('season') != 2025
            avoided = med.below & ~f; added = ~med.below & f
            cost_int = e.V * ((1 + e.r) ** (e.k / 12) - 1)
            out[w] = dict(below=int(f.sum()), below_without_2025=int(f[no25].sum()), n_without_2025=int(no25.sum()), below_by_season={str(s): int(v) for s, v in f.groupby(level='season').sum().items() if v},
                          avoided=int(avoided.sum()), added=int(added.sum()), avoided_after_fallback=int((avoided & e.any_fallback).sum()), avoided_without_fallback=int((avoided & ~e.any_fallback).sum()),
                          any_fallback=int(e.any_fallback.sum()), sold_in_fallback=int(e.sold_in_fallback.sum()), sold_as_safe=int(e.sold_as_safe.sum()), forced=int(e.forced.sum()),
                          sold_as_safe_but_below=int((e.sold_as_safe & f).sum()),
                          shortfall_all_rs=float((dep * e.p_may).mean()), shortfall_failed_rs=float((dep * e.p_may)[f].mean()) if f.any() else None, worst_rs=float((dep * e.p_may).max()),
                          shortfall_all_pct=100 * float(dep.mean()), shortfall_failed_pct=100 * float(dep[f].mean()) if f.any() else None, worst_pct=100 * float(dep.max()),
                          mean_value_pct=100 * float(e.V.mean() - 1), value_minus_median_rs=float(((e.V - med.V) * e.p_may).mean()), mean_month=float(e.k.mean()),
                          storage_rs=float((e.k * DV.C_STORE * e.p_may).mean()), interest_rs=float((cost_int * e.p_may).mean()), same_month_as_median=int((e.k == med.k).sum()))
        J['variants'][f'{setting}|{fb}'] = out
        if setting == 'main':
            g = d.assign(f=100.0 * d.below).pivot_table(index='season', columns='way', values='f')
            v = d.assign(v=100 * d.V).pivot_table(index='season', columns='way', values='v')
            for w in ('recal', 'pr36', 'pr'):
                x = g['median'] - g[w]; y = v[w] - v['median']; y = y.where(y.abs() > 1e-6, 0.0)
                J['tests'][f'{fb}|median - {w}'] = {'below': PT.describe(x.to_numpy(), list(x.index)), 'below_without_2025': PT.describe(x.drop(2025).to_numpy(), list(x.index.drop(2025))),
                                                     'value': PT.describe(y.to_numpy(), list(y.index), 1.0)}
    for w in WAYS[1:]:
        no = ~O.safe_median & ~O[f'safe_{w}']; one = O[f'safe_{w}'] != O.safe_median
        J['ranking_only'][w] = dict(origins=len(O), neither_safe=int(no.sum()), neither_safe_2025=int((no & (O.season == 2025)).sum()), different_action=int((no & (O[f'sell_{w}'] != O.sell_median)).sum()),
                                    seasons_with_neither_safe=sorted(int(s) for s in O.season[no].unique()), safe_for_one_only=int(one.sum()), different_action_all=int((O[f'sell_{w}'] != O.sell_median).sum()))
    # the action needs only two numbers per option (chance of a shortfall, expected value); with the recent errors' two numbers in
    # place of the distribution's, how often is the action the same?
    J['two_numbers'] = {'same_action_recal_pr36': int((O.sell_recal == O.sell_pr36).sum()), 'origins': len(O)}
    X.to_csv(RESULTS + 'safety_first_audit_rows.csv', index=False, float_format='%.8f'); L.to_csv(RESULTS + 'safety_first_audit_decisions.csv', index=False, float_format='%.6f')
    json.dump(J, open(RESULTS + 'safety_first_audit.json', 'w'), indent=1)
    cols = ['below', 'below_without_2025', 'avoided', 'added', 'avoided_after_fallback', 'any_fallback', 'sold_in_fallback', 'sold_as_safe', 'sold_as_safe_but_below', 'forced', 'shortfall_all_rs', 'shortfall_failed_rs', 'worst_rs', 'mean_value_pct', 'value_minus_median_rs', 'mean_month', 'storage_rs', 'interest_rs']
    for k, v in J['variants'].items():
        print('==', k); print(pd.DataFrame(v).T[cols].astype(float).round(1).to_string())
    for k, v in J['tests'].items():
        print(k, 'below', round(v['below']['mean'], 2), [round(z, 2) for z in v['below']['ci90']], 'p', round(v['below']['p_greater'], 4), '| without 2025', round(v['below_without_2025']['mean'], 2), 'p', round(v['below_without_2025']['p_greater'], 4), '| value', round(v['value']['mean'], 2), [round(z, 2) for z in v['value']['ci90']])
    print(json.dumps(J['ranking_only'], indent=0)); print(J['two_numbers'])
    m = X[(X.setting == 'main') & (X.fallback == 'roy') & X.way.isin(['median', 'recal', 'pr36'])].pivot(index=KEY, columns='way', values=['k', 'below', 'any_fallback']).reset_index()
    print(m[(m['below'].any(axis=1)) | m['any_fallback'].any(axis=1)].to_string())


if __name__ == '__main__':
    main()

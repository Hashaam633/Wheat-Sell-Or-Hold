"""
Added in v1.23 (docs/analysis_spec_v1.23.md, part 13; presentation of stored results, no new analysis).

1 One decision traced from its inputs to the sale, with the month that each input describes and the month in which it is treated as known:
  Multan, July 2024, the month in which the recalibrated distribution sells and the median waits (net values: worked_decisions.py).
2 The sales of Table 4 that change when the forecast tails are held at the 5 and 95 percent quantiles instead of extended, by name.
3 The threshold grid of theory_checks.py (part 4) as one table.
Output: results/decision_trace.json
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import forecast_audit as FA
import point_risk as PR
from paths import COMPILED, DERIVED, RESULTS

U, S, O = 'wfp_wheat_Multan', 2024, pd.Period('2024-07', 'M')
MONTH = ['May', 'June', 'July', 'August', 'September', 'October', 'November', 'December', 'January']
SPREAD, LAM = DV.COSTS['base']


def trace():
    D, price, pol = DV.load(); MP = pd.read_csv(DERIVED + 'monthly_panel.csv').set_index('month'); SP = pd.read_csv(COMPILED + 'support_prices.csv').set_index('harvest_year').loc[S]
    q = {m: D[(D.model == m) & (D.unique_id == U) & (D.o == O)].sort_values('h')[DV.QC].to_numpy() for m in ('ens', 'ens+R')}
    w = (q['ens+R'][:, 17] - q['ens+R'][:, 9]) / (q['ens'][:, 17] - q['ens'][:, 9]); assert w.std() < 2e-4                   # one factor for all leads
    E = PR.past_errors(); E = E[E.model == 'ens']; pool = {h: E[(E.h == h) & (E.t <= O) & (E.o > O - 36)] for h in (1, 6)}
    lag = pd.read_csv(RESULTS + 'execution_lag_rows.csv.gz'); lag = lag[(lag.unique_id == U) & (lag.season == S) & (lag.gamma == 2) & (lag.model == 'ens+R')].set_index('form')
    wd = [c for c in json.load(open(RESULTS + 'worked_decisions.json')) if c['market'] == 'Multan' and c['season'] == S][0]; assert wd['issued'] == str(O)
    return {'market': 'Multan', 'origin': str(O), 'local_price': price[(U, O)], 'may_price': price[(U, pd.Period(f'{S}-05', 'M'))], 'world_price_month': str(O - 1), 'world_price_rs': float(MP.world_hrw_rs40[str(O - 1)]),
            'policy_rate_of_may_pct': 100 * float(pol[pd.Period(f'{S}-05', 'M')]), 'policy_rate_at_origin_pct': float(MP.policy_rate_pct[str(O)]), 'support_price': float(SP.support_price_rs40), 'punjab_buys': str(SP.punjab_procurement),
            'last_refit': f'{S}-04', 'recalibration_factor': float(w.mean()), 'recent_errors': {f'lead {h}': {'errors': len(p), 'first_origin': str(p.o.min()), 'last_origin': str(p.o.max()), 'last_outcome': str(p.t.max())} for h, p in pool.items()},
            'sell_now': wd['sell_now']['net_value'], 'best_by_median': max(wd['later'], key=lambda z: z['median_value']), 'best_by_distribution': max(wd['later'], key=lambda z: z['distribution_value']), 'best_by_recent_errors': max(wd['later'], key=lambda z: z['recent_value']),
            'sales': {k: {'month': v['month'], 'price': v['price'], 'net_value': v['net_value']} for k, v in wd['sales'].items()},
            'decided one month before the sale': {f: {'month': MONTH[int(lag.k[f])], 'net_value': float(lag.V[f] * wd['may_price'])} for f in ('point', 'prob')}}


def flat_tails():
    D, price, pol = DV.load(); D = D[D.unique_id.isin(DV.PRIMARY)]; E = PR.past_errors(); E = E[E.model == 'ens']; PR.WINDOWS = {'pr': None, 'pr36': 36}
    ens = D[D.model == 'ens'].reset_index(drop=True); Q = {'raw': ens, 'recal': D[D.model == 'ens+R'].reset_index(drop=True)}
    for w, (x, *_) in PR.pr_quantiles(E, ens).items():
        d = ens.copy(); d[DV.QC] = x; Q[w] = d
    out = []
    for w, d in Q.items():
        for (_, u, s), (R, F) in DV.build_cases(d.assign(model=w), price).items():
            if not 2013 <= s <= 2025:
                continue
            r = pol.get(pd.Period(f'{s}-05', 'M')) + SPREAD; x = {'extended': {km: np.exp(DV.to100(q)) for km, q in F.items()}, 'flat': {km: np.exp(FA.flat100(q)) for km, q in F.items()}}
            (V0, k0), (V1, k1) = [DV.decide(R, x, 2, r, LAM, f, 'B', 8) for f in ('extended', 'flat')]
            if k0 != k1:
                out.append(dict(way=w, market=u.split('_')[-1], season=int(s), extended=MONTH[k0], flat=MONTH[k1], difference=100 * float(V1 - V0)))
    return out


def main():
    J = {'trace': trace(), 'flat_tails': flat_tails()}; old = pd.read_csv(RESULTS + 'flat_tails.csv').set_index('model').changed_sale_months
    n = pd.Series([x['way'] for x in J['flat_tails']]).value_counts(); assert n.get('recal', 0) == old['ens+R'] and n.get('pr36', 0) == old['pr36'] and n.get('raw', 0) == old['ens']
    T = json.load(open(RESULTS + 'theory_checks.json'))['near_ties']
    J['thresholds'] = {k: {'distribution and median differ': 60 - v['recal_median_same'], 'H1': v['recal - median']['mean'], 'H1 ci90': v['recal - median']['ci90'], 'recent errors and distribution differ': 60 - v['pr36_recal_same'], 'recent - distribution': v['pr36 - recal']['mean'], 'recent - distribution ci90': v['pr36 - recal']['ci90'], 'mean months of storage': v['mean_month']} for k, v in T.items()}
    json.dump(J, open(RESULTS + 'decision_trace.json', 'w'), indent=1); print(json.dumps(J, indent=1))


if __name__ == '__main__':
    main()

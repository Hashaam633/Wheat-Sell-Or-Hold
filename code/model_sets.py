"""
Exploratory (added in v1.24; defined in docs/analysis_spec_v1.24.md, part 3, before it was run): which sales change when the ensemble has
the seven model families of the U.S. test instead of the paper's eleven? (In the U.S. test all seven use prices alone; in Pakistan LightGBM
and the quantile forest also use the gap to the world price, the policy rate and the type of market: corrected in v1.29, see same_inputs.py.)

M = the median treated as certain, D = the recalibrated distribution, R = the median plus the errors of the last 36 months; rule B, gamma 2,
60 market-seasons. The rows, markets, costs, rule and window of errors are the same; only the averaged models differ, and with them the
median, its past errors and the recalibration, each rebuilt from what was known at every date.

(a) harvest by harvest: each contrast with seven models less the same with eleven, split into the change of each way's own sales
(b) sale by sale: months, values and contributions
(c) sales that change, and quantile scores on the same 8,586 forecasts
(d) two more sets, each without two models (the two networks; ECM and M5, the two built on the world price). They run only after the U.S.
    protocol is registered: the script looks for the OSF link in external_us/registration.txt, as external_us/run_us.sh does.
Outputs: results/model_sets.json, results/model_sets_sales.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import decisions_v3 as DV
import deep_refits as DR
import paired_tests as PT
import rebuild_ways as RW
import score_benchmark as SB
from decision_accounting import MONTH, city
from paths import RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'external_us'))
from us_config import MODELS as SEVEN  # noqa: E402

KEY = ['season', 'unique_id']
M, D, R = 'median', 'recal', 'pr36'
CONTRASTS = {'R - D': (R, D), 'D - M': (D, M), 'R - M': (R, M)}
ELEVEN = list(SB.TRAINED)
FAMILIES = {'without the networks': ['deepar', 'tft'], 'without the world-price models': ['ecm', 'm5']}
FULL_YEARS = (2020, 2022, 2025)


def registered(p=os.path.join(HERE, '..', 'external_us', 'registration.txt')):
    return os.path.exists(p) and 'osf.io/' in open(p).read()


def sales(F, price, pol, rows, models):
    SB.TRAINED = list(models)
    try:
        X = RW.sales(RW.quantiles(F), price, pol); scores = DR.forecast_scores(F, rows)
    finally:
        SB.TRAINED = ELEVEN
    p = lambda c: X.pivot(index=KEY, columns='way', values=c).sort_index()[[M, D, R]]
    return X, p('V_B'), p('k_B').astype(int), {w: scores[w] for w in ('median', 'raw', 'recal', 'pr36')}


def annual(V, a, b):
    x = (100 * (V[a] - V[b])).groupby(level=0).mean()
    return x.where(x.abs() > 1e-6, 0.0)


def short(y):
    d = PT.describe(y.to_numpy(), list(y.index), 1.0)
    return {'mean': d['mean'], 'ci90': d['ci90'], 'positive': d['positive'], 'negative': d['negative'], 'zero': d['zero'], 'by_season': {int(s): float(v) for s, v in y.items()}}


def main():
    F, price, pol, _, rows = DR.stored(); sets = {'eleven': ELEVEN, 'seven': list(SEVEN)}                # primary panel, the paper's trained models
    assert set(ELEVEN) - set(SEVEN) == set(sum(FAMILIES.values(), []))
    if registered():
        sets |= {lab: [m for m in ELEVEN if m not in out] for lab, out in FAMILIES.items()}
    S = {lab: sales(F, price, pol, rows, m) for lab, m in sets.items()}; RW.check(S['eleven'][0])
    T4 = json.load(open(RESULTS + 'risk_scores.json'))['scores']; assert all(abs(v - T4[w]['quantile score, all']) < 2e-5 for w, v in S['eleven'][3].items()), S['eleven'][3]
    old = json.load(open(os.path.join(HERE, '..', 'external_us', 'results', 'bridge_pakistan.json'))); names = {'eleven': 'eleven models (paper)', 'seven': 'seven price-only models'}; J = {'sets': {k: list(v) for k, v in sets.items()}, 'contrasts': {}, 'seven less eleven': {}, 'sales that change': {}, 'scores': {k: v[3] for k, v in S.items()}}
    for lab, (_, V, K, _) in S.items():
        J['contrasts'][lab] = {c: {**short(annual(V, a, b)), 'sales that differ': int((K[a] != K[b]).sum())} for c, (a, b) in CONTRASTS.items()}
        if lab in names:
            for c, o in (('R - D', 'pr36 - recal'), ('D - M', 'recal - median'), ('R - M', 'pr36 - median')):
                assert all(abs(old[names[lab]][o]['mean']['by_season'][str(s)] - v) < 1e-6 for s, v in J['contrasts'][lab][c]['by_season'].items()), (lab, c)
    (_, V11, K11, _), (_, V7, K7, _) = S['eleven'], S['seven']; w = 1 / (V11.index.get_level_values(0).nunique() * V11.groupby(level=0)[M].transform('size'))
    move = {a: (100 * (V7[a] - V11[a])).groupby(level=0).mean() for a in (M, D, R)}; move = {a: x.where(x.abs() > 1e-6, 0.0) for a, x in move.items()}
    for c, (a, b) in CONTRASTS.items():
        y = annual(V7, a, b) - annual(V11, a, b); y = y.where(y.abs() > 1e-6, 0.0); J['seven less eleven'][c] = short(y); assert np.allclose(y, move[a] - move[b], atol=3e-6)
    J['seven less eleven'] |= {f'own sales of {n}': short(move[a]) for n, a in (('M', M), ('D', D), ('R', R))}
    for lab in [k for k in S if k != 'eleven']:
        J['sales that change'][f'{lab} against eleven'] = {n: {'changed': int((S[lab][2][a] != K11[a]).sum()), 'later': int((S[lab][2][a] > K11[a]).sum()), 'earlier': int((S[lab][2][a] < K11[a]).sum())} for n, a in (('M', M), ('D', D), ('R', R))}
    T = pd.DataFrame({f'{n}_{lab}': K.map(lambda k: MONTH[k]) for lab, Ks in (('eleven', K11), ('seven', K7)) for n, K in ((n, Ks[a]) for n, a in (('M', M), ('D', D), ('R', R)))})
    for lab, V in (('eleven', V11), ('seven', V7)):
        x = 100 * (V[R] - V[D]); T[f'R_minus_D_{lab}'] = x.where(x.abs() > 1e-6, 0.0); T[f'contribution_{lab}'] = T[f'R_minus_D_{lab}'] * w
    T['change_of_contribution'] = T.contribution_seven - T.contribution_eleven; T = T.reset_index(); T.insert(1, 'market', T.unique_id.map(city)); T = T.drop(columns='unique_id')
    T.to_csv(RESULTS + 'model_sets_sales.csv', index=False, float_format='%.6f')
    J['change by sale'] = {'sales whose R - D differs between the sets': int((T.change_of_contribution.abs() > 1e-8).sum()), 'total': float(T.change_of_contribution.sum()),
                           'largest': [dict(market=x.market, season=int(x.season), change=float(x.change_of_contribution)) for x in T.loc[T.change_of_contribution.abs().sort_values(ascending=False).index[:8]].itertuples()],
                           'by season': {int(s): float(v) for s, v in T.groupby('season').change_of_contribution.sum().items()}}
    json.dump(J, open(RESULTS + 'model_sets.json', 'w'), indent=1)
    for lab in S:
        print(lab, {c: (round(o['mean'], 2), [round(v, 2) for v in o['ci90']], o['sales that differ']) for c, o in J['contrasts'][lab].items()}, {k: round(v, 4) for k, v in J['scores'][lab].items()})
    for c, o in J['seven less eleven'].items():
        print('seven less eleven,', c, round(o['mean'], 2), [round(v, 2) for v in o['ci90']], {s: round(v, 2) for s, v in o['by_season'].items() if v})
    print(J['sales that change']); print({k: v for k, v in J['change by sale'].items() if k != 'by season'})
    print(T[(T.change_of_contribution.abs() > 1e-8) | T.season.isin(FULL_YEARS)].round(2).to_string(index=False))


if __name__ == '__main__':
    main()

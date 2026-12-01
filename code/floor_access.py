"""
Exploratory (not in the analysis plan; added in v1.11): are the support price and the full forecast substitutes?

The sell-or-hold analysis is rerun for a farmer who can sell at the support price at harvest: the farmer receives
max(market price, support price) in May and June (the main procurement months), and the forecasts of those months are floored
at the support price in the same way. Everything else is as in the main analysis (rule B, gamma 2, base costs, primary panel,
seasons 2013-2025). 2024 is counterfactual: it treats the announced Rs3,900 as if Punjab had bought at it; 2025 had no support
price, so nothing changes. A second variant gives access in May only.

Reported: pooled certainty-equivalent gains by model, form and scenario (the 'none' scenario must reproduce the paper exactly),
the gap between probabilistic and point advice by season, its mean, mean absolute value and one-sided sign-flip p-value, the
M5 - SARIMA gap (H6) and the share of market-seasons in which the two forms of advice choose the same month.

Output: results/floor_access_decisions.csv, results/floor_access.json
"""
import json

import numpy as np
import pandas as pd

import decisions_v3 as DV
import score_benchmark as SB
from paths import COMPILED, RESULTS

G = 2
spread, LAM = DV.COSTS['base']
MODELS = ['ens+R', 'ens', 'm5', 'm5+R', 'sarima', 'sarima+R', 'm0', 'ecm']
SCEN = {'none': (), 'access_mayjun': (0, 1), 'access_may': (0,)}
SP = pd.read_csv(COMPILED + 'support_prices.csv').set_index('harvest_year')
L_of = {int(y): float(v) for y, v in SP.support_price_rs40.items() if not np.isnan(v)}


def run(R, Fq, form, r, Lr, kF):
    """Rule B with access to the support price (ratio Lr to the May price) in months kF; Lr = None or kF = () is the paper's rule."""
    dist = {km: (np.exp(Fq[km][:, 9:10]) if form == 'point' else np.exp(DV.to100(Fq[km]))) for km in Fq}
    Rr = R.astype(float).copy()
    if Lr is not None:
        for k in kF:
            Rr[k] = max(R[k], Lr)
    val = lambda Rk, k: DV.value(Rk, k, r, LAM)
    for km in range(9):
        if km == 8:
            return val(Rr[8], 8), 8
        now = DV.u(np.array([val(Rr[km], km)]), G).mean()
        best = -np.inf
        for k in range(km + 1, 9):
            Rk = R[km] * dist[km][k - km - 1]
            if Lr is not None and k in kF:
                Rk = np.maximum(Rk, Lr)
            best = max(best, DV.u(val(Rk, k), G).mean())
        if now >= best:
            return val(Rr[km], km), km
    raise RuntimeError


D, price, pol = DV.load()
D = D[D.unique_id.isin(SB.PRIMARY) & D.model.isin(MODELS)]
cases = DV.build_cases(D, price)
rows = []
for (m, uid, s), (R, Fq) in cases.items():
    if not 2013 <= s <= 2025:
        continue
    r = pol.get(pd.Period(f'{s}-05', 'M')) + spread
    Lr = L_of[s] / price[(uid, pd.Period(f'{s}-05', 'M'))] if s in L_of else None
    for scen, kF in SCEN.items():
        for form in ('point', 'prob'):
            V, k = run(R, Fq, form, r, Lr, kF)
            rows.append((scen, m, form, uid, s, V, k, np.nan if Lr is None else Lr))
X = pd.DataFrame(rows, columns=['scen', 'model', 'form', 'unique_id', 'season', 'V', 'k', 'Lr'])
X.to_csv(RESULTS + 'floor_access_decisions.csv', index=False, float_format='%.10g')

ce = lambda v: 100 * (DV.u_inv(DV.u(np.asarray(v, float), G).mean(), G) - 1)
ref = pd.read_csv(RESULTS + 'decisions_v3_summary.csv')
ref = ref[(ref.tier == 'primary') & (ref.gamma == 2) & (ref.costs == 'base') & (ref.rule == 'B')].set_index(['model', 'form']).ce_gain_pct
pooled = X.groupby(['scen', 'model', 'form']).V.apply(ce)
for m in MODELS:
    for f in ('point', 'prob'):
        assert abs(pooled[('none', m, f)] - ref[(m, f)]) < 1e-9, (m, f)      # the 'none' scenario is the paper's analysis
sce = X.groupby(['scen', 'model', 'form', 'season']).V.apply(ce)


def r_(x, d=6):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


K = {'scenarios': {k: list(v) for k, v in SCEN.items()}, 'pooled': {}, 'gap': {}, 'h6': {}, 'same_month': {}, 'access_value': {}}
for scen in SCEN:
    K['pooled'][scen] = {f'{m}|{f}': r_(pooled[(scen, m, f)]) for m in MODELS for f in ('point', 'prob')}
    for m in MODELS:
        x = (sce.loc[(scen, m, 'prob')] - sce.loc[(scen, m, 'point')]).dropna()
        K['gap'][f'{m}|{scen}'] = dict(by_season={int(s): r_(v) for s, v in x.items()}, mean=r_(x.mean()), mean_abs=r_(x.abs().mean()),
                                        p=r_(DV.signflip_p(x.to_numpy())), wins=int((x > 1e-9).sum()), losses=int((x < -1e-9).sum()))
        a = X[(X.scen == scen) & (X.model == m)].pivot_table(index=['unique_id', 'season'], columns='form', values='k')
        K['same_month'][f'{m}|{scen}'] = r_(100 * (a.point == a.prob).mean())
    for f in ('prob', 'point'):
        x = (sce.loc[(scen, 'm5', f)] - sce.loc[(scen, 'sarima', f)]).dropna()
        K['h6'][f'{scen}|{f}'] = dict(mean=r_(x.mean()), p=r_(DV.signflip_p(x.to_numpy())), wins=int((x > 1e-9).sum()), losses=int((x < -1e-9).sum()),
                                      by_season={int(s): r_(v) for s, v in x.items()})
for m in MODELS:
    for f in ('point', 'prob'):
        K['access_value'][f'{m}|{f}'] = r_(pooled[('access_mayjun', m, f)] - pooled[('none', m, f)])
# share of market-seasons in which the support price was above the May market price (where the floor binds at harvest)
mk = X[(X.scen == 'none') & (X.model == 'm5') & (X.form == 'prob')]
K['floor_above_may'] = {int(s): int((d.Lr > 1).sum()) for s, d in mk.groupby('season')}
K['n_market_seasons'] = int(len(mk))
json.dump(K, open(RESULTS + 'floor_access.json', 'w'), indent=1)

pd.set_option('display.width', 220)
print(pooled.unstack('scen').round(2).to_string())
for m in ['ens+R', 'm5', 'm5+R', 'sarima']:
    for scen in SCEN:
        g = K['gap'][f'{m}|{scen}']
        print(f"{m:8s} {scen:14s} mean {g['mean']:+.2f} |gap| {g['mean_abs']:.2f} p {g['p']:.3f} W/L {g['wins']}/{g['losses']}  same month {K['same_month'][f'{m}|{scen}']:.1f}%")
print('H6:', {k: (v['mean'], v['p']) for k, v in K['h6'].items()})
print('floor above May market price (market-seasons):', K['floor_above_may'])

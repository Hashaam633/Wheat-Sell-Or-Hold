"""
Exploratory (not in the analysis plan; added in v1.11): designing a price guarantee with the probabilistic forecasts.

Uses the forecasts without the floor from floor_forecasts.py (main: M5 without its floor, recalibrated; checks: SARIMA+R, ECM+R,
and the main model before recalibration). Lahore and Multan (Punjab). All money in rupees per 40 kg unless stated.

(1) Choosing the level of the 2027 support price. From the August 2026 forecast of the May 2027 price (h = 9), for support
    prices L from Rs3,500 to Rs5,750: chance the price falls below L, expected payment E[max(L - P, 0)] (the price support the
    government expects to pay per unit it buys; also per tonne), its transfer and insurance parts (as in support_price_value.py),
    the value to a farmer with CRRA risk aversion 1, 2, 4 (rise in the certainty equivalent of the May sale, in percent of the
    expected price; for gamma 2 also in rupees), and the value per rupee: value to the farmer (gamma 2) in rupees divided by the
    expected payment in rupees. Percentages are means of the two markets' percentages; rupee amounts are means of the two
    markets' rupee amounts, so the value per rupee is the ratio of the two rupee means.
(2) A guarantee set from the forecast, like the projected price of US revenue insurance but without futures: for each harvest
    2013-2026 (2025 included: the guarantee does not need a support price) and two origins, August (9 months ahead) and November
    (6 months ahead, at sowing), the guarantee is G = c x E[P], c = 0.70 ... 1.10, where E[P] is the forecast's expected May price.
    Fair premium = E[max(G - P, 0)] under the forecast; realized payout = max(G - P_May, 0). Loss ratio = sum of realized payouts /
    sum of premiums over the 28 market-harvests (1 = priced right on average; > 1 = premiums too low), also for 2013-2023 and
    2024-2026; value per rupee = sum of values to the farmer (gamma 2, in rupees) / sum of premiums.
(3) The support price that applied, expressed as a coverage level: L / E[P] at each origin.
Forecast distribution: 19 quantiles interpolated to 100 levels with linear tails (decisions_v3.to100), as everywhere else.

Output: results/support_price_design_rows.csv, results/support_price_design_levels.csv, results/support_price_design.json
"""
import json

import numpy as np
import pandas as pd

import floor_forecasts
from decisions_v3 import to100, u, u_inv
from floor_forecasts import PUNJAB, MAIN
from paths import COMPILED, RESULTS

B = RESULTS
CHECKS = ['sarima+R', 'ecm+R', 'm5_nofloor']
LEVELS = list(range(3500, 5751, 250))
COVER = (0.70, 0.80, 0.85, 0.90, 1.00, 1.10)
L2027 = 4500.0                                    # "illustrative" price for 2027, set on October 23, 2026 (The Nation)
ORIG = {'aug': lambda s: pd.Period(f'{s - 1}-08', 'M'), 'nov': lambda s: pd.Period(f'{s - 1}-11', 'M')}

FF = floor_forecasts.build()
FK, price, imputed = FF['FK'], FF['price'], FF['imputed']
SP = pd.read_csv(COMPILED + 'support_prices.csv').set_index('harvest_year')
L_of = {int(y): float(v) for y, v in SP.support_price_rs40.items() if not np.isnan(v)}
L_of[2027] = L2027


def ce(V, g):
    return u_inv(u(V, g).mean(), g)


def draws(m, a, o, h):
    q = FK.get((m, a, o, h)); pz = price.get((a, o))
    if q is None or pz is None or np.isnan(q).any():
        return None
    return pz * np.exp(to100(q)[0]), pz * np.exp(q[9])


def r_(x, d=6):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


# ---------------------------------------------------------------- (1) level of the 2027 support price
o26, h26 = pd.Period('2026-08', 'M'), 9
lev = []
for m in [MAIN] + CHECKS:
    for L in LEVELS:
        for a in PUNJAB:
            P, med = draws(m, a, o26, h26)
            EP = P.mean()
            rec = dict(model=m, L=L, city=a.split('_')[-1], EP=EP, p_below=100 * (P < L).mean(), point=100 * max(L - med, 0) / EP,
                       payment=100 * np.maximum(L - P, 0).mean() / EP, payment_rs=np.maximum(L - P, 0).mean(), transfer=100 * max(L - EP, 0) / EP)
            rec['insurance'] = rec['payment'] - rec['transfer']
            for g in (1, 2, 4):
                rec[f'ce{g}'] = 100 * (ce(np.maximum(P, L) / EP, g) - ce(P / EP, g))
            rec['value_rs'] = rec['ce2'] * EP / 100                       # value to a farmer with gamma 2, Rs per 40 kg
            lev.append(rec)
LV = pd.DataFrame(lev)
LV.to_csv(B + 'support_price_design_levels.csv', index=False, float_format='%.6g')
LA = LV.groupby(['model', 'L']).mean(numeric_only=True).reset_index()
LA['value_per_rupee'] = LA.value_rs / LA.payment_rs
LA['rs_per_tonne'] = 25 * LA.payment_rs                        # 1 tonne = 25 x 40 kg

# ---------------------------------------------------------------- (2) a guarantee set from the forecast
rows = []
for m in [MAIN] + CHECKS:
    for s in range(2013, 2028):
        for lead, orig in ORIG.items():
            o = orig(s); h = (pd.Period(f'{s}-05', 'M') - o).n
            for a in PUNJAB:
                d = draws(m, a, o, h)
                if d is None:
                    continue
                P, _ = d; EP = P.mean()
                may = pd.Period(f'{s}-05', 'M')
                pm = None if (a, may) in imputed else price.get((a, may))
                for c in COVER:
                    G = c * EP
                    rows.append(dict(model=m, lead=lead, season=s, city=a.split('_')[-1], c=c, EP=EP, G=G,
                                     prem=np.maximum(G - P, 0).mean(),
                                     value=EP * (ce(np.maximum(P, G) / EP, 2) - ce(P / EP, 2)),
                                     payout=(max(G - pm, 0) if pm is not None else np.nan), may_price=pm, L=L_of.get(s, np.nan)))
X = pd.DataFrame(rows)
X.to_csv(B + 'support_price_design_rows.csv', index=False, float_format='%.6g')

K = {'main_model': MAIN, 'levels': LEVELS, 'coverage': list(COVER), 'L2027': L2027, 'rebuild_max_abs_log_diff': FF['rebuild_err']}
K['levels2027'] = {m: {int(L): {k: r_(LA[(LA.model == m) & (LA.L == L)][k].iloc[0])
                                for k in ['EP', 'p_below', 'point', 'payment', 'payment_rs', 'rs_per_tonne', 'transfer', 'insurance', 'ce1', 'ce2', 'ce4', 'value_rs', 'value_per_rupee']}
                       for L in LEVELS} for m in [MAIN] + CHECKS}
E = X[(X.season <= 2026)].dropna(subset=['payout'])
cov = {}
for (m, lead), d in E.groupby(['model', 'lead']):
    cov[f'{m}|{lead}'] = {}
    for c, dc in d.groupby('c'):
        r1, rec = dc[dc.season <= 2023], dc[dc.season >= 2024]
        lr = lambda z: (z.payout.sum() / z.prem.sum()) if z.prem.sum() > 0 else np.nan
        cov[f'{m}|{lead}'][f'{c:.2f}'] = dict(
            n=int(len(dc)), n_pay=int((dc.payout > 0).sum()), prem_rs=r_(dc.prem.sum()), payout_rs=r_(dc.payout.sum()),
            loss_ratio=r_(lr(dc)), loss_ratio_r1=r_(lr(r1)), loss_ratio_2024_26=r_(lr(rec)),
            value_per_rupee=r_(dc.value.sum() / dc.prem.sum()) if dc.prem.sum() > 0 else None,
            prem_pct=r_(100 * (dc.prem / dc.EP).mean()), payout_pct=r_(100 * (dc.payout / dc.EP).mean()),
            payout_seasons=sorted({int(z) for z in dc[dc.payout > 0].season}))
K['guarantee'] = cov
# by harvest, main model, c = 0.85: premium and payout in percent of the expected price; the support price as a coverage level
G85 = X[(X.model == MAIN) & (np.isclose(X.c, 0.85))].groupby(['lead', 'season']).agg(EP=('EP', 'mean'), prem=('prem', 'mean'), payout=('payout', 'mean'), L=('L', 'mean')).reset_index()
K['by_season_085'] = {f'{lead}|{int(s)}': dict(EP=r_(ep), prem_pct=r_(100 * pr / ep), payout_pct=r_(100 * po / ep) if np.isfinite(po) else None,
                                               support_cover=r_(100 * L / ep) if np.isfinite(L) else None)
                      for lead, s, ep, pr, po, L in zip(G85.lead, G85.season, G85.EP, G85.prem, G85.payout, G85.L)}
sc = G85[np.isfinite(G85.L) & (G85.season <= 2026)]
K['support_cover_range'] = {lead: [r_(100 * (d.L / d.EP).min()), r_(100 * (d.L / d.EP).max())] for lead, d in sc.groupby('lead')}
json.dump(K, open(B + 'support_price_design.json', 'w'), indent=1)

pd.set_option('display.width', 220)
print('rebuild check:', FF['rebuild_err'])
print(LA[LA.model == MAIN][['L', 'p_below', 'payment', 'payment_rs', 'rs_per_tonne', 'insurance', 'ce2', 'value_rs', 'value_per_rupee']].round(2).to_string(index=False))
for key in [f'{MAIN}|aug', f'{MAIN}|nov', 'sarima+R|aug', 'ecm+R|aug', 'm5_nofloor|aug']:
    print('\n', key); print(pd.DataFrame(cov[key]).T[['n_pay', 'loss_ratio', 'loss_ratio_r1', 'loss_ratio_2024_26', 'value_per_rupee', 'prem_pct', 'payout_pct']].to_string())
print(K['support_cover_range'])

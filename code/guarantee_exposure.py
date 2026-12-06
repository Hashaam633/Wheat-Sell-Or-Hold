"""
Exploratory (added in v1.13 after an outside review): the guarantee of Section 8.3 measured at constant exposure.

support_price_design.py (frozen by the OSF registration of the prospective test, so not changed) sums premiums and payouts in
nominal rupees per 40 kg. Expected May prices in 2024-2026 were about 2.9 times those of 2013-2015 (computed below), so a sum
in nominal rupees gives the late, high-price harvests, which include the break years, about three times the weight of the
early ones. Here every
market-harvest is measured in percent of its own expected May price (constant exposure):
  loss ratio      = sum of payouts / sum of premiums, both in percent of the expected price (all harvests, 2013-2023, 2024-2026)
  value per rupee = sum of values to a farmer with gamma 2 / sum of premiums, both in percent of the expected price
The nominal-rupee versions from support_price_design.json are kept as *_rs, and recomputed here as a check. Every other field
(payouts, mean premium and payout in percent, payout seasons) is copied unchanged.
From v1.14 each ratio also has a 90% season-bootstrap range: 9,999 draws of 14 harvests (2013-2026) with replacement, the two
markets of a harvest drawn together; draws whose premiums sum to zero are left out (boot_defined_share says how many remain).
Also, for Table 19: the expected May 2027 price of each market seen from August 2026, and the price growth over the period.

Reads results/support_price_design_rows.csv, support_price_design_levels.csv and support_price_design.json.
Output: results/guarantee_exposure.json
"""
import json

import numpy as np
import pandas as pd

from paths import RESULTS

SD = json.load(open(RESULTS + 'support_price_design.json'))
X = pd.read_csv(RESULTS + 'support_price_design_rows.csv')
E = X[X.season <= 2026].dropna(subset=['payout']).copy()
E['prem_e'], E['payout_e'], E['value_e'] = E.prem / E.EP, E.payout / E.EP, E.value / E.EP


def r_(x, d=6):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


def ratio(num, den):
    return num.sum() / den.sum() if den.sum() > 0 else np.nan


SEAS = np.arange(2013, 2027)                                 # v1.14: harvests resampled for the bootstrap ranges
IDX = np.random.default_rng(2026).integers(0, len(SEAS), (9999, len(SEAS)))
K = {'basis': 'sums of premiums, payouts and values in percent of each market-harvest\'s expected May price', 'guarantee': {}}
for (m, lead), d in E.groupby(['model', 'lead']):
    key = f'{m}|{lead}'
    K['guarantee'][key] = {}
    for c, dc in d.groupby('c'):
        ck = f'{c:.2f}'
        old = SD['guarantee'][key][ck]
        r1, rec = dc[dc.season <= 2023], dc[dc.season >= 2024]
        # the nominal-rupee ratios of the frozen script, recomputed from its rows
        for nm, z in [('loss_ratio', dc), ('loss_ratio_r1', r1), ('loss_ratio_2024_26', rec)]:
            v = ratio(z.payout, z.prem)
            assert (old[nm] is None and not np.isfinite(v)) or abs(old[nm] - v) <= 1e-5 * max(1.0, abs(v)), (key, ck, nm)   # rows are stored to 6 significant digits
        new = dict(old)
        new.update(loss_ratio=r_(ratio(dc.payout_e, dc.prem_e)), loss_ratio_r1=r_(ratio(r1.payout_e, r1.prem_e)),
                   loss_ratio_2024_26=r_(ratio(rec.payout_e, rec.prem_e)),
                   value_per_rupee=r_(ratio(dc.value_e, dc.prem_e)),
                   loss_ratio_rs=old['loss_ratio'], loss_ratio_rs_r1=old['loss_ratio_r1'], loss_ratio_rs_2024_26=old['loss_ratio_2024_26'],
                   value_per_rupee_rs=old['value_per_rupee'])
        # v1.14: 90% season-bootstrap range, both markets of a harvest drawn together (B draws of 14 harvests, 2013-2026)
        S_ = dc.groupby('season')[['prem_e', 'payout_e', 'value_e']].sum().reindex(SEAS, fill_value=0.0)
        Pb, Qb, Vb = (S_[col].to_numpy()[IDX].sum(1) for col in ['prem_e', 'payout_e', 'value_e'])
        ok = Pb > 0
        lr_b, vp_b = Qb[ok] / Pb[ok], Vb[ok] / Pb[ok]
        pc = lambda x, q: np.percentile(x, q) if len(x) else None
        new.update(loss_ratio_p05=r_(pc(lr_b, 5)), loss_ratio_p95=r_(pc(lr_b, 95)),
                   loss_ratio_share_above1=r_((lr_b > 1).mean() if len(lr_b) else None), loss_ratio_share_zero=r_((lr_b == 0).mean() if len(lr_b) else None),
                   value_per_rupee_p05=r_(pc(vp_b, 5)), value_per_rupee_p95=r_(pc(vp_b, 95)),
                   boot_defined_share=r_(ok.mean()))
        K['guarantee'][key][ck] = new

# price growth over the period: mean expected May price (main model, November) in 2024-2026 against 2013-2015
mm = E[(E.model == SD['main_model']) & (E.lead == 'nov') & np.isclose(E.c, 0.85)]
K['ep_growth_2024_26_vs_2013_15'] = r_(mm[mm.season >= 2024].EP.mean() / mm[mm.season <= 2015].EP.mean())
# expected May 2027 price of each market, seen from August 2026 (main model), for Table 19
LV = pd.read_csv(RESULTS + 'support_price_design_levels.csv')
lv = LV[(LV.model == SD['main_model']) & (LV.L == 4500)]
K['ep2027_by_city'] = {c: r_(v, 2) for c, v in zip(lv.city, lv.EP)}
json.dump(K, open(RESULTS + 'guarantee_exposure.json', 'w'), indent=1)

pd.set_option('display.width', 200)
for key in [f"{SD['main_model']}|nov", f"{SD['main_model']}|aug", 'sarima+R|nov', 'ecm+R|nov', 'm5_nofloor|nov']:
    print(key)
    print(pd.DataFrame(K['guarantee'][key]).T[['n_pay', 'prem_pct', 'payout_pct', 'loss_ratio', 'loss_ratio_rs', 'loss_ratio_r1', 'loss_ratio_2024_26', 'value_per_rupee', 'value_per_rupee_rs']].to_string())
print('price growth', K['ep_growth_2024_26_vs_2013_15'], 'EP 2027 by city', K['ep2027_by_city'])

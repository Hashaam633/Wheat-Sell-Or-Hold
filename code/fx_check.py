"""
Exploratory data check (added in v1.14): is the Kaggle USD/PKR series, used for the exchange rate before July 2015, in line
with official rates?

1. Overlap with the State Bank of Pakistan series used from July 2015 (monthly means of daily rates; the SBP monthly means are
   those in data/derived/monthly_panel.csv): July 2015 to November 2023, where the Kaggle file ends.
2. Before July 2015: annual means of the Kaggle monthly means against the official annual averages in the World Bank's World
   Development Indicators (PA.NUS.FCRF, from the IMF's International Financial Statistics), 2006-2015
   (data/compiled/wdi_official_fx_pak.csv).
Monthly means are formed exactly as in build_monthly_panel.py. Output: results/fx_check.json
"""
import json

import numpy as np
import pandas as pd

from paths import RAW, COMPILED, DERIVED, RESULTS

kg = pd.read_csv(RAW + 'USD_To_PKR_1992_kaggle.csv', encoding='utf-8-sig')
kg.columns = [c.strip() for c in kg.columns]
kg['date'] = pd.to_datetime(kg['Date'].str.strip(), format='%d/%m/%Y')
kg['Rate'] = pd.to_numeric(kg['Rate'], errors='coerce')
kg['ym'] = kg.date.dt.to_period('M')
km = kg.groupby('ym').Rate.mean()

MP = pd.read_csv(DERIVED + 'monthly_panel.csv'); MP['ym'] = pd.PeriodIndex(MP['month'], freq='M')
sbp = MP[MP.fx_source == 'SBP'].set_index('ym').fx_avg.dropna()
j = pd.concat([km, sbp], axis=1, keys=['kaggle', 'sbp']).dropna()
d = 100 * (j.kaggle / j.sbp - 1)

W = pd.read_csv(COMPILED + 'wdi_official_fx_pak.csv')
ka = km[(km.index.year >= 2006) & (km.index.year <= 2015)]
ka = ka.groupby(ka.index.year).mean()
a = pd.DataFrame({'kaggle': ka, 'wdi': W.set_index('year').official_fx_pkr_per_usd})
a['diff_pct'] = 100 * (a.kaggle / a.wdi - 1)


def r_(x, k=4):
    return round(float(x), k)


K = {'overlap_sbp': dict(first=str(j.index.min()), last=str(j.index.max()), months=int(len(j)), mean_diff_pct=r_(d.mean()),
                         mean_abs_diff_pct=r_(d.abs().mean()), max_abs_diff_pct=r_(d.abs().max()), month_of_max=str(d.abs().idxmax()),
                         months_within_0_5pct=int((d.abs() <= 0.5).sum())),
     'annual_wdi': dict(years=[int(y) for y in a.index], diff_pct={int(y): r_(v) for y, v in a.diff_pct.items()},
                        max_abs_diff_pct=r_(a.diff_pct.abs().max()), mean_abs_diff_pct=r_(a.diff_pct.abs().mean()))}
json.dump(K, open(RESULTS + 'fx_check.json', 'w'), indent=1)
print(json.dumps(K, indent=1))

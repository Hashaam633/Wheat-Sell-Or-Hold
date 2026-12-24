"""
Exploratory (added in v1.23; defined in docs/analysis_spec_v1.23.md, part 10): the gap to the world price in every harvest, next to what M5 did
with it and what it earned.

For each season 2013-2025, over the markets of the primary panel:
  gap        log domestic price in May minus log world price in rupees of the month before, minus its average up to April of that season (the number
             that M5 multiplies with its pull; results/m5_fx_may_gap.csv), as a percentage. Negative: domestic wheat is cheap for that market.
             plain_gap is the gap itself, without taking its average off
  sales      market-seasons in which M5 and SARIMA sold in different months (whole distribution, rule B, gamma 2, base costs); later, earlier
  gain       M5 minus SARIMA, seasonal certainty equivalent in points of the May price (hypothesis H6)
Rank correlation of the size and of the sign of the gap with the gain, with and without 2022 and 2025. A description of 13 numbers, no test.
Outputs: results/gap_by_harvest.csv, results/gap_by_harvest.json
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import decisions_v3 as DV
from paths import RESULTS

G = 2


def main():
    g = pd.read_csv(RESULTS + 'm5_fx_may_gap.csv'); assert len(g) == 60
    B = pd.read_csv(RESULTS + 'decisions_v3_rows.csv.gz'); B = B[(B.costs == 'base') & (B.rule == 'B') & (B.kbar == 8) & (B.form == 'prob') & (B.gamma == G) & B.unique_id.isin(DV.PRIMARY) & B.season.between(2013, 2025)]
    a, b = [B[B.model == m].set_index(['season', 'unique_id'])[['V', 'k']].sort_index() for m in ('m5', 'sarima')]; assert a.index.equals(b.index) and len(a) == 60
    ce = lambda d: d.V.groupby(level=0).apply(lambda v: 100 * DV.u_inv(DV.u(v.to_numpy(float), G).mean(), G)); dk = a.k - b.k
    T = pd.DataFrame({'markets': a.groupby(level=0).size(), 'gap_log': g.groupby('season').gap_dev.mean(), 'lowest_gap_log': g.groupby('season').gap_dev.min(), 'highest_gap_log': g.groupby('season').gap_dev.max(),
                      'different_months': (dk != 0).groupby(level=0).sum(), 'm5_later': (dk > 0).groupby(level=0).sum(), 'm5_earlier': (dk < 0).groupby(level=0).sum(), 'gain': ce(a) - ce(b), 'gain_mean_value': (100 * (a.V - b.V)).groupby(level=0).mean()})
    T['gain'] = T.gain.where(T.gain.abs() > 1e-6, 0.0); T['gap_pct'] = 100 * (np.exp(T.gap_log) - 1)
    m = pd.read_csv(RESULTS + 'm5_beta.csv').set_index(['unique_id', 'year']).gap_mean; g['plain'] = g.gap_dev + [m[(u, s)] for u, s in zip(g.unique_id, g.season)]      # log domestic minus log world price
    T['plain_gap_pct'] = 100 * (np.exp(g.groupby('season').plain.mean()) - 1); T['plain_gap_punjab_pct'] = 100 * (np.exp(g[g.unique_id.isin(['wfp_wheat_Lahore', 'wfp_wheat_Multan'])].groupby('season').plain.mean()) - 1)
    S = pd.read_csv(RESULTS + 'season_table.csv'); h6 = S[(S.tier == 'primary') & (S.contrast == 'H6')].set_index('season').diff_pp; assert np.allclose(T.gain, h6.reindex(T.index), atol=1e-4)
    T.to_csv(RESULTS + 'gap_by_harvest.csv', index_label='season', float_format='%.6f')
    J = {'mean_gain': float(T.gain.mean()), 'mean_gain_without_2022_and_2025': float(T.gain.drop([2022, 2025]).mean()), 'changed_sales': int(T.different_months.sum()), 'changed_sales_in_2022_and_2025': int(T.different_months.loc[[2022, 2025]].sum())}
    for lab, d in (('all', T), ('without 2022 and 2025', T.drop([2022, 2025]))):
        J[f'rank correlation of gap and gain, {lab}'] = float(spearmanr(d.gap_log, d.gain).statistic); J[f'rank correlation of size of the gap and gain, {lab}'] = float(spearmanr(d.gap_log.abs(), d.gain).statistic)
    for lab, d in (('gap below -10 percent', T[T.gap_pct < -10]), ('gap within 10 percent', T[T.gap_pct.abs() <= 10]), ('gap above +10 percent', T[T.gap_pct > 10])):
        J[lab] = {'seasons': [int(s) for s in d.index], 'mean_gain': float(d.gain.mean()), 'better': int((d.gain > 0).sum()), 'worse': int((d.gain < 0).sum()), 'm5_later': int(d.m5_later.sum()), 'm5_earlier': int(d.m5_earlier.sum())}
    json.dump(J, open(RESULTS + 'gap_by_harvest.json', 'w'), indent=1); print(T.round(3).to_string()); print(json.dumps(J, indent=1))


if __name__ == '__main__':
    main()

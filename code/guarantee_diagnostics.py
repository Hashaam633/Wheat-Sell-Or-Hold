"""
Exploratory (added in v1.22; defined in docs/analysis_spec_v1.22.md, part 6, before it was run): what drives the ranking of the
payment forecasts of guarantee_payment_errors.py (Table 8)?

  - the August forecasts on the 24 city-harvests that both strikes share (2026 had no known floor in August 2025)
  - mean absolute error, bias, errors divided by the strike, and how often each forecast is the closer one
  - which harvests carry the squared error, and the error without one harvest
  - a payment forecast from the median plus recent errors (the errors of the same model from origins in the 36 months before the
    forecast, pooled over the five primary markets, centered by their median), next to the model's own distribution
Main model of Section 8 (M5 without its floor, recalibrated), Lahore and Multan. Every mark is a hypothetical shortfall max(K - P, 0) under
full access to the guarantee, not a payment that was made.
Outputs: results/guarantee_diagnostics.json, results/guarantee_diagnostics_rows.csv
"""
import json

import numpy as np
import pandas as pd

import floor_forecasts
from decisions_v3 import QL, to100
from floor_forecasts import MAIN, PUNJAB, SERIES
from paths import RESULTS

METHODS = ['dist', 'recent', 'median', 'mean', 'zero', 'past']
LEAD_H = {'aug': 9, 'nov': 6, 'apr': 1}


def main():
    X = pd.read_csv(RESULTS + 'guarantee_payment_errors_rows.csv'); X = X[(X.model == MAIN) & X.unique_id.isin(PUNJAB)].copy()
    FF = floor_forecasts.build(); FK, price, imputed = FF['FK'], FF['price'], FF['imputed']
    # errors of the raw model (recalibration keeps the median), by horizon
    err = {h: [] for h in LEAD_H.values()}
    for (m, a, o, h), q in FK.items():
        if m == MAIN and h in err and a in SERIES and (a, o) in price and (a, o + h) in price and (a, o) not in imputed and (a, o + h) not in imputed and not np.isnan(q).any():
            err[h].append((o, o + h, np.log(price[(a, o + h)] / price[(a, o)]) - q[9]))
    rec, prob = [], []
    for z in X.itertuples():
        o, h = pd.Period(z.origin, 'M'), LEAD_H[z.lead]; e = np.array([x for a, t, x in err[h] if t <= o and a > o - 36])
        assert len(e) >= 30
        q = np.quantile(e - np.median(e), QL) + FK[(MAIN, z.unique_id, o, h)][9]; P = price[(z.unique_id, o)] * np.exp(to100(q)[0])
        rec.append(float(np.maximum(z.K - P, 0).mean())); prob.append(float((P < z.K).mean()))
    X['recent'], X['p_recent'] = rec, prob

    def summary(d):
        r = {'n': len(d), 'harvests': int(d.season.nunique()), 'positive': int((d.y > 0).sum()), 'rows': [f"{u.split('_')[-1]} {s}" for u, s in zip(d.unique_id, d.season)]}
        for m in METHODS:
            e = d[m] - d.y; sq = (e ** 2).groupby(d.season).sum()
            r[m] = dict(rmse=float(np.sqrt((e ** 2).mean())), mae=float(e.abs().mean()), bias=float(e.mean()), rmse_pct_of_strike=100 * float(np.sqrt(((e / d.K) ** 2).mean())),
                        top_harvests={int(s): 100 * float(v / sq.sum()) for s, v in sq.sort_index(ascending=False).sort_values(ascending=False, kind='stable').head(3).items()} if sq.sum() > 0 else {})
            r[m]['rmse_without_one_harvest'] = {int(s): float(np.sqrt((e[d.season != s] ** 2).mean())) for s in sorted(d.season.unique())}
        a, b = (d.dist - d.y).abs(), (d['median'] - d.y).abs(); r['dist_vs_median_closer'] = dict(dist=int((a < b - 1e-9).sum()), tie=int(((a - b).abs() <= 1e-9).sum()), median=int((a > b + 1e-9).sum()))
        r['brier'] = dict(dist=float(((d.p - d.below) ** 2).mean()), recent=float(((d.p_recent - d.below) ** 2).mean()), past=float(((d.p_past - d.below) ** 2).mean()))
        return r
    J = {f'{k}|{l}': summary(d) for (k, l), d in X.groupby(['strike', 'lead'])}
    common = set(zip(X[(X.strike == 'known') & (X.lead == 'aug')].unique_id, X[(X.strike == 'known') & (X.lead == 'aug')].season))
    d = X[(X.strike == 'final') & (X.lead == 'aug')]; J['final|aug, 24 shared rows'] = summary(d[[k in common for k in zip(d.unique_id, d.season)]])
    assert J['final|aug, 24 shared rows']['rows'] == J['known|aug']['rows'] and len(common) == 24
    X.to_csv(RESULTS + 'guarantee_diagnostics_rows.csv', index=False, float_format='%.6g'); json.dump(J, open(RESULTS + 'guarantee_diagnostics.json', 'w'), indent=1)
    for k, r in J.items():
        print(f"== {k}: n {r['n']}, {r['positive']} positive; closer: {r['dist_vs_median_closer']}; Brier { {a: round(b, 3) for a, b in r['brier'].items()} }")
        print(pd.DataFrame({m: {c: r[m][c] for c in ('rmse', 'mae', 'bias', 'rmse_pct_of_strike')} for m in METHODS}).round(2).to_string())
        print('   shares of squared error:', {m: {s: round(v, 1) for s, v in r[m]['top_harvests'].items()} for m in ('dist', 'median', 'zero')}, '| without 2024:', {m: round(r[m]['rmse_without_one_harvest'].get(2024, np.nan), 1) for m in ('dist', 'median')})


if __name__ == '__main__':
    main()

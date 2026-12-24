"""
Exploratory (added in v1.23; defined in docs/analysis_spec_v1.23.md, part 9): the payment of a price guarantee in three parts.

The payment max(F - P, 0) of a guarantee at the floor F is a chance (P < F) times a size (the mean of F - P when P < F). Table 8 of the paper scores
the expected payment, their product. Here each part is scored alone: M5 without its floor (recalibrated) and its median plus recent errors, Lahore
and Multan, the final floor, forecasts made in August, November and April.
  (a) chance     mean forecast against the frequency, Brier score, and the Brier score of a constant forecast equal to the frequency
  (b) size       only the city-harvests with a shortfall: forecast size against actual size (means, RMSE); a forecast that gives a
                 shortfall no chance at all has no size and is counted apart
  (c) payment    the product: means and RMSE, also without the harvest that adds most to the squared error
Every payment is hypothetical: a farmer with full access to the support price, against the May price of the harvest.
Input : results/guarantee_diagnostics_rows.csv (guarantee_diagnostics.py)
Output: results/guarantee_parts.json
"""
import json

import numpy as np
import pandas as pd

from paths import RESULTS

FORECASTS = {'distribution': ('dist', 'p'), 'recent errors': ('recent', 'p_recent')}


def rmse(e):
    return float(np.sqrt((e ** 2).mean()))


def main():
    X = pd.read_csv(RESULTS + 'guarantee_diagnostics_rows.csv'); X = X[X.strike == 'final']; J = {}
    for lead, d in X.groupby('lead'):
        hit = d[d.y > 0]; f = float((d.y > 0).mean()); assert ((d.y > 0) == (d.below > 0)).all()
        o = J[lead] = {'city_harvests': len(d), 'harvests': int(d.season.nunique()), 'shortfalls': len(hit), 'frequency': f, 'brier_constant': f * (1 - f), 'actual_size': float(hit.y.mean()), 'actual_payment': float(d.y.mean())}
        for lab, (pay, p) in FORECASTS.items():
            some = hit[p] > 0; size, real = (hit[pay] / hit[p])[some], hit.y[some]                        # no size when the forecast saw no chance at all
            e = d[pay] - d.y; sq = (e ** 2).groupby(d.season).sum(); top = int(sq.idxmax())
            o[lab] = {'mean_chance': float(d[p].mean()), 'brier': float(((d[p] - (d.y > 0)) ** 2).mean()), 'mean_chance_when_it_fell_short': float(hit[p].mean()), 'mean_chance_otherwise': float(d[p][d.y <= 0].mean()),
                      'shortfalls_with_a_size': int(some.sum()), 'mean_size': float(size.mean()), 'actual_size_of_these': float(real.mean()), 'size_rmse': rmse(size - real), 'mean_payment': float(d[pay].mean()), 'payment_rmse': rmse(e), 'largest_harvest': top, 'share_of_squared_error_pct': 100 * float(sq.max() / sq.sum()), 'payment_rmse_without_it': rmse(e[d.season != top])}
        o['size_rmse_of_the_actual_mean'] = rmse(hit.y - hit.y.mean()); o['payment_rmse_of_zero'] = rmse(d.y)
    json.dump(J, open(RESULTS + 'guarantee_parts.json', 'w'), indent=1); print(json.dumps(J, indent=1))


if __name__ == '__main__':
    main()

"""
Exploratory (added in v1.18, after an outside review of v1.17): every season-level difference behind H1 and H6, and the
validation panel without the 2024 season.

H1 and H6 are tested on 13 season-level differences (Section 6.6 of the paper). This script lists all 13 for
  H1 (CE)       ensemble+R, probabilistic minus point advice, markets combined through the certainty equivalent
  H1 (plan)     the same, in the plan's literal reading: mean realised value over the markets of the season
  H6            M5 minus SARIMA, probabilistic advice, markets combined through the certainty equivalent
(rule B, gamma 2, base costs, primary panel, seasons 2013-2025) and summarises them: mean, median, the range of the mean
when any one season or any two seasons are left out, the number of nonzero differences, ties (exact zeros), seasons better /
worse, and the exact one-sided sign-flip p-value (as in decisions_v3.py).

Validation panel (official wholesale prices, seasons 2013-2024): the 2024-25 row of the official table had to be divided by
2.5 (Section S2 of the paper), and it covers July 2024 - June 2025, i.e. the months of the 2024 season after June 2024.
The same contrasts are therefore also given without the 2024 season, which removes every decision that used the corrected row.
Input : results/decisions_v3_rows.csv.gz
Output: results/season_table.csv (one row per contrast and season), results/season_table.json
"""
import itertools
import json

import numpy as np
import pandas as pd

from decisions_v3 import u, u_inv, signflip_p
from paths import RESULTS

B = RESULTS
X = pd.read_csv(B + 'decisions_v3_rows.csv.gz')
X = X[(X.gamma == 2) & (X.costs == 'base') & (X.rule == 'B') & (X.kbar == 8) & X.season.between(2013, 2025)]


def season_ce(d, g=2):
    return d.groupby('season').V.apply(lambda v: u_inv(u(v.to_numpy(), g).mean(), g) - 1)


def contrasts(tier):
    d = X[X.tier == tier]
    ce = lambda m, f: season_ce(d[(d.model == m) & (d.form == f)])
    mv = lambda m, f: d[(d.model == m) & (d.form == f)].groupby('season').V.mean() - 1
    return {'H1 (CE)': 100 * (ce('ens+R', 'prob') - ce('ens+R', 'point')),
            'H1 (plan)': 100 * (mv('ens+R', 'prob') - mv('ens+R', 'point')),
            'H6': 100 * (ce('m5', 'prob') - ce('sarima', 'prob'))}


def summary(x):
    x = x.dropna(); v = x.to_numpy(); n = len(v)
    loo = [np.delete(v, i).mean() for i in range(n)]
    l2o = [np.delete(v, list(c)).mean() for c in itertools.combinations(range(n), 2)]
    i_lo, i_hi = int(np.argmin(loo)), int(np.argmax(loo))
    return dict(seasons=n, mean=float(v.mean()), median=float(np.median(v)),
                loo_min=float(min(loo)), loo_min_without=int(x.index[i_lo]), loo_max=float(max(loo)), loo_max_without=int(x.index[i_hi]),
                l2o_min=float(min(l2o)), l2o_max=float(max(l2o)),
                nonzero=int((np.abs(v) > 1e-9).sum()), ties=int((np.abs(v) <= 1e-9).sum()),
                better=int((v > 1e-9).sum()), worse=int((v < -1e-9).sum()), p_one_sided=signflip_p(v),
                by_season={int(k): float(val) for k, val in x.items()})


if __name__ == '__main__':
    rows, J = [], {}
    for tier in ['primary', 'validation']:
        C = contrasts(tier)
        J[tier] = {}
        for name, x in C.items():
            J[tier][name] = summary(x)
            if tier == 'validation':
                J[tier][name + ' without 2024'] = summary(x.drop(2024, errors='ignore'))
            for s, val in x.dropna().items():
                rows.append((tier, name, int(s), float(val)))
    T = pd.DataFrame(rows, columns=['tier', 'contrast', 'season', 'diff_pp'])
    T.to_csv(B + 'season_table.csv', index=False, float_format='%.8f')

    # checks against the stored tests (primary_test.csv, tier_tests.csv, loso.csv)
    PT = pd.read_csv(B + 'primary_test.csv').set_index('test')
    assert abs(J['primary']['H1 (CE)']['mean'] - PT.loc['H1 primary: ens+R prob vs point, gamma 2, rule B', 'mean_diff_pp']) < 1e-6
    assert abs(J['primary']['H6']['mean'] - PT.loc['H6: M5 vs SARIMA (prob), gamma 2, rule B', 'mean_diff_pp']) < 1e-6
    TT = pd.read_csv(B + 'tier_tests.csv').set_index(['tier', 'contrast'])
    for tier in ['primary', 'validation']:
        for name, key in [('H1 (CE)', 'H1: ens+R prob - point'), ('H1 (plan)', 'H1 literal: ens+R prob - point (mean realised V)'),
                          ('H6', 'H6: M5 - SARIMA (prob)')]:
            r = TT.loc[(tier, key)]
            assert abs(J[tier][name]['mean'] - r.mean_diff_pp) < 1e-6, (tier, name)
            assert abs(J[tier][name]['p_one_sided'] - r.p_one_sided) < 1e-9, (tier, name)
            assert J[tier][name]['nonzero'] == r.n_nonzero, (tier, name)
            if tier == 'validation':
                assert abs(J[tier][name + ' without 2024']['mean'] - r.without_2024) < 1e-6, (tier, name)
    L = pd.read_csv(B + 'loso.csv')
    for name, q in [('H1 (CE)', 'H1 gap (ens+R prob - point), pp'), ('H1 (plan)', 'H1 literal gap, pp')]:
        l = L[(L.quantity == q) & (L.left_out != 'none')].value
        assert abs(l.min() - J['primary'][name]['loo_min']) < 1e-6 and abs(l.max() - J['primary'][name]['loo_max']) < 1e-6, name
    json.dump(J, open(B + 'season_table.json', 'w'), indent=1)

    pd.set_option('display.width', 220)
    W = T[T.tier == 'primary'].pivot(index='season', columns='contrast', values='diff_pp')
    print(W.round(2).to_string())
    for tier in J:
        for name, s in J[tier].items():
            print(f"{tier:10s} {name:22s} mean {s['mean']:+.2f} median {s['median']:+.2f} LOO [{s['loo_min']:+.2f} (w/o {s['loo_min_without']}), "
                  f"{s['loo_max']:+.2f} (w/o {s['loo_max_without']})] L2O [{s['l2o_min']:+.2f}, {s['l2o_max']:+.2f}] nonzero {s['nonzero']} "
                  f"ties {s['ties']} +{s['better']}/-{s['worse']} p {s['p_one_sided']:.3f}")

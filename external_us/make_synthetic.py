"""
Made-up data for testing the code of the U.S. test before registration: a Quick Stats look-alike and a FEDFUNDS look-alike.
Each crop's prices follow a random walk with changing volatility, partly shared across crops, a harvest-low seasonal pattern and
state noise; no real price is used. Usage: python external_us/make_synthetic.py <folder> <seed> [states per crop]
"""
import os
import sys

import numpy as np
import pandas as pd

from us_config import CROPS, HARVEST_END, ITEMS, MONTHS

SOME = {'wheat': ['KANSAS', 'OKLAHOMA', 'MONTANA', 'IDAHO'], 'corn': ['IOWA', 'ILLINOIS', 'OHIO', 'NEBRASKA'], 'soybeans': ['IOWA', 'ILLINOIS', 'NORTH CAROLINA', 'OHIO']}


def main(folder, seed, n_states=None):
    rng = np.random.default_rng(seed); os.makedirs(folder, exist_ok=True)
    months = pd.period_range('1975-01', '2026-10', freq='M'); n = len(months); mon = np.array([m.month for m in months])
    shared = rng.standard_normal(n); rows = []
    for crop, p0 in zip(CROPS, (3.5, 2.5, 6.5)):
        vol = np.empty(n); vol[0] = 0.05
        for t in range(1, n):
            vol[t] = np.exp(0.9 * np.log(vol[t - 1]) + 0.1 * np.log(0.05) + 0.15 * rng.standard_normal())
        walk = np.log(p0) + np.cumsum(vol * (0.6 * shared + 0.8 * rng.standard_normal(n)))
        low = min(m for m in HARVEST_END[crop].values()) + 1
        seas = -0.03 * np.cos(2 * np.pi * (mon - low) / 12)              # lowest around harvest
        for j, st in enumerate((SOME[crop] if n_states else list(HARVEST_END[crop]))[: int(n_states) if n_states else None]):
            e = np.zeros(n)
            for t in range(1, n):
                e[t] = 0.85 * e[t - 1] + 0.012 * rng.standard_normal()
            y = np.exp(walk + seas + rng.normal(0, 0.06) + e)
            for t, m in enumerate(months):
                v = f'{y[t]:.2f}'
                if j == 1 and 100 <= t < 102: v = '(D)'                 # a short gap: the state stays, the months are carried forward
                if j == 3 and 200 <= t < 206: continue                  # a long gap: the state is dropped by the rule
                rows.append(('SURVEY', m.year, MONTHS[m.month - 1], 'STATE', st, ITEMS[crop], 'TOTAL', v))
    D = pd.DataFrame(rows, columns=['Program', 'Year', 'Period', 'Geo Level', 'State', 'Data Item', 'Domain', 'Value'])
    for crop in CROPS:                                                  # one file per crop, like the real downloads
        D[D['Data Item'] == ITEMS[crop]].to_csv(os.path.join(folder, f'nass_prices_received_{crop}.csv'), index=False)
    ff = np.clip(4.5 + np.cumsum(rng.normal(0, 0.25, n)), 0.1, 15)
    pd.DataFrame({'observation_date': [f'{m}-01' for m in months], 'FEDFUNDS': ff.round(2)}).to_csv(os.path.join(folder, 'fedfunds.csv'), index=False)
    print(f'{len(rows)} rows written to {folder}')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)

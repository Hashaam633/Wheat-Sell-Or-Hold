"""
Made-up data for trying the second test before its registration: files that look like the four exports of Quick Stats and like FEDFUNDS. No real price is used.
Prices follow a random walk with a size of shocks that changes over time, partly shared by the crops, with a low at harvest and noise for each state. Built in on purpose: withheld values, a state with
a long gap, a crop with a state that has a month missing before its harvest, and one harvest year in which a crop has no complete state.
Usage: python external_us2/made_up.py <folder> <seed> [states per crop, default 4]
"""
import os
import sys

import numpy as np
import pandas as pd

import settings
C = settings.install()

SOME = {'sorghum': ['KANSAS', 'NEBRASKA', 'OKLAHOMA', 'TEXAS'], 'barley': ['IDAHO', 'MONTANA', 'NORTH DAKOTA', 'WASHINGTON'],
        'oats': ['IOWA', 'MICHIGAN', 'MINNESOTA', 'NEBRASKA', 'NORTH DAKOTA', 'PENNSYLVANIA', 'SOUTH DAKOTA', 'WISCONSIN'], 'spring_wheat': ['IDAHO', 'MINNESOTA', 'MONTANA', 'NORTH DAKOTA', 'SOUTH DAKOTA']}


def main(folder, seed, n_states=4):
    rng = np.random.default_rng(seed); os.makedirs(folder, exist_ok=True); months = pd.period_range('1975-01', '2026-10', freq='M'); n = len(months); mon = np.array([m.month for m in months]); shared = rng.standard_normal(n)
    for crop, p0 in zip(C.CROPS, (4.0, 2.5, 1.5, 3.5)):
        vol = np.empty(n); vol[0] = 0.05; rows = []
        for t in range(1, n):
            vol[t] = np.exp(0.9 * np.log(vol[t - 1]) + 0.1 * np.log(0.05) + 0.15 * rng.standard_normal())
        walk = np.log(p0) + np.cumsum(vol * (0.6 * shared + 0.8 * rng.standard_normal(n))); low = min(C.HARVEST_END[crop].values()) + 1; season = -0.03 * np.cos(2 * np.pi * (mon - low) / 12)
        for j, state in enumerate(SOME[crop][:n_states]):
            e = np.zeros(n)
            for t in range(1, n):
                e[t] = 0.85 * e[t - 1] + 0.012 * rng.standard_normal()
            y = np.exp(walk + season + rng.normal(0, 0.06) + e); base = C.HARVEST_END[crop][state]
            for t, m in enumerate(months):
                v = f'{y[t]:.2f}'
                if j == 1 and 100 <= t < 102:
                    v = '(D)'                                                       # a short gap: the state stays
                if j == 3 and 200 <= t < 206:
                    continue                                                        # a long gap: the state is dropped by the first rule
                if crop == 'barley' and m == pd.Period(f'2003-{base:02d}', 'M') + 2:
                    v = '(D)'                                                       # no complete state for the harvest of 2003
                if crop == 'oats' and j == 0 and m == pd.Period(f'1999-{base:02d}', 'M') - 1:
                    v = '(D)'                                                       # the month before the harvest: this state and year are left out
                rows.append(('SURVEY', m.year, C.MONTHS[m.month - 1], 'STATE', state, C.ITEMS[crop], 'TOTAL', v))
        pd.DataFrame(rows, columns=['Program', 'Year', 'Period', 'Geo Level', 'State', 'Data Item', 'Domain', 'Value']).to_csv(os.path.join(folder, f'nass_prices_received_{crop}.csv'), index=False)
    rate = np.clip(4.5 + np.cumsum(rng.normal(0, 0.25, n)), 0.1, 15); pd.DataFrame({'observation_date': [f'{m}-01' for m in months], 'FEDFUNDS': rate.round(2)}).to_csv(os.path.join(folder, 'fedfunds.csv'), index=False)
    print('made-up data written to', folder)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
